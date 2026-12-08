"""Local-only diarization scorer: DER / JER / cpWER from RTTM.

Why this exists: OffAir's diarization quality used to be asserted
by hand-reported fixture results ("9/9 turns") with no scorer in
the tree, so a sherpa threshold or clustering change could only be
eyeballed. This tool makes such changes measured instead. It is a
port of the *pattern* of FluidVoice's deterministic
DER/JER/cpWER evaluator with a mandatory held-out fixture split
(``tools/meeting_diarization_eval.py`` in that repo) — the code
here is OffAir's own; the scorer itself is stdlib only with
no new dependencies and never touches the network. (The
``score-fixture`` subcommand additionally imports the app's
sherpa diarizer to produce the hypothesis it scores.)

Run it directly (see ``docs/DIARIZATION.md`` for the full story):

    python tests/diarization_eval.py validate \\
        --manifest tests/fixtures/diarization_eval_manifest.json
    python tests/diarization_eval.py score-fixture \\
        --manifest tests/fixtures/diarization_eval_manifest.json \\
        --fixture meeting-3speakers
    python tests/diarization_eval.py score \\
        --manifest tests/fixtures/diarization_eval_manifest.json \\
        --fixture meeting-3speakers --hypothesis hyp.rttm \\
        [--ref-words ref.json --hyp-words hyp.json]

Metrics (all deterministic: same inputs, same outputs):

* DER — diarization error rate, ``(miss + false alarm +
  confusion) / reference speech time``, with an optimal
  one-to-one mapping between hypothesis and reference speakers
  (maximum total overlap; ties break by sorted speaker order).
  Overlapping reference speech counts with multiplicity, as in
  the NIST definition. A collar (default 0.25 s, the usual
  scoring collar) excludes scored time within ``collar`` seconds
  of any *reference* boundary; pass ``--collar 0`` for the
  strict number. Collar edges are added to the interval
  boundaries, so the exclusion is exact, not sampled.
* JER — Jaccard error rate: per reference speaker,
  ``1 - |reference and mapped hypothesis| / |reference or
  mapped hypothesis|`` over scored (post-collar) time, averaged
  over reference speakers, all durations measured on scored
  (post-collar) time.
* cpWER — concatenated minimum-permutation word error rate,
  computed only when speaker-attributed word transcripts are
  supplied for both sides: each speaker's words are concatenated
  in order, hypothesis speakers are matched to reference
  speakers by minimum total word edit distance, and the summed
  errors are divided by the reference word count. Words are
  normalised to lowercase alphanumerics and apostrophes. Input
  is JSON: either ``{"SPEAKER": "text ..."}`` (or a list of
  words per speaker) or a list of word entries
  ``[{"speaker": ..., "word": ...}, ...]`` in spoken order.

Held-out rule (the enforceable form chosen here): scoring a
fixture requires a manifest, the manifest must declare at least
one ``heldOut`` fixture, and the fixture being scored must
itself be declared ``heldOut``. Scoring a ``development``
(tuning) fixture, an undeclared fixture, or scoring with no
manifest at all is an error, not a warning. Tune on development
fixtures; validate on held-out ones. The manifest lives next to
the reference RTTM it declares; paths inside it are relative to
the manifest's directory. The audio file a fixture names is
local-only (never committed) and is *not* required to exist for
manifest validation — only the reference RTTM is.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_COLLAR_SECONDS = 0.25
# The assignment search is exponential in speaker count; meeting
# fixtures have a handful of speakers. Refuse absurd inputs
# instead of hanging.
MAX_SPEAKERS = 12
VALID_SPLITS = ("development", "heldOut")


class ManifestError(ValueError):
    """The manifest is missing, invalid, or forbids this scoring."""


@dataclass(frozen=True)
class Segment:
    """One speaker's speech region, in seconds."""

    speaker: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


# ------------------------------------------------------------------ RTTM --

def parse_rttm(text: str, source: str = "<rttm>") -> list[Segment]:
    """Parse RTTM ``SPEAKER`` rows into segments, sorted by start.

    Blank lines and ``#`` comments are ignored (the committed
    ground-truth file carries its provenance in header comments).
    Anything else malformed raises ``ValueError`` naming the line.
    """
    segments: list[Segment] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 8 or fields[0] != "SPEAKER":
            raise ValueError(
                f"{source}:{line_number}: expected an RTTM SPEAKER row, "
                f"got {line!r}")
        try:
            start, duration = float(fields[3]), float(fields[4])
        except ValueError:
            raise ValueError(
                f"{source}:{line_number}: start/duration are not "
                f"numbers: {line!r}") from None
        if (not math.isfinite(start + duration) or start < 0
                or duration <= 0):
            raise ValueError(
                f"{source}:{line_number}: invalid start/duration "
                f"({start}, {duration})")
        segments.append(Segment(fields[7], start, start + duration))
    if not segments:
        raise ValueError(f"{source}: contains no speaker segments")
    return sorted(segments, key=lambda s: (s.start, s.end, s.speaker))


def read_rttm(path: str | Path) -> list[Segment]:
    path = Path(path)
    return parse_rttm(path.read_text(encoding="utf-8"), source=str(path))


def format_rttm(segments: Iterable[Segment],
                recording_id: str) -> str:
    """Render segments as RTTM SPEAKER rows (deterministic order)."""
    rows = []
    for seg in sorted(segments, key=lambda s: (s.start, s.end, s.speaker)):
        rows.append(
            f"SPEAKER {recording_id} 1 {seg.start:.3f} "
            f"{seg.duration:.3f} <NA> <NA> {seg.speaker} <NA> <NA>")
    return "\n".join(rows) + ("\n" if rows else "")


def turns_to_segments(
        turns: Iterable[Sequence[Any]]) -> list[Segment]:
    """Convert pipeline turns ``(start, end, label)`` to segments.

    This is how the current sherpa pipeline output is consumed —
    from ``SherpaDiarizationResult.turns`` in memory, with no
    change to production code.
    """
    segments = []
    for turn in turns:
        start, end, label = turn
        if end > start:
            segments.append(Segment(str(label), float(start), float(end)))
    return sorted(segments, key=lambda s: (s.start, s.end, s.speaker))


# --------------------------------------------------------------- scoring --

def _best_assignment(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Maximum-weight one-to-one row->column assignment.

    Bitmask DP over columns; deterministic (the first maximum in
    sorted-speaker order wins ties). Rows/columns beyond the
    smaller side are left unassigned.
    """
    rows = len(weights)
    columns = max((len(row) for row in weights), default=0)
    size = max(rows, columns)
    if size > MAX_SPEAKERS:
        raise ValueError(
            f"more than {MAX_SPEAKERS} speakers on a side is "
            f"unsupported by this scorer")
    padded = [list(row) + [0.0] * (size - len(row)) for row in weights]
    padded += [[0.0] * size for _ in range(size - rows)]

    @functools.lru_cache(maxsize=None)
    def solve(row: int, used: int) -> tuple[float, tuple[int, ...]]:
        if row == size:
            return 0.0, ()
        best: tuple[float, tuple[int, ...]] | None = None
        for column in range(size):
            if used & (1 << column):
                continue
            rest_total, rest_columns = solve(row + 1, used | (1 << column))
            candidate = (padded[row][column] + rest_total,
                         (column,) + rest_columns)
            if best is None or candidate[0] > best[0]:
                best = candidate
        assert best is not None
        return best

    _, columns_by_row = solve(0, 0)
    return [(row, column) for row, column in enumerate(columns_by_row)
            if row < rows and column < columns]


def _scored_intervals(
        reference: list[Segment], hypothesis: list[Segment],
        collar: float) -> list[tuple[float, frozenset, frozenset]]:
    """Atomic (duration, ref speakers, hyp speakers) intervals.

    Boundaries are every segment edge plus every collar edge
    (reference boundary +/- collar), so collar exclusion by
    interval midpoint is exact. Intervals whose midpoint lies
    within ``collar`` of a reference boundary are dropped.
    """
    points = {point for seg in reference + hypothesis
              for point in (seg.start, seg.end)}
    reference_boundaries = [point for seg in reference
                            for point in (seg.start, seg.end)]
    if collar > 0:
        for point in reference_boundaries:
            points.add(max(0.0, point - collar))
            points.add(point + collar)
    boundaries = sorted(points)
    intervals = []
    for left, right in zip(boundaries, boundaries[1:]):
        if right <= left:
            continue
        midpoint = (left + right) / 2
        if collar > 0 and any(abs(midpoint - point) < collar
                              for point in reference_boundaries):
            continue
        ref_active = frozenset(
            seg.speaker for seg in reference
            if seg.start <= midpoint < seg.end)
        hyp_active = frozenset(
            seg.speaker for seg in hypothesis
            if seg.start <= midpoint < seg.end)
        if ref_active or hyp_active:
            intervals.append((right - left, ref_active, hyp_active))
    return intervals


def score(reference: list[Segment], hypothesis: list[Segment],
          collar: float = DEFAULT_COLLAR_SECONDS) -> dict[str, Any]:
    """DER + JER for a hypothesis timeline against a reference.

    Returns a JSON-serialisable dict. ``der``/``jer`` are
    fractions (0.05 = 5%). See the module docstring for the exact
    definitions, including collar handling.
    """
    if collar < 0 or not math.isfinite(collar):
        raise ValueError(f"collar must be a finite number >= 0, got {collar}")
    if not reference:
        raise ValueError("reference contains no segments")
    intervals = _scored_intervals(reference, hypothesis, collar)
    references = sorted({seg.speaker for seg in reference})
    hypotheses = sorted({seg.speaker for seg in hypothesis})
    ref_index = {name: i for i, name in enumerate(references)}
    hyp_index = {name: i for i, name in enumerate(hypotheses)}

    overlap = [[0.0] * len(hypotheses) for _ in references]
    ref_scored = {name: 0.0 for name in references}
    hyp_scored = {name: 0.0 for name in hypotheses}
    for duration, ref_active, hyp_active in intervals:
        for name in ref_active:
            ref_scored[name] += duration
        for name in hyp_active:
            hyp_scored[name] += duration
        for ref in ref_active:
            for hyp in hyp_active:
                overlap[ref_index[ref]][hyp_index[hyp]] += duration

    assignment = _best_assignment(overlap)
    hyp_to_ref = {hypotheses[column]: references[row]
                  for row, column in assignment}
    mapped_column = {row: column for row, column in assignment}

    reference_time = miss = false_alarm = confusion = 0.0
    for duration, ref_active, hyp_active in intervals:
        reference_time += duration * len(ref_active)
        miss += duration * max(0, len(ref_active) - len(hyp_active))
        false_alarm += duration * max(0, len(hyp_active) - len(ref_active))
        correct = sum(1 for hyp in hyp_active
                      if hyp_to_ref.get(hyp) in ref_active)
        confusion += duration * max(
            0, min(len(ref_active), len(hyp_active)) - correct)

    jaccard_errors = []
    for row, name in enumerate(references):
        column = mapped_column.get(row)
        intersection = overlap[row][column] if column is not None else 0.0
        hyp_duration = (hyp_scored[hypotheses[column]]
                        if column is not None else 0.0)
        union = ref_scored[name] + hyp_duration - intersection
        jaccard_errors.append(
            1.0 - intersection / union if union > 0 else 0.0)

    denominator = reference_time if reference_time > 0 else 1.0
    return {
        "collarSeconds": collar,
        "referenceSpeakers": len(references),
        "hypothesisSpeakers": len(hypotheses),
        "speakerCountError": len(hypotheses) - len(references),
        "referenceSpeechSeconds": reference_time,
        "mapping": {hyp: hyp_to_ref[hyp] for hyp in sorted(hyp_to_ref)},
        "der": (miss + false_alarm + confusion) / denominator,
        "derComponents": {
            "miss": miss / denominator,
            "falseAlarm": false_alarm / denominator,
            "confusion": confusion / denominator,
        },
        "jer": (sum(jaccard_errors) / len(jaccard_errors)
                if jaccard_errors else 0.0),
    }


# ----------------------------------------------------------------- cpWER --

def _normalise_words(text: str) -> list[str]:
    words = []
    for token in text.split():
        word = "".join(ch for ch in token.lower()
                       if ch.isalnum() or ch == "'")
        if any(ch.isalnum() for ch in word):
            words.append(word)
    return words


def speaker_words(payload: Any) -> dict[str, list[str]]:
    """Normalise a speaker-attributed transcript to word lists.

    Accepts ``{speaker: "text"}``, ``{speaker: ["word", ...]}``,
    or a list of word entries ``[{"speaker": s, "word": w}]``
    (``"text"`` is accepted instead of ``"word"``) in spoken
    order — the shape a word-timestamped transcript would have.
    """
    if isinstance(payload, Mapping):
        out: dict[str, list[str]] = {}
        for speaker, value in payload.items():
            if isinstance(value, str):
                out[str(speaker)] = _normalise_words(value)
            elif isinstance(value, Sequence):
                words: list[str] = []
                for item in value:
                    words.extend(_normalise_words(str(item)))
                out[str(speaker)] = words
            else:
                raise ValueError(
                    f"speaker {speaker!r}: expected text or a word list")
        return out
    if isinstance(payload, Sequence):
        out = {}
        for entry in payload:
            if not isinstance(entry, Mapping) or "speaker" not in entry:
                raise ValueError(
                    "word entries must be objects with a 'speaker' field")
            text = entry.get("word", entry.get("text", ""))
            out.setdefault(str(entry["speaker"]), []).extend(
                _normalise_words(str(text)))
        return out
    raise ValueError(
        "speaker transcript must be an object or a list of word entries")


def _edit_distance(left: list[str], right: list[str]) -> int:
    row = list(range(len(right) + 1))
    for i, left_word in enumerate(left, 1):
        next_row = [i]
        for j, right_word in enumerate(right, 1):
            next_row.append(min(
                next_row[-1] + 1,
                row[j] + 1,
                row[j - 1] + (0 if left_word == right_word else 1)))
        row = next_row
    return row[-1]


def cpwer(reference: Any, hypothesis: Any) -> dict[str, Any]:
    """Concatenated minimum-permutation WER (see module docstring)."""
    ref_words = speaker_words(reference)
    hyp_words = speaker_words(hypothesis)
    references = sorted(ref_words)
    hypotheses = sorted(hyp_words)
    # Square cost matrix with dummy speakers: pairing a reference
    # speaker with a dummy hypothesis costs all its words
    # (deletions), a dummy reference with a hypothesis speaker
    # costs all of theirs (insertions), dummy/dummy costs 0. The
    # penalties live inside the assignment so the optimiser
    # cannot "save" errors by leaving a speaker unmatched.
    size = max(len(references), len(hypotheses))
    costs = []
    for row in range(size):
        cost_row = []
        for column in range(size):
            if row < len(references) and column < len(hypotheses):
                cost_row.append(_edit_distance(
                    ref_words[references[row]],
                    hyp_words[hypotheses[column]]))
            elif row < len(references):
                cost_row.append(len(ref_words[references[row]]))
            elif column < len(hypotheses):
                cost_row.append(len(hyp_words[hypotheses[column]]))
            else:
                cost_row.append(0)
        costs.append(cost_row)
    # Minimum-cost assignment via the maximum-weight solver.
    maximum = max((value for row in costs for value in row), default=0)
    weights = [[maximum - value for value in row] for row in costs]
    full_assignment = _best_assignment(weights)
    assignment = [(row, column) for row, column in full_assignment
                  if row < len(references) and column < len(hypotheses)]
    errors = sum(costs[row][column] for row, column in full_assignment)
    total = sum(len(words) for words in ref_words.values())
    return {
        "cpwer": errors / total if total else 0.0,
        "errors": errors,
        "referenceWords": total,
        "mapping": {hypotheses[column]: references[row]
                    for row, column in sorted(
                        assignment, key=lambda pair: hypotheses[pair[1]])},
    }


# -------------------------------------------------------------- manifest --

def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Read and validate a manifest. Raises ManifestError if invalid.

    Validation requires: schema version 1, at least one fixture,
    unique fixture ids, every split in {development, heldOut},
    at least one heldOut fixture, and a reference RTTM file that
    exists for every fixture. Audio files are local-only and are
    not required to exist.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise ManifestError(
            f"no manifest at {manifest_path} — scoring requires a "
            f"manifest declaring a heldOut fixture split")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{manifest_path}: invalid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ManifestError(f"{manifest_path}: manifest must be a JSON object")
    if manifest.get("schemaVersion") != MANIFEST_SCHEMA_VERSION:
        raise ManifestError(
            f"schemaVersion must be {MANIFEST_SCHEMA_VERSION}, got "
            f"{manifest.get('schemaVersion')!r}")
    fixtures = manifest.get("fixtures")
    if not isinstance(fixtures, list) or not fixtures:
        raise ManifestError("manifest must contain at least one fixture")
    ids = [fixture.get("id") if isinstance(fixture, dict) else None
           for fixture in fixtures]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ManifestError("fixture ids must be present and unique")
    base = manifest_path.parent
    for fixture in fixtures:
        if fixture.get("split") not in VALID_SPLITS:
            raise ManifestError(
                f"{fixture['id']}: split must be one of {VALID_SPLITS}, "
                f"got {fixture.get('split')!r}")
        reference = fixture.get("referenceRTTM")
        if not reference:
            raise ManifestError(
                f"{fixture['id']}: missing referenceRTTM")
        if not (base / reference).is_file():
            raise ManifestError(
                f"{fixture['id']}: reference RTTM not found: "
                f"{base / reference}")
    if not any(fixture.get("split") == "heldOut" for fixture in fixtures):
        raise ManifestError(
            "manifest must define a heldOut fixture before tuning — "
            "declare a held-out split and validate against it")
    return manifest


def require_held_out(manifest: Mapping[str, Any],
                     fixture_id: str) -> dict[str, Any]:
    """Return the fixture entry, refusing non-held-out scoring.

    This is the held-out rule: a tuning (development) fixture may
    not be scored as validation, and an undeclared fixture may
    not be scored at all.
    """
    for fixture in manifest.get("fixtures", []):
        if fixture.get("id") == fixture_id:
            if fixture.get("split") != "heldOut":
                raise ManifestError(
                    f"fixture {fixture_id!r} is declared "
                    f"{fixture.get('split')!r}, not 'heldOut' — "
                    f"refusing to score a tuning fixture as "
                    f"validation. Tune on development fixtures, "
                    f"validate on held-out ones.")
            return fixture
    raise ManifestError(
        f"fixture {fixture_id!r} is not declared in the manifest — "
        f"scoring requires a declared heldOut fixture")


def score_fixture(manifest_path: str | Path, fixture_id: str,
                  hypothesis: list[Segment],
                  collar: float = DEFAULT_COLLAR_SECONDS,
                  reference_words: Any = None,
                  hypothesis_words: Any = None) -> dict[str, Any]:
    """Score a hypothesis against a manifest's held-out fixture.

    Enforces the held-out rule before scoring. cpWER is included
    only when both word transcripts are supplied; otherwise the
    report carries ``"cpwer": None`` (no word timings, no number
    invented).
    """
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    fixture = require_held_out(manifest, fixture_id)
    reference = read_rttm(manifest_path.parent / fixture["referenceRTTM"])
    report: dict[str, Any] = {
        "fixture": fixture_id,
        "split": fixture["split"],
        "groundTruth": fixture.get("groundTruth", "unspecified"),
    }
    report.update(score(reference, hypothesis, collar=collar))
    report["strict"] = score(reference, hypothesis, collar=0.0)
    if reference_words is not None and hypothesis_words is not None:
        report["cpwer"] = cpwer(reference_words, hypothesis_words)
    else:
        report["cpwer"] = None
    return report


# ------------------------------------------------------------------- CLI --

def _score_current_pipeline(manifest_path: Path, fixture_id: str,
                            model_dir: str | None,
                            hypothesis_out: str | None,
                            collar: float) -> dict[str, Any]:
    """Run the current sherpa pipeline on the fixture and score it.

    Consumes ``SherpaDiarizationResult.turns`` in memory; no
    production code is changed to emit RTTM. The hypothesis RTTM
    is written only if ``--hypothesis-out`` is given (a local
    path — hypothesis output is never committed).
    """
    manifest = load_manifest(manifest_path)
    fixture = require_held_out(manifest, fixture_id)
    audio = fixture.get("audio")
    if not audio:
        raise ManifestError(
            f"{fixture_id}: manifest declares no audio file to diarize")
    audio_path = manifest_path.parent / audio
    if not audio_path.is_file():
        raise ManifestError(
            f"{fixture_id}: fixture audio not found: {audio_path} "
            f"(audio fixtures are local-only and never committed)")
    from app.diarization.sherpa import SherpaDiarizer

    diarizer = SherpaDiarizer(model_dir=model_dir) if model_dir \
        else SherpaDiarizer()
    result = diarizer.diarize(audio_path)
    hypothesis = turns_to_segments(result.turns)
    if hypothesis_out:
        Path(hypothesis_out).write_text(
            format_rttm(hypothesis, fixture_id), encoding="utf-8")
    report = score_fixture(manifest_path, fixture_id, hypothesis,
                           collar=collar)
    report["pipeline"] = {
        "mode": "sherpa",
        "clustering": result.clustering,
        "clusteringThreshold": result.clustering_threshold,
        "expectedSpeakers": result.expected_speakers,
        "turns": len(result.turns),
        "speakers": result.speakers,
    }
    return report


def _self_test() -> None:
    reference = [Segment("A", 0, 2), Segment("B", 2, 4)]
    perfect = score(reference, reference, collar=0)
    assert perfect["der"] == 0 and perfect["jer"] == 0, perfect
    merged = score(reference, [Segment("X", 0, 4)], collar=0)
    assert merged["der"] == 0.5 and merged["jer"] == 0.75, merged
    split = score([Segment("A", 0, 4)],
                  [Segment("X", 0, 2), Segment("Y", 2, 4)], collar=0)
    assert split["der"] == 0.5 and split["jer"] == 0.5, split
    words = cpwer({"A": "hello world"}, {"X": "hello world"})
    assert words["cpwer"] == 0, words
    print("diarization_eval: self-test passed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local-only DER/JER/cpWER diarization scorer. "
                    "Scoring requires a manifest with a heldOut fixture.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("self-test", help="synthetic sanity checks")

    validate = subparsers.add_parser(
        "validate", help="validate a manifest (held-out rule included)")
    validate.add_argument("--manifest", type=Path, required=True)

    score_parser = subparsers.add_parser(
        "score", help="score a hypothesis RTTM against a held-out fixture")
    score_parser.add_argument("--manifest", type=Path, required=True)
    score_parser.add_argument("--fixture", required=True)
    score_parser.add_argument("--hypothesis", type=Path, required=True)
    score_parser.add_argument("--collar", type=float,
                              default=DEFAULT_COLLAR_SECONDS)
    score_parser.add_argument("--ref-words", type=Path)
    score_parser.add_argument("--hyp-words", type=Path)

    fixture_parser = subparsers.add_parser(
        "score-fixture",
        help="run the current sherpa pipeline on the fixture and score it")
    fixture_parser.add_argument("--manifest", type=Path, required=True)
    fixture_parser.add_argument("--fixture", required=True)
    fixture_parser.add_argument("--collar", type=float,
                                default=DEFAULT_COLLAR_SECONDS)
    fixture_parser.add_argument("--model-dir")
    fixture_parser.add_argument("--hypothesis-out")

    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "self-test":
            _self_test()
            return 0
        if arguments.command == "validate":
            manifest = load_manifest(arguments.manifest)
            held_out = [f["id"] for f in manifest["fixtures"]
                        if f["split"] == "heldOut"]
            print(f"valid manifest: {len(manifest['fixtures'])} "
                  f"fixture(s), heldOut: {', '.join(held_out)}")
            return 0
        if arguments.command == "score":
            if bool(arguments.ref_words) != bool(arguments.hyp_words):
                raise ManifestError(
                    "cpWER needs both --ref-words and --hyp-words")
            reference_words = hypothesis_words = None
            if arguments.ref_words:
                reference_words = json.loads(
                    arguments.ref_words.read_text(encoding="utf-8"))
                hypothesis_words = json.loads(
                    arguments.hyp_words.read_text(encoding="utf-8"))
            report = score_fixture(
                arguments.manifest, arguments.fixture,
                read_rttm(arguments.hypothesis), collar=arguments.collar,
                reference_words=reference_words,
                hypothesis_words=hypothesis_words)
        else:  # score-fixture
            report = _score_current_pipeline(
                arguments.manifest, arguments.fixture,
                arguments.model_dir, arguments.hypothesis_out,
                arguments.collar)
    except (ManifestError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
