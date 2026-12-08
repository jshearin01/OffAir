"""Diarization scorer tests — DER/JER/cpWER, manifest rule, fixture gate.

Synthetic cases use hand-computed expected values (worked in the
comments). The end-to-end fixture test runs the real sherpa
pipeline on the local 3-speaker fixture and scores it against
the estimated ground truth; it skips (never downloads, never
fails) when the fixture audio, sherpa-onnx, or the models are
not present, because the audio is local-only and never
committed. Its ceiling is a loose smoke gate calibrated from
the first measured run (2026-12-06: DER 0.021 at a 0.25 s
collar, JER 0.033), not a strict regression threshold — the
ground truth is estimated, so the gate only catches breakage,
not small quality movements. See docs/DIARIZATION.md.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.diarization_eval import (  # noqa: E402
    ManifestError,
    Segment,
    cpwer,
    format_rttm,
    load_manifest,
    main,
    parse_rttm,
    read_rttm,
    require_held_out,
    score,
    score_fixture,
    turns_to_segments,
)

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = FIXTURES / "diarization_eval_manifest.json"
REFERENCE_RTTM = FIXTURES / "meeting-3speakers.rttm"
FIXTURE_AUDIO = FIXTURES / "meeting-3speakers-16k.wav"


def _segs(*rows):
    return [Segment(speaker, start, end) for speaker, start, end in rows]


# ------------------------------------------------------------------ DER ---
def test_perfect_match_scores_zero():
    reference = _segs(("A", 0, 2), ("B", 2, 4))
    result = score(reference, reference, collar=0)
    assert result["der"] == 0.0
    assert result["jer"] == 0.0
    assert result["mapping"] == {"A": "A", "B": "B"}


def test_label_permutation_scores_zero():
    # Speaker labels are arbitrary; the optimal mapping absorbs them.
    reference = _segs(("A", 0, 2), ("B", 2, 4))
    hypothesis = _segs(("Y", 0, 2), ("X", 2, 4))
    result = score(reference, hypothesis, collar=0)
    assert result["der"] == 0.0
    assert result["mapping"] == {"X": "B", "Y": "A"}


def test_merged_speakers_hand_computed():
    # Ref A 0-2, B 2-4 (4 s speech); hyp one speaker 0-4.
    # X maps to A (tie with B, sorted order wins). B's 2 s are
    # confusion -> DER 2/4 = 0.5. JER: A inter 2 union 4 -> 0.5;
    # B unmapped -> 1.0; mean 0.75.
    result = score(_segs(("A", 0, 2), ("B", 2, 4)),
                   _segs(("X", 0, 4)), collar=0)
    assert result["der"] == pytest.approx(0.5)
    assert result["derComponents"]["confusion"] == pytest.approx(0.5)
    assert result["derComponents"]["miss"] == 0.0
    assert result["derComponents"]["falseAlarm"] == 0.0
    assert result["jer"] == pytest.approx(0.75)
    assert result["speakerCountError"] == -1


def test_split_speaker_hand_computed():
    # Ref A 0-4; hyp X 0-2, Y 2-4. One half maps to A, the other
    # half is confusion -> DER 0.5. JER: inter 2, union 4 -> 0.5.
    result = score(_segs(("A", 0, 4)),
                   _segs(("X", 0, 2), ("Y", 2, 4)), collar=0)
    assert result["der"] == pytest.approx(0.5)
    assert result["jer"] == pytest.approx(0.5)
    assert result["speakerCountError"] == 1


def test_miss_and_false_alarm_hand_computed():
    # Miss: ref A 0-4, hyp covers half -> miss 2/4 = 0.5.
    miss = score(_segs(("A", 0, 4)), _segs(("X", 0, 2)), collar=0)
    assert miss["der"] == pytest.approx(0.5)
    assert miss["derComponents"]["miss"] == pytest.approx(0.5)
    assert miss["jer"] == pytest.approx(0.5)  # inter 2, union 4
    # False alarm: ref A 0-2, hyp speaks 0-4 -> FA 2 s over a
    # 2 s reference -> DER 1.0. JER: inter 2, union 4 -> 0.5.
    alarm = score(_segs(("A", 0, 2)), _segs(("X", 0, 4)), collar=0)
    assert alarm["der"] == pytest.approx(1.0)
    assert alarm["derComponents"]["falseAlarm"] == pytest.approx(1.0)
    assert alarm["jer"] == pytest.approx(0.5)


def test_confusion_hand_computed():
    # Ref A 0-3, B 3-4; hyp X 0-2, Y 2-4. Optimal mapping X->A,
    # Y->B (overlap 2+1). The 2-3 s region is A spoken by Y
    # (mapped B): 1 s confusion over 4 s -> DER 0.25.
    # JER: A inter 2, union 3+2-2=3 -> 1/3; B inter 1,
    # union 1+2-1=2 -> 0.5; mean 0.41666...
    result = score(_segs(("A", 0, 3), ("B", 3, 4)),
                   _segs(("X", 0, 2), ("Y", 2, 4)), collar=0)
    assert result["der"] == pytest.approx(0.25)
    assert result["derComponents"]["confusion"] == pytest.approx(0.25)
    assert result["jer"] == pytest.approx((1 / 3 + 0.5) / 2)


def test_collar_forgives_boundary_offset():
    # Hyp shifted 0.2 s late: strict DER = (0.2 miss + 0.2 FA)/4
    # = 0.1. With a 0.25 s collar around the reference
    # boundaries (0 and 4), the offset regions are unscored and
    # the scored middle is fully covered -> DER 0.
    reference = _segs(("A", 0, 4))
    hypothesis = _segs(("X", 0.2, 4.2))
    assert score(reference, hypothesis, collar=0)["der"] == \
        pytest.approx(0.1)
    collared = score(reference, hypothesis, collar=0.25)
    assert collared["der"] == 0.0
    assert collared["referenceSpeechSeconds"] == pytest.approx(3.5)


def test_overlapping_reference_speech_counts_with_multiplicity():
    # Ref A 0-4, B 2-6 (8 speaker-seconds); hyp X 0-6 maps to A
    # (tie with B at 4 s overlap, sorted order wins). Overlap
    # region 2-4 needs two hyp speakers, has one -> 2 s miss.
    # Region 4-6 is B spoken by X (mapped A) -> 2 s confusion.
    # DER = 4/8 = 0.5.
    result = score(_segs(("A", 0, 4), ("B", 2, 6)),
                   _segs(("X", 0, 6)), collar=0)
    assert result["referenceSpeechSeconds"] == pytest.approx(8.0)
    assert result["der"] == pytest.approx(0.5)
    assert result["derComponents"]["miss"] == pytest.approx(0.25)
    assert result["derComponents"]["confusion"] == pytest.approx(0.25)


def test_empty_hypothesis_is_all_miss():
    result = score(_segs(("A", 0, 4)), [], collar=0)
    assert result["der"] == pytest.approx(1.0)
    assert result["jer"] == pytest.approx(1.0)


def test_score_rejects_bad_inputs():
    with pytest.raises(ValueError, match="no segments"):
        score([], _segs(("X", 0, 1)), collar=0)
    with pytest.raises(ValueError, match="collar"):
        score(_segs(("A", 0, 1)), _segs(("X", 0, 1)), collar=-0.1)
    many = _segs(*[(f"S{i}", i, i + 1) for i in range(13)])
    with pytest.raises(ValueError, match="speakers"):
        score(many, many, collar=0)


def test_scoring_is_deterministic():
    reference = _segs(("A", 0, 3), ("B", 3, 4), ("A", 5, 6))
    hypothesis = _segs(("X", 0, 2), ("Y", 2, 4), ("X", 5, 6))
    first = score(reference, hypothesis, collar=0.25)
    for _ in range(3):
        assert score(reference, hypothesis, collar=0.25) == first


# ----------------------------------------------------------------- RTTM ---
def test_rttm_round_trip_and_comments():
    segments = _segs(("JOHN", 0.12, 2.58), ("PRIYA", 3.16, 6.68))
    text = "# provenance comment\n\n" + format_rttm(segments, "rec1")
    assert parse_rttm(text) == segments


def test_rttm_rejects_malformed_rows():
    with pytest.raises(ValueError, match="SPEAKER row"):
        parse_rttm("LEXEME rec 1 0.0 1.0 <NA> <NA> A <NA> <NA>\n")
    with pytest.raises(ValueError, match="invalid start/duration"):
        parse_rttm("SPEAKER rec 1 0.0 -1.0 <NA> <NA> A <NA> <NA>\n")
    with pytest.raises(ValueError, match="no speaker segments"):
        parse_rttm("# only a comment\n")


def test_committed_ground_truth_is_timings_only():
    # The committed RTTM must contain no audio bytes — it is a
    # small text file of SPEAKER rows and comments, and it must
    # keep declaring itself estimated.
    raw = REFERENCE_RTTM.read_bytes()
    assert len(raw) < 8192
    text = raw.decode("utf-8")  # raises if binary audio sneaks in
    assert "ESTIMATED" in text
    segments = read_rttm(REFERENCE_RTTM)
    assert {seg.speaker for seg in segments} == {"JOHN", "PRIYA", "MARCUS"}
    assert all(0 <= seg.start < seg.end <= 61.3 for seg in segments)


def test_turns_to_segments_drops_empty_turns():
    turns = [(0.0, 2.0, "SPEAKER_00"), (2.0, 2.0, "SPEAKER_01"),
             (3.0, 4.0, "SPEAKER_01")]
    assert turns_to_segments(turns) == _segs(
        ("SPEAKER_00", 0, 2), ("SPEAKER_01", 3, 4))


# ---------------------------------------------------------------- cpWER ---
def test_cpwer_perfect_and_permuted():
    reference = {"A": "hello world", "B": "foo bar"}
    assert cpwer(reference, reference)["cpwer"] == 0.0
    permuted = {"X": "foo bar", "Y": "hello world"}
    result = cpwer(reference, permuted)
    assert result["cpwer"] == 0.0
    assert result["mapping"] == {"X": "B", "Y": "A"}


def test_cpwer_hand_computed():
    # One substitution in 4 reference words -> 0.25.
    result = cpwer({"A": "hello world", "B": "foo bar"},
                   {"X": "hello wurld", "Y": "foo bar"})
    assert result["errors"] == 1
    assert result["referenceWords"] == 4
    assert result["cpwer"] == pytest.approx(0.25)
    # Normalisation: case and punctuation do not count as errors.
    assert cpwer({"A": "Hello, world!"}, {"X": "hello world"})["cpwer"] == 0.0


def test_cpwer_extra_speakers_count_as_errors():
    # Extra hypothesis speaker: its words are insertions.
    # Pair A-X (0 errors), Y unmatched (3 insertions) -> 3/2.
    result = cpwer({"A": "hello world"},
                   {"X": "hello world", "Y": "extra words here"})
    assert result["errors"] == 3
    assert result["cpwer"] == pytest.approx(1.5)
    # Missing hypothesis speaker: its words are deletions.
    result = cpwer({"A": "hello world", "B": "foo bar"},
                   {"X": "hello world"})
    assert result["errors"] == 2
    assert result["cpwer"] == pytest.approx(0.5)
    # The optimiser must pair to minimise total errors including
    # the unmatched penalty: pairing A-Y (3 substitutions) and
    # leaving X unmatched (1 insertion) beats A-X (3) + Y
    # unmatched (3 insertions).
    result = cpwer({"A": "a b c"}, {"X": "x", "Y": "y z w"})
    assert result["errors"] == 4
    assert result["mapping"] == {"Y": "A"}


def test_cpwer_accepts_word_entries():
    reference = [{"speaker": "A", "word": "hello"},
                 {"speaker": "B", "word": "hi"},
                 {"speaker": "A", "word": "world"}]
    hypothesis = [{"speaker": "X", "word": "hello"},
                  {"speaker": "Y", "word": "hi"},
                  {"speaker": "X", "word": "world"}]
    assert cpwer(reference, hypothesis)["cpwer"] == 0.0


# -------------------------------------------------------------- manifest --
def _write_manifest(tmp_path, fixtures, schema=1):
    (tmp_path / "ref.rttm").write_text(
        format_rttm(_segs(("A", 0, 2)), "rec"), encoding="utf-8")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(
        {"schemaVersion": schema, "fixtures": fixtures}), encoding="utf-8")
    return path


def test_manifest_requires_a_held_out_fixture(tmp_path):
    path = _write_manifest(tmp_path, [
        {"id": "dev", "split": "development", "referenceRTTM": "ref.rttm"}])
    with pytest.raises(ManifestError, match="heldOut"):
        load_manifest(path)


def test_manifest_missing_file_is_an_error(tmp_path):
    with pytest.raises(ManifestError, match="no manifest"):
        load_manifest(tmp_path / "absent.json")
    with pytest.raises(ManifestError, match="no manifest"):
        score_fixture(tmp_path / "absent.json", "x", _segs(("X", 0, 2)))


def test_scoring_a_tuning_fixture_is_refused(tmp_path):
    path = _write_manifest(tmp_path, [
        {"id": "dev", "split": "development", "referenceRTTM": "ref.rttm"},
        {"id": "held", "split": "heldOut", "referenceRTTM": "ref.rttm"}])
    manifest = load_manifest(path)  # valid manifest...
    with pytest.raises(ManifestError, match="tuning fixture"):
        require_held_out(manifest, "dev")  # ...but dev may not be scored
    with pytest.raises(ManifestError, match="tuning fixture"):
        score_fixture(path, "dev", _segs(("X", 0, 2)))
    with pytest.raises(ManifestError, match="not declared"):
        score_fixture(path, "nope", _segs(("X", 0, 2)))
    # The held-out fixture scores fine.
    report = score_fixture(path, "held", _segs(("X", 0, 2)), collar=0)
    assert report["der"] == 0.0
    assert report["split"] == "heldOut"
    assert report["cpwer"] is None  # no word transcripts, no number


def test_manifest_validation_rejects_bad_shapes(tmp_path):
    with pytest.raises(ManifestError, match="schemaVersion"):
        load_manifest(_write_manifest(tmp_path, [
            {"id": "h", "split": "heldOut", "referenceRTTM": "ref.rttm"}],
            schema=2))
    with pytest.raises(ManifestError, match="unique"):
        load_manifest(_write_manifest(tmp_path, [
            {"id": "h", "split": "heldOut", "referenceRTTM": "ref.rttm"},
            {"id": "h", "split": "heldOut", "referenceRTTM": "ref.rttm"}]))
    with pytest.raises(ManifestError, match="split must be"):
        load_manifest(_write_manifest(tmp_path, [
            {"id": "h", "split": "test", "referenceRTTM": "ref.rttm"}]))
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(_write_manifest(tmp_path, [
            {"id": "h", "split": "heldOut",
             "referenceRTTM": "missing.rttm"}]))


def test_committed_manifest_declares_fixture_held_out():
    manifest = load_manifest(MANIFEST)
    fixture = require_held_out(manifest, "meeting-3speakers")
    assert fixture["groundTruth"] == "estimated"
    assert fixture["referenceRTTM"] == "meeting-3speakers.rttm"


def test_cli_score_and_validate(tmp_path, capsys):
    manifest_path = _write_manifest(tmp_path, [
        {"id": "held", "split": "heldOut", "referenceRTTM": "ref.rttm"}])
    hypothesis = tmp_path / "hyp.rttm"
    hypothesis.write_text(format_rttm(_segs(("X", 0, 2)), "rec"),
                          encoding="utf-8")
    assert main(["validate", "--manifest", str(manifest_path)]) == 0
    assert "valid manifest" in capsys.readouterr().out
    assert main(["score", "--manifest", str(manifest_path),
                 "--fixture", "held", "--hypothesis", str(hypothesis),
                 "--collar", "0"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["der"] == 0.0
    # Scoring without a manifest file fails with exit code 2.
    assert main(["score", "--manifest", str(tmp_path / "absent.json"),
                 "--fixture", "held",
                 "--hypothesis", str(hypothesis)]) == 2


# ------------------------------------------------------- fixture end-to-end --
def test_sherpa_pipeline_scores_within_smoke_ceiling_on_fixture():
    """Real sherpa pipeline vs estimated ground truth (smoke gate).

    First measured run, 2026-12-06, threshold 0.5: DER 0.021
    (0.25 s collar) / 0.107 strict, JER 0.033 / 0.112, mapping
    SPEAKER_00->JOHN, 01->PRIYA, 02->MARCUS. The ceilings below
    (~5x the measured DER) exist to catch breakage — a merged
    or split cluster, a labelling regression — on estimated
    ground truth. They are not a quality bar and must not be
    tightened without hand-annotated ground truth.
    """
    if not FIXTURE_AUDIO.is_file():
        pytest.skip("fixture audio is local-only and not present here")
    from app.diarization.sherpa import SherpaDiarizer, check_availability

    availability = check_availability()
    if not availability["ready"]:
        pytest.skip(
            "sherpa-onnx/models not ready here "
            f"({availability}); the scorer test never downloads")
    result = SherpaDiarizer().diarize(FIXTURE_AUDIO)
    report = score_fixture(MANIFEST, "meeting-3speakers",
                           turns_to_segments(result.turns))
    assert report["groundTruth"] == "estimated"
    assert math.isfinite(report["der"]) and math.isfinite(report["jer"])
    assert report["der"] < 0.10, report
    assert report["jer"] < 0.15, report
    assert report["strict"]["der"] < 0.25, report
    assert set(report["mapping"].values()) == {"JOHN", "PRIYA", "MARCUS"}
    assert report["speakerCountError"] == 0
