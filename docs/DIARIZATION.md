# Diarization — who said what

Diarization labels each transcript segment with a speaker. Pick
the mode on the Session view (Diarization group) before pressing
"Diarize"; the result is written to `diarization.json` in the
session folder, and the Session view's transcript shows the labels.

## The three modes

- **Simple — You vs Remote (no token, fast).** Labels segments by
  mic vs system track energy: you (the microphone) vs everyone else
  (the call audio). No model, no download, instant. The right
  choice when there are only two sides to the call.
- **Sherpa — multi-speaker, no token (the default).** Multi-speaker
  diarization via sherpa-onnx (pyannote segmentation ONNX +
  ERes2Net). No Hugging Face account or token; the models (~33 MB)
  download once on first use from GitHub releases, verified
  against pinned sizes and SHA-256 hashes (plus a markup sniff
  for proxy block pages) before use, and re-downloaded if a
  cached copy ever fails verification. Use this when
  several people speak on the call.
- **Full — pyannote (needs HF token).** Multi-speaker diarization
  via pyannote.audio on CPU. Needs a Hugging Face token and accepted
  model licences (paste the token into the Hugging Face token field
  on the Session view, in the Diarization group, or set `HF_TOKEN`
  in the environment — the token is never stored; the app shows a
  guided setup). Only needed if sherpa's results disappoint you.

## Speaker hints

The min/max speaker count boxes under the mode picker are hints,
not a hard count: they tell the diarizer roughly how many voices
to look for. Leave them at the defaults unless a session is
systematically over- or under-split.

## What happens next

Diarized segments get labels like "Speaker A", "Speaker B" (or
"You" / "Remote" in Simple mode). The Session view then tries to
match those voices to people OffAir already knows — see
[Speakers & renaming](SPEAKERS.md) — and renaming a speaker there
updates the labels in every past session.

## Labels on disk always match the labels returned

The speaker labels written to `diarization.json` and
`transcript.json` are exactly the labels diarization returned —
computed from the same turn boundaries that are stored in the
file, with no re-derivation in between. If the written files
ever disagreed with the returned labels, diarization fails
loudly instead of leaving wrong labels for speaker learning to
read. (A sub-millisecond boundary case once let the two
disagree; it is covered by a regression test.)

## Thresholds

The sherpa clustering threshold (0.5) and the ECAPA match
threshold (0.55) were swept on the 3-speaker fixture on
21 November 2026 — see
[notes/threshold-sweep-2026-11-21.md](notes/threshold-sweep-2026-11-21.md).
Neither default moved: 0.5 and 0.6 produced identical results,
0.4 over-segmented, and the match thresholds were
indistinguishable on clean clusters. Real-meeting validation is
still the open gate — the fixture is clean synthetic speech.

## Measuring diarization quality (DER / JER / cpWER)

Threshold and clustering changes are measured with the scorer
in `tests/diarization_eval.py` (stdlib only, local-only,
deterministic), not eyeballed from turn counts. It computes
DER (miss + false alarm + confusion over reference speech,
optimal speaker mapping, 0.25 s collar around reference
boundaries by default, strict collar-0 numbers alongside),
JER, and cpWER when speaker-attributed word transcripts are
supplied for both sides (`--ref-words` / `--hyp-words`; with
no word timings cpWER is reported as `null`, never invented).

Score the current sherpa pipeline on the fixture:

```sh
python tests/diarization_eval.py score-fixture \
    --manifest tests/fixtures/diarization_eval_manifest.json \
    --fixture meeting-3speakers
```

Or score any hypothesis RTTM (for example from a threshold
experiment) against the same reference:

```sh
python tests/diarization_eval.py score \
    --manifest tests/fixtures/diarization_eval_manifest.json \
    --fixture meeting-3speakers --hypothesis hyp.rttm
```

**Held-out rule.** Scoring requires the manifest
(`tests/fixtures/diarization_eval_manifest.json`), the manifest
must declare at least one `heldOut` fixture, and the fixture
being scored must itself be declared `heldOut`. Scoring a
`development` (tuning) fixture, an undeclared fixture, or
scoring with no manifest is an error. Tune on development
fixtures; validate on held-out ones.

**Ground truth.** `tests/fixtures/meeting-3speakers.rttm`
(timings and speaker labels only, no audio; the fixture audio
stays local and uncommitted) is *estimated*, not
hand-annotated: speech boundaries from energy analysis of the
16 kHz fixture, labels from the script order cross-checked
with ERes2Net identity probes, two intra-speech boundaries
estimated to ±0.3–0.5 s — see the file header for the full
provenance. One more caveat: this fixture was the tuning
fixture for the November 2026 threshold sweep, so scores
against it are a smoke/regression gate for future changes,
not an unbiased generalisation estimate. It is held out from
now on; the next tuning round needs a development fixture (or
a fresh held-out one) before it starts.

**First measured numbers** (6 December 2026, sherpa threshold
0.5, estimated ground truth above): DER 2.1% at a 0.25 s
collar (miss 0.0%, false alarm 0.9%, confusion 1.1%), JER
0.033; strict collar-0 DER 10.7% (mostly false alarm from
turns spanning silence gaps), JER 0.112. Mapping was
SPEAKER_00→John, 01→Priya, 02→Marcus, 9 turns, 3 speakers.
`tests/test_diarization_eval.py` re-runs this end to end as a
loose smoke gate (DER < 0.10, JER < 0.15) and skips when the
fixture audio or sherpa models are absent. No benchmark
beyond this first scorer run is claimed; real-meeting
validation remains the open gate above.
