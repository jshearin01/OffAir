# Transcription

OffAir transcribes with **faster-whisper, CPU (int8) by default**
— no cloud. On a machine with an NVIDIA GPU it uses CUDA instead
when "Use graphics card when available" is on, falling back to
CPU (loudly, in the log) if that fails; see [GPU.md](GPU.md).
Stopping a recording always finalizes the
transcript (live chunks + tail, or the whole file when there is no
live state) — that happens whether or not auto-processing is on.
The auto-process setting gates only what follows the transcript:
the chain transcribe → diarize → suggest/identify speakers runs
after a stop only when it is on. A transcript can also be run
manually from the Session view's "Transcribe session" button.

## Models

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| tiny  | 75 MB  | fastest (~4x faster than small) | lowest — drafts / search, expect word errors |
| base  | 142 MB | fast (~2x faster than small)    | good for clear speech — the default |
| small | 466 MB | ~2.5x slower than base | same accuracy as base on clean audio; opt-in (the former default) |

Pick the model on the Session view before transcribing. The model
downloads once on first use (from Hugging Face) into
`~/.offair/models` and is reused afterwards; the cached
`model.bin` is verified against its publisher-published size
and SHA-256 before use, and a corrupt cache fails with a guided
delete-and-retry message instead of transcribing with it. The default follows the current build: unless you explicitly pick a
model in Settings, an upgrade can move the default (base since
1.0.3) and you get the new one. A pick you make in Settings is kept
across updates. Settings saved under 1.0.2 with the old default
("small") migrate to base once on upgrade — a "small" explicitly
picked back then is indistinguishable from that old default, so it
migrates too; re-pick small in Settings and it sticks.

## Silence gate (Silero VAD)

Whole-file transcription is gated by a small Silero VAD model
(ONNX, CPU, ~2.2 MB, downloaded once on first use into
`~/.offair/models/silero-vad/` and verified by size + SHA-256):
only detected speech regions are fed to faster-whisper, so
silence is not transcribed — Whisper-class models hallucinate
closings ("thank you") on it. Speech threshold 0.4, minimum
speech 160 ms, regions padded by 0.3 s and merged across gaps
up to 1 s, so real speech is not clipped; segment timestamps
stay on the original timeline. Near-live chunked transcription
is not gated and behaves exactly as before.

The gate can only ever skip audio, never break a run: while
the VAD model is absent or cannot be downloaded (offline,
hash mismatch), transcription falls back to the whole file
exactly as before the gate existed — the one exception is
digital silence (every sample exactly zero), which needs no
model to rule out and produces no segments. It is on by
default; there is no Settings checkbox yet — set
`"vad_enabled": false` in `~/.offair/settings.json` to turn
it off.

Measured Dec 6, 2026 on this project's fixture
(`meeting-3speakers.mp3`, 61.3 s, `base` int8, WER against
the fixture script, lowercased/punctuation-stripped):
WER 7.0% (14/199 edits) both without and with the gate —
the fixture is continuous speech, so the gate kept it as one
region and the transcripts were identical; RTF ~0.15–0.17
either way (the VAD pass itself took ~0.5 s). A 30 s
digital-silence file hallucinated the segment "You" without
the gate and produced no segments with it. The same fixture
padded with 40 s of inserted silence (101.3 s): WER 8.0%
(16/199) both ways, RTF 0.22 without the gate vs 0.14 with
it, and the gated timestamps landed on the original
timeline. That neutral-or-better evidence is why the gate
defaults on.

Near-live mode (the "Run near-live (chunked) on session" button
on the Record view) uses the **configured** model — the same one
live transcription uses (`base` by default; the Record view says
which one, "Transcribing with Whisper base"): it
transcribes the loaded session in chunks while you watch, and its
output is provisional — the full transcription above is the record.

## Live transcription (while recording)

While a recording runs, the transcript already grows in the
Near-live pane in 25-second windows using the **configured**
model (`base` by default — a 25 s chunk takes ~3.4 s at its
measured RTF of 0.135, comfortably real-time), with provisional
You/Remote labels from the two tracks.

Pause-aware chunking (Dec 2026, **off by default** — Settings:
"Pause-aware near-live chunking", or `nearlive_pause_chunking`
in settings.json) instead cuts windows at pauses: 3 s min /
6 s target / 14 s max with a 2 s overlap. A cut prefers the
first pause or >=160 ms valley at least 10 dB below the active
level at/after the target, an early >=600 ms pause may cut
after the min, and with no qualifying break by the max the cut
falls back to the quietest boundary within +/-2 s of the
target, then a hard cut at the target. Live, a window is only
transcribed once its cut is settled (break observed, or the
max fully available), so windows do not depend on poll timing.
Overlap duplicates are removed by exact matching, by dropping
segments fully inside the previous window, and by trimming
opening words that repeat the already-emitted tail. When the
setting is on, the fixed chunk-length setting is ignored.
It is off by default because the fixture A/B was mixed
(61.3 s 3-speaker fixture, base model; silence-padded variant
= +5 s head / +2 s mid / +5 s tail; WER vs the script,
seam = inserted/deleted words within 2 s of a cut):

| Mode | Fixture WER | Seam ins/del | Median window | RTF (this VM) |
|------|-------------|--------------|---------------|---------------|
| Fixed 25 s | 9.1% | 5/0 | 25.0 s | 0.22 |
| Pause-aware | 8.6% | 1/2 | 6.9 s | 0.52 |
| Fixed 25 s (padded) | 6.6% | 0/1 | 25.0 s | 0.15 |
| Pause-aware (padded) | 7.1% | 2/3 | 6.3 s | 0.55 |

Latency improves ~4x and fixture WER/seam insertions improve,
but padded WER/seams are slightly worse and CPU cost roughly
triples (Whisper pads every chunk, so 12-15 short chunks cost
far more than 3 long ones; RTF stayed under 1 even on the
1.5-CPU test VM). Enable it if live latency matters more than
CPU headroom during the call. After every chunk the
progress is saved to `transcript-live.json` in the session folder
(same shape as `transcript.json`, plus `"live": true`,
`chunks_done`, and `watermark_seconds`), so a crash loses at most
the chunk in flight. Pausing the recording pauses live
transcription too; it resumes with the recording.

When you stop, only the tail — the audio after the last completed
window — is transcribed, then merged with the live chunks (the
overlaps are de-duplicated) into the canonical
`transcript.json` / `.txt` / `.srt`, and `transcript-live.json`
is deleted. The tail pass runs in the background (the UI stays
responsive, with progress and a Cancel button): when live
transcription died early the tail is most of the meeting, so
running it on the UI thread would freeze the app for minutes.
If a live chunk is still transcribing when you stop, the finalize
waits for it — but only up to 60 s; after that the in-flight
chunk is abandoned and the finalize proceeds from the saved live
transcript instead, so Stop can never wait forever on a stuck
worker. The diarization → suggest/identify chain then runs
exactly as after a full-file transcription, when auto-processing
is on. If there is no live state (live failed before the first
chunk, or the app restarted mid-recording), Stop falls back to
transcribing the whole file. `transcript-live.json` is a
crash-recovery record only: audio retention still requires the
final `transcript.json`, and search reads the final file.

On a first run the model download is shown as "Downloading
Whisper base (~142 MB) — first run only" with elapsed time.
faster-whisper gives no byte-level download-progress hook, so
there is no progress bar for it — the first chunk simply waits.

## Cancelling a transcription

The Session view's **Cancel** button (next to "Transcribe
session") stops a running transcription after the current
segment — manual, or the Stop finalize. The partial segments are
discarded and no `transcript.json` is written — a cancelled run
never leaves a partial transcript behind. Cancelling the Stop
finalize leaves `transcript-live.json` on disk, so the session
stays transcribable by hand (Transcribe in the Session view).
Cancelling also stops the auto-process chain; the recording
itself is untouched. A cancel requested while the model is still
downloading (first run) takes effect once the model has loaded:
the download inside the model constructor cannot be
interrupted mid-download, so Cancel says so instead of
promising an instant stop.

## Output files

Every transcription writes three files into the session folder:

- `transcript.json` — timestamped segments (start/end, text,
  speaker label once diarized). This is the record everything else
  is derived from.
- `transcript.txt` — plain text.
- `transcript.srt` — subtitles.

Re-transcribing a session overwrites these three files; the
derived cleaned/polished copies are separate files (see
[Transcript cleanup & names](TRANSCRIPT_CLEANUP.md)).

## How long it takes

On CPU a meeting takes a fraction of its own length to
transcribe — roughly 13% of real time on a modern laptop for
`base` (the default since Nov 19 2026; measured real-time factors
and per-model timings are in [CPU_TIMES.md](CPU_TIMES.md)). The progress bar on the Session view
shows where it is; the recording itself is saved before
transcription starts, so a failed transcription can never lose it.
