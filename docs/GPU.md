# Graphics card (GPU) acceleration

OffAir is **CPU-first**: with the standard install every model runs
on the processor, exactly as it always has, and no graphics card is
ever required. GPU support is an optional acceleration for machines
where it helps.

## The setting

Settings → Transcription → **"Use graphics card when available"**
(on by default). It only takes effect when an optional GPU provider
package is installed (below); otherwise OffAir uses the CPU and the
log says so. Turn it off to pin everything to the CPU.

Fallback is never silent: each model logs which provider was
requested and which one actually ran. If a GPU session fails to
build, OffAir retries on the CPU and logs the failure reason.

## What can use hardware acceleration

| Part | Hardware path | Needs |
|---|---|---|
| Transcription (`faster-whisper` models: `tiny`, `base`, `small`, `medium`, `distil-large-v3`, `large-v3-turbo`) | **Apple Silicon MLX** (optional `mlx-whisper`) or **NVIDIA CUDA** (`int8_float16`) | `pip install mlx-whisper` on an M-series Mac, or an NVIDIA GPU + CUDA libraries CTranslate2 can see |
| Transcription (`parakeet-tdt-0.6b-v2`, `parakeet-tdt-0.6b-v3` via sherpa-onnx) | **CoreML** (macOS) / **DirectML** (Windows) / **CUDA** (Linux) | Standard install already runs fast int8 ONNX on CPU; a sherpa-onnx CoreML/DirectML/CUDA build engages the accelerator |
| Speaker labelling (sherpa diarization + ERes2Net embeddings) | **CoreML** (macOS) / **DirectML** (Windows) / **CUDA** (Linux) + Silero VAD silence skipping | Standard install skips dead air via Silero VAD and caches ERes2Net in memory; a sherpa-onnx GPU build accelerates ONNX ops |
| Search (MiniLM), ONNX ECAPA embeddings, tinyfix | **CoreML** → **DirectML** → **CUDA** → **WebGPU**, in that order | CoreML is built into `onnxruntime` on macOS arm64; on Windows/Linux install `onnxruntime-directml`, `onnxruntime-gpu`, or `onnxruntime-ep-webgpu` |

Provider selection lives in one place: `app/compute.py`.

## Installing an optional accelerator package

These extend the default CPU-first install; none of them is a hard dependency.

- **macOS (Apple Silicon M1/M2/M3/M4):**
  - CoreML is built into `onnxruntime` automatically (zero install needed).
  - For Metal-accelerated Whisper models (`base`, `small`, `distil-large-v3`, `large-v3-turbo`): `pip install mlx-whisper`
- **Windows, Intel/AMD/NVIDIA graphics (the usual work laptop):**
  `pip install onnxruntime-directml`
- **NVIDIA CUDA:** `pip install onnxruntime-gpu` (plus the CUDA /
  cuDNN libraries it needs); faster-whisper picks CUDA up through
  CTranslate2 when the driver libraries are present.
- **Linux / Vulkan:** `pip install onnxruntime-ep-webgpu`

For sherpa diarization / Parakeet GPU acceleration on Windows or Linux,
install a sherpa-onnx GPU build (DirectML on Windows, CUDA on Linux)
from the sherpa-onnx project's package index instead of the CPU wheel.

## Measured expectations (read before bothering)

Measured Dec 6, 2026 on an Intel HD Graphics 520 (2016 integrated
graphics, shared memory — weaker than any current work laptop):

- ONNX models via WebGPU were **slower** than CPU there
  (segmentation 0.57 s vs 0.06 s per 10 s window; ERes2Net
  embedding 0.59 s vs 0.40 s; MiniLM 0.066 s vs 0.011 s per call),
  though the provider genuinely engaged and outputs matched.
- whisper.cpp with Vulkan was faster than its CPU path on the
  same machine (RTF 0.145 vs 0.191 on the 61.3 s fixture) — but
  OffAir's transcription uses faster-whisper, whose GPU path is
  CUDA-only, so that result does not transfer directly.

On a weak integrated GPU, a provider package can make things
slower; that is what the setting is for. The wins are expected on
NVIDIA discrete GPUs (CUDA transcription + diarization) and are
plausible — but **not yet measured** — for DirectML on modern
Intel/AMD integrated graphics. DirectML behaviour is unproven
until it runs on a real Windows machine; the log line naming the
provider that actually ran is the check.
