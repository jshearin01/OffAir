"""Graphics-card (GPU) acceleration — provider selection, one place.

OffAir is CPU-first: every model runs on the CPU with the standard
install, and that path is unchanged. When the user leaves "Use
graphics card when available" on (the default) AND a GPU provider
package happens to be installed, the ONNX models (sherpa
diarization/embeddings, MiniLM search, ONNX ECAPA, tinyfix) and
faster-whisper (NVIDIA only) use the graphics card instead, with
the CPU always kept as the fallback.

No GPU package is a hard dependency. The standard install ships
CPU-only builds, so on a plain install this module simply reports
"CPU" everywhere and nothing changes. To light the GPU path up a
user installs one of the optional provider packages (see
docs/GPU.md): ``onnxruntime-directml`` on Windows (Intel/AMD/NVIDIA
integrated or discrete), ``onnxruntime-gpu`` for NVIDIA CUDA, or a
sherpa-onnx GPU build for diarization.

Fallback is never silent: every session creation logs which
provider was requested and which one actually engaged, and a GPU
request that ends up on the CPU logs a warning saying so. A GPU
session that fails to build is retried CPU-only, with the failure
reason in the log.
"""
from __future__ import annotations

import logging
import sys
import threading

logger = logging.getLogger("offair.compute")

# ONNX Runtime GPU providers, most preferred first. CoreML accelerates
# ONNX models on Apple Silicon (Neural Engine / Metal) with zero extra
# packages; DirectML handles Windows Intel/AMD/NVIDIA GPUs; CUDA handles
# NVIDIA GPUs; WebGPU is last (plugin EP, e.g. Linux/Vulkan).
GPU_ONNX_PROVIDERS: tuple[str, ...] = (
    "CoreMLExecutionProvider",
    "DmlExecutionProvider",
    "CUDAExecutionProvider",
    "WebGpuExecutionProvider",
)
CPU_ONNX_PROVIDER: str = "CPUExecutionProvider"

# sherpa-onnx takes a provider *string*, not an ORT provider list.
# Its standard PyPI wheel is a CPU-only build: asking it for a GPU
# provider does not raise — it logs "Fallback to cpu!" to stderr
# and runs on CPU (verified Dec 6 2026). There is no API to ask
# which provider actually engaged, so callers log the request and
# that caveat instead of claiming the GPU ran.
SHERPA_GPU_PROVIDER_WINDOWS: str = "directml"
SHERPA_GPU_PROVIDER_MACOS: str = "coreml"
SHERPA_GPU_PROVIDER_OTHER: str = "cuda"


_webgpu_registered = False
_webgpu_lock = threading.Lock()


def _register_webgpu_plugin(ort) -> None:
    """Register the optional WebGPU plugin EP when installed.

    ``onnxruntime-ep-webgpu`` ships as a plugin library: until it
    is registered, ``get_available_providers()`` does not list
    ``WebGpuExecutionProvider``. Absence is normal (CPU-only
    install) and never an error.
    """
    global _webgpu_registered
    if _webgpu_registered:
        return
    with _webgpu_lock:
        if _webgpu_registered:
            return
        try:
            import onnxruntime_ep_webgpu as ep
            ort.register_execution_provider_library(
                ep.get_ep_name(), ep.get_library_path())
            logger.info("WebGPU provider package found and registered")
        except Exception:  # noqa: BLE001 — optional package
            pass
        finally:
            _webgpu_registered = True


def available_onnx_providers() -> list[str]:
    """Providers the installed onnxruntime offers ([] if absent)."""
    try:
        import onnxruntime as ort
    except Exception:  # noqa: BLE001 — absence means CPU-only
        return []
    _register_webgpu_plugin(ort)
    try:
        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return []


def onnx_providers(use_gpu: bool = True,
                   available: list[str] | None = None) -> list[str]:
    """Provider preference list for an ONNX session.

    ``use_gpu`` off, or no GPU provider installed, gives exactly
    ``["CPUExecutionProvider"]`` — the pre-GPU behaviour. Otherwise
    the installed GPU providers in preference order, CPU last so
    ONNX Runtime can place unsupported ops on the CPU.
    """
    if not use_gpu:
        return [CPU_ONNX_PROVIDER]
    if available is None:
        available = available_onnx_providers()
    chosen = [p for p in GPU_ONNX_PROVIDERS if p in available]
    return chosen + [CPU_ONNX_PROVIDER]


def create_onnx_session(model_path, *, use_gpu: bool = True,
                        label: str = "ONNX model",
                        session_options=None,
                        available: list[str] | None = None,
                        session_factory=None):
    """Build an ONNX Runtime session with GPU preference + fallback.

    Logs the providers requested and the ones that actually
    engaged (``session.get_providers()``). If a GPU provider was
    requested but only the CPU engaged, that is logged as a
    warning — a broken GPU path must not hide. If session
    creation raises with a GPU provider in the list, it is
    retried CPU-only and the original failure is logged; a
    CPU-only failure propagates unchanged.
    """
    providers = onnx_providers(use_gpu, available)
    if session_factory is None:
        import onnxruntime as ort
        session_factory = ort.InferenceSession
    try:
        if session_options is not None:
            session = session_factory(str(model_path), session_options,
                                      providers=providers)
        else:
            session = session_factory(str(model_path),
                                      providers=providers)
    except Exception as exc:
        if providers == [CPU_ONNX_PROVIDER]:
            raise
        logger.warning(
            "%s: GPU provider(s) %s failed to build a session (%s) — "
            "falling back to CPU", label, providers[:-1], exc)
        if session_options is not None:
            session = session_factory(str(model_path), session_options,
                                      providers=[CPU_ONNX_PROVIDER])
        else:
            session = session_factory(str(model_path),
                                      providers=[CPU_ONNX_PROVIDER])
        logger.info("%s: running on CPU (GPU fallback)", label)
        return session
    try:
        actual = list(session.get_providers())
    except Exception:  # noqa: BLE001 — logging must not break loading
        actual = []
    gpu_requested = [p for p in providers if p != CPU_ONNX_PROVIDER]
    gpu_actual = [p for p in actual if p != CPU_ONNX_PROVIDER]
    if gpu_requested and not gpu_actual:
        logger.warning(
            "%s: GPU provider(s) %s requested but only %s engaged — "
            "running on CPU", label, gpu_requested, actual or "unknown")
    elif gpu_actual:
        logger.info("%s: running on graphics card via %s (providers: %s)",
                    label, gpu_actual[0], actual)
    else:
        logger.info("%s: running on CPU", label)
    return session


def sherpa_provider(use_gpu: bool = True,
                    platform: str | None = None) -> str:
    """Provider string for sherpa-onnx configs.

    "cpu" when the setting is off. Otherwise "directml" on
    Windows, "coreml" on macOS (Apple Silicon / Neural Engine), and
    "cuda" elsewhere. Note that a CPU-only sherpa-onnx build silently
    falls back to CPU (its own stderr log says so) — see docs/GPU.md.
    """
    if not use_gpu:
        return "cpu"
    plat = platform or sys.platform
    if plat == "win32":
        return SHERPA_GPU_PROVIDER_WINDOWS
    if plat == "darwin":
        return SHERPA_GPU_PROVIDER_MACOS
    return SHERPA_GPU_PROVIDER_OTHER


def log_sherpa_provider(label: str, provider: str) -> None:
    """Log a sherpa provider request with its honest caveat."""
    if provider == "cpu":
        logger.info("%s: running on CPU", label)
    else:
        logger.info(
            "%s: hardware acceleration requested via sherpa provider %r "
            "(a CPU-only sherpa-onnx build falls back to CPU and "
            "says so in its own log; OffAir cannot confirm which "
            "provider engaged)", label, provider)


def cuda_device_count() -> int:
    """NVIDIA CUDA devices CTranslate2 can see (0 when unavailable)."""
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001 — absence means CPU-only
        return 0


def is_apple_silicon() -> bool:
    """True on macOS arm64 (Apple Silicon M-series)."""
    import platform as _platform

    return sys.platform == "darwin" and _platform.machine().lower() in (
        "arm64", "aarch64"
    )


def mlx_whisper_available() -> bool:
    """True on Apple Silicon when the optional ``mlx-whisper`` package is installed."""
    if not is_apple_silicon():
        return False
    try:
        import mlx_whisper  # noqa: F401  # type: ignore[import-not-found]
        return True
    except Exception:  # noqa: BLE001 — optional acceleration package
        return False


def whisper_device(use_gpu: bool = True,
                   cuda_count: int | None = None) -> tuple[str, str]:
    """(device, compute_type) for faster-whisper.

    CUDA when the setting is on and CTranslate2 sees an NVIDIA
    GPU; otherwise exactly the historical CPU/int8 pair.
    ``int8_float16`` is faster-whisper's recommended GPU compute
    type (int8 weights, float16 activations).
    """
    if not use_gpu:
        return "cpu", "int8"
    if cuda_count is None:
        cuda_count = cuda_device_count()
    if cuda_count > 0:
        return "cuda", "int8_float16"
    return "cpu", "int8"


def active_compute_summary(use_gpu: bool = True) -> str:
    """Human-readable one-line summary of the active compute accelerator."""
    if not use_gpu:
        return "CPU (hardware acceleration disabled)"
    parts: list[str] = []
    if mlx_whisper_available():
        parts.append("Apple Silicon MLX")
    if cuda_device_count() > 0:
        parts.append("NVIDIA CUDA")
    providers = [p for p in onnx_providers(True) if p != CPU_ONNX_PROVIDER]
    for prov, label in (
        ("CoreMLExecutionProvider", "Apple CoreML"),
        ("DmlExecutionProvider", "DirectML"),
        ("CUDAExecutionProvider", "ONNX CUDA"),
        ("WebGpuExecutionProvider", "WebGPU"),
    ):
        if prov in providers and label not in parts:
            parts.append(label)
    if not parts:
        return "CPU (no GPU provider installed)"
    return " + ".join(parts) + " (CPU fallback)"
