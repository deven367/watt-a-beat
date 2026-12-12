"""GPU usage sampling backends and background polling."""

from __future__ import annotations

import math
import plistlib
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from watt_a_beat.spec import SPEC

_DEFAULT_INTERVAL_MS = SPEC["synth"]["interval_ms"]
_ACTIVE_RE = re.compile(r"GPU HW active residency:\s*([\d.]+)%")
_IDLE_RE = re.compile(r"GPU idle residency:\s*([\d.]+)%")


class GPUSampleError(RuntimeError):
    """Raised when GPU usage cannot be sampled."""


def parse_powermetrics_output(text: str) -> float:
    """Parse GPU utilization percent from powermetrics gpu_power output."""
    match = _ACTIVE_RE.search(text)
    if match:
        return _clamp(float(match.group(1)))

    match = _IDLE_RE.search(text)
    if match:
        return _clamp(100.0 - float(match.group(1)))

    raise GPUSampleError(
        "Could not find GPU residency in powermetrics output. "
        "Is this an Apple Silicon Mac?"
    )


def _clamp(value: float) -> float:
    return max(0.0, min(100.0, value))


def sample_once(
    interval_ms: int = _DEFAULT_INTERVAL_MS, timeout: float | None = None
) -> float:
    """Run one powermetrics sample and return GPU usage 0–100."""
    if timeout is None:
        timeout = max(5.0, interval_ms / 1000.0 + 3.0)

    cmd = [
        "powermetrics",
        "--samplers",
        "gpu_power",
        "-i",
        str(interval_ms),
        "-n",
        "1",
        "--hide-cpu-duty-cycle",
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise GPUSampleError(
            "powermetrics not found. This tool requires macOS."
        ) from exc
    except OSError as exc:
        raise GPUSampleError(f"Could not run powermetrics: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise GPUSampleError("powermetrics timed out.") from exc

    combined = f"{result.stdout or ''}\n{result.stderr or ''}".strip()
    if result.returncode != 0:
        if re.search(
            r"\b(superuser|as root|requires? root|root privileges|permission denied|operation not permitted)\b",
            combined, re.IGNORECASE,
        ):
            raise GPUSampleError(
                "powermetrics requires root. Run sudo uv run watt-a-beat --backend powermetrics"
            )
        detail = " ".join(combined.split()) or "no diagnostic output"
        raise GPUSampleError(f"powermetrics failed (exit {result.returncode}): {detail}")

    return parse_powermetrics_output(combined)


def parse_ioreg_output(data: bytes) -> float:
    """Parse GPU utilization percent from `ioreg -r -d 1 -c IOAccelerator -a`."""
    if not data.strip():
        raise GPUSampleError(
            "Empty output from ioreg. Could not find an IOAccelerator GPU."
        )
    try:
        parsed = plistlib.loads(data)
    except (plistlib.InvalidFileException, ValueError, TypeError) as exc:
        raise GPUSampleError(f"Could not parse ioreg plist output: {exc}") from exc

    entries = parsed if isinstance(parsed, list) else [parsed] if isinstance(parsed, dict) else []
    values: list[float] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        stats = entry.get("PerformanceStatistics")
        if not isinstance(stats, dict):
            continue
        raw = stats.get("Device Utilization %")
        if raw is None:
            raw = stats.get("GPU Activity(%)")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
            values.append(float(raw))

    if not values:
        raise GPUSampleError(
            "Could not find GPU utilization in ioreg IOAccelerator output."
        )
    return _clamp(max(values))


def sample_ioreg(timeout: float = 5.0) -> float:
    """Query macOS GPU utilization via ioreg without root privileges."""
    cmd = ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator", "-a"]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise GPUSampleError("ioreg not found. This backend requires macOS.") from exc
    except OSError as exc:
        raise GPUSampleError(f"Could not run ioreg: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise GPUSampleError("ioreg timed out.") from exc

    if result.returncode != 0:
        stdout = (result.stdout or b"").decode("utf-8", errors="replace")
        stderr = (result.stderr or b"").decode("utf-8", errors="replace")
        combined = " ".join((stdout + " " + stderr).split())
        raise GPUSampleError(f"ioreg failed (exit {result.returncode}): {combined}")

    return parse_ioreg_output(result.stdout or b"")


def parse_nvidia_smi_output(text: str) -> float:
    """Return the highest usable utilization reading across visible GPUs."""
    values = []
    for line in text.splitlines():
        try:
            value = float(line.strip())
        except ValueError:
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        raw = " ".join(text.split())
        detail = f": {raw}" if raw else ""
        raise GPUSampleError(
            f"No valid GPU utilization values in nvidia-smi output{detail} "
            "(MIG or unsupported GPU telemetry?)."
        )
    return _clamp(max(values))


def sample_nvidia_smi(
    gpu: str | None = None,
    timeout: float = 5.0,
) -> float:
    """Query one NVIDIA GPU or all visible NVIDIA GPUs for utilization."""
    cmd = ["nvidia-smi"]
    if gpu is not None:
        cmd.append(f"--id={gpu}")
    cmd.extend(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise GPUSampleError(
            "nvidia-smi not found. Check that the NVIDIA driver is installed "
            "and nvidia-smi is on PATH."
        ) from exc
    except OSError as exc:
        raise GPUSampleError(f"Could not run nvidia-smi: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise GPUSampleError("nvidia-smi timed out.") from exc

    if result.returncode != 0:
        combined = " ".join(((result.stdout or "") + " " + (result.stderr or "")).split())
        if "no devices were found" in combined.lower():
            selection = f" for --gpu {gpu!r}" if gpu is not None else ""
            raise GPUSampleError(f"nvidia-smi found no NVIDIA GPU devices{selection}.")
        raise GPUSampleError(f"nvidia-smi failed (exit {result.returncode}): {combined}")

    return parse_nvidia_smi_output(result.stdout)


@dataclass(frozen=True)
class GPUBackend:
    """Sampling function and capabilities for a GPU tool."""

    description: str
    supports_gpu_select: bool
    sample: Callable[[int, str | None], float]


# Lambdas late-bind module globals so tests can patch the sample_* functions.
_BACKENDS = {
    "apple": GPUBackend(
        "macOS GPU via ioreg",
        supports_gpu_select=False,
        sample=lambda _interval_ms, _gpu: sample_ioreg(),
    ),
    "powermetrics": GPUBackend(
        "Apple Silicon GPU via powermetrics",
        supports_gpu_select=False,
        sample=lambda interval_ms, _gpu: sample_once(interval_ms),
    ),
    "nvidia": GPUBackend(
        "NVIDIA GPU via nvidia-smi",
        supports_gpu_select=True,
        sample=lambda _interval_ms, gpu: sample_nvidia_smi(gpu=gpu),
    ),
}
BACKEND_NAMES = ("auto", *_BACKENDS)


def resolve_backend(backend: str = "auto") -> GPUBackend:
    """Resolve the requested backend or detect one from the host."""
    if backend == "auto":
        if sys.platform == "darwin":
            return _BACKENDS["apple"]
        if shutil.which("nvidia-smi"):
            return _BACKENDS["nvidia"]
        raise GPUSampleError(
            "No GPU backend detected. Supported backends are --backend apple "
            "(or powermetrics) on macOS and --backend nvidia via nvidia-smi."
        )
    try:
        return _BACKENDS[backend]
    except KeyError:
        raise ValueError(f"Unknown GPU backend {backend!r}.") from None


@dataclass
class GPUSampler:
    """Background poller that keeps the latest GPU usage percent."""

    interval_ms: int = _DEFAULT_INTERVAL_MS
    backend: str = "auto"
    gpu: str | None = None
    _backend: GPUBackend = field(init=False)
    _lifecycle: threading.Lock = field(default_factory=threading.Lock, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _usage: float = field(default=0.0, init=False)
    _error: str | None = field(default=None, init=False)
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._backend = resolve_backend(self.backend)
        if self.gpu is not None and not self._backend.supports_gpu_select:
            raise ValueError(
                f"GPU selection is not supported by {self._backend.description}."
            )

    @property
    def backend_description(self) -> str:
        return self._backend.description

    @property
    def usage(self) -> float:
        with self._lock:
            return self._usage

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    def start(self) -> None:
        # A worker still being joined counts as running. Don't queue a restart.
        if self._thread is not None:
            return
        with self._lifecycle:
            if self._thread is not None:
                return
            usage = self._backend.sample(self.interval_ms, self.gpu)
            with self._lock:
                self._usage = usage
                self._error = None
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run_if_current, name="gpu-sampler", daemon=True
            )
            try:
                self._thread.start()
            except BaseException:
                self._stop_worker()
                raise

    def stop(self) -> None:
        with self._lifecycle:
            self._stop_worker()

    def _stop_worker(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join()
        self._thread = None

    def _run_if_current(self) -> None:
        # An interrupted Thread.start() can finish after a later restart.
        if threading.current_thread() is self._thread:
            self._run()

    def _run(self) -> None:
        interval_s = self.interval_ms / 1000.0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                usage = self._backend.sample(self.interval_ms, self.gpu)
            except Exception as exc:  # noqa: BLE001 — keep drone alive
                with self._lock:
                    self._error = (
                        str(exc) if isinstance(exc, GPUSampleError)
                        else f"Unexpected sampler error: {exc}"
                    )
                self._stop.wait(1.0)
                continue

            with self._lock:
                self._usage = usage
                self._error = None
            delay = max(0.01, interval_s - (time.monotonic() - started))
            self._stop.wait(delay)
