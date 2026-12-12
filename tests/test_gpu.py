"""Tests for GPU backends and the background sampler."""

from __future__ import annotations

import plistlib
import subprocess
import threading
from unittest.mock import MagicMock, call, patch

import pytest

from watt_a_beat.gpu import (
    GPUSampleError,
    GPUSampler,
    parse_ioreg_output,
    parse_nvidia_smi_output,
    parse_powermetrics_output,
    resolve_backend,
    sample_ioreg,
    sample_nvidia_smi,
    sample_once,
)

SAMPLE_OUTPUT = """
**** GPU usage ****
GPU HW active frequency: 444 MHz
GPU HW active residency:  22.25% (444 MHz:  22%)
GPU idle residency:  77.75%
GPU Power: 223 mW
"""


def test_parse_active_residency() -> None:
    assert parse_powermetrics_output(SAMPLE_OUTPUT) == pytest.approx(22.25)


def test_parse_idle_fallback() -> None:
    text = "GPU idle residency:  90.00%\n"
    assert parse_powermetrics_output(text) == pytest.approx(10.0)


def test_parse_clamps_high_values() -> None:
    text = "GPU HW active residency: 150.0%\n"
    assert parse_powermetrics_output(text) == 100.0


def test_parse_missing_raises() -> None:
    with pytest.raises(GPUSampleError, match="residency"):
        parse_powermetrics_output("no gpu here")


def test_sample_once_success() -> None:
    result = MagicMock(
        returncode=0,
        stdout=SAMPLE_OUTPUT,
        stderr="",
    )
    with patch("watt_a_beat.gpu.subprocess.run", return_value=result) as run:
        usage = sample_once(interval_ms=200)
    assert usage == pytest.approx(22.25)
    cmd = run.call_args.args[0]
    assert cmd[0] == "powermetrics"
    assert "-i" in cmd and "200" in cmd


@pytest.mark.parametrize("message", [
    "powermetrics must be invoked as the superuser\n",
    "must run as root",
    "Permission denied",
    "Operation not permitted",
])
def test_sample_once_requires_root(message: str) -> None:
    result = MagicMock(returncode=1, stdout="", stderr=message)
    with (
        patch("watt_a_beat.gpu.subprocess.run", return_value=result),
        pytest.raises(GPUSampleError, match="sudo uv run watt-a-beat --backend powermetrics"),
    ):
        sample_once()


def test_sample_once_exit_one_preserves_diagnostics() -> None:
    result = MagicMock(returncode=1, stdout="unknown sampler: gpu_power", stderr="invalid --root-path\n")
    with (
        patch("watt_a_beat.gpu.subprocess.run", return_value=result),
        pytest.raises(GPUSampleError) as error,
    ):
        sample_once()
    assert str(error.value) == "powermetrics failed (exit 1): unknown sampler: gpu_power invalid --root-path"


def test_sample_once_missing_binary() -> None:
    with (
        patch(
            "watt_a_beat.gpu.subprocess.run",
            side_effect=FileNotFoundError("powermetrics"),
        ),
        pytest.raises(GPUSampleError, match="not found"),
    ):
        sample_once()


def test_sample_once_os_error() -> None:
    with (
        patch(
            "watt_a_beat.gpu.subprocess.run",
            side_effect=PermissionError("denied"),
        ),
        pytest.raises(GPUSampleError, match="Could not run powermetrics"),
    ):
        sample_once()


def test_sample_once_timeout() -> None:
    with (
        patch(
            "watt_a_beat.gpu.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="powermetrics", timeout=1),
        ),
        pytest.raises(GPUSampleError, match="timed out"),
    ):
        sample_once()


@pytest.mark.parametrize(
    ("payload", "usage"),
    [
        ([{"PerformanceStatistics": {"Device Utilization %": 27}}], 27.0),
        (
            [
                {"PerformanceStatistics": {"Device Utilization %": 12}},
                {"PerformanceStatistics": {"Device Utilization %": 64}},
            ],
            64.0,
        ),
        ([{"PerformanceStatistics": {"GPU Activity(%)": 38}}], 38.0),
        ([{"PerformanceStatistics": {"Device Utilization %": 150}}], 100.0),
        ([{"PerformanceStatistics": {"Device Utilization %": -5}}], 0.0),
        ({"PerformanceStatistics": {"Device Utilization %": 19}}, 19.0),
    ],
)
def test_parse_ioreg_output(payload: object, usage: float) -> None:
    assert parse_ioreg_output(plistlib.dumps(payload)) == usage


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (b"  \n", "Empty output from ioreg"),
        (b"not a plist", "Could not parse ioreg plist"),
        (plistlib.dumps([]), "Could not find GPU utilization"),
        (
            plistlib.dumps([{"PerformanceStatistics": {"Device Utilization %": True}}]),
            "Could not find GPU utilization",
        ),
        (
            plistlib.dumps([{"PerformanceStatistics": {"Renderer Utilization %": 10}}]),
            "Could not find GPU utilization",
        ),
    ],
)
def test_parse_ioreg_output_errors(data: bytes, match: str) -> None:
    with pytest.raises(GPUSampleError, match=match):
        parse_ioreg_output(data)


def test_sample_ioreg_success() -> None:
    cmd = ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator", "-a"]
    stdout = plistlib.dumps([{"PerformanceStatistics": {"Device Utilization %": 41}}])
    result = subprocess.CompletedProcess(cmd, 0, stdout, b"")
    with patch("watt_a_beat.gpu.subprocess.run", return_value=result) as run:
        assert sample_ioreg(timeout=2.5) == 41.0

    run.assert_called_once_with(cmd, capture_output=True, timeout=2.5, check=False)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (FileNotFoundError("ioreg"), "ioreg not found"),
        (PermissionError("denied"), "Could not run ioreg"),
        (subprocess.TimeoutExpired("ioreg", 5.0), r"ioreg timed out\."),
    ],
)
def test_sample_ioreg_cannot_run(failure: Exception, message: str) -> None:
    with (
        patch("watt_a_beat.gpu.subprocess.run", side_effect=failure),
        pytest.raises(GPUSampleError, match=message),
    ):
        sample_ioreg()


def test_sample_ioreg_exit_error() -> None:
    result = subprocess.CompletedProcess(
        ["ioreg"], 1, b"bad\n", b"registry error\n"
    )
    with (
        patch("watt_a_beat.gpu.subprocess.run", return_value=result),
        pytest.raises(GPUSampleError, match=r"ioreg failed \(exit 1\): bad registry error$") as exc_info,
    ):
        sample_ioreg()
    assert "\n" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("output", "usage"),
    [
        ("0\n", 0.0),
        (" 43.5 \r\n\r\n12\r\n36\r\n", 43.5),
        ("[n/a]\n[NOT SUPPORTED]\nN/a\nNaN\n+inf\n-inf\n28\n", 28.0),
        ("101\n20\n", 100.0),
        ("-6\n-2\n", 0.0),
    ],
)
def test_parse_nvidia_smi_output(output: str, usage: float) -> None:
    assert parse_nvidia_smi_output(output) == usage


@pytest.mark.parametrize(
    ("output", "expected_raw"),
    [
        (" \n\t", ""),
        ("[N/A]\n[Not Supported]\nN/A", "[N/A] [Not Supported] N/A"),
        ("nan\ninf\n-inf", "nan inf -inf"),
        ("garbage", "garbage"),
    ],
)
def test_parse_nvidia_smi_without_valid_values(output: str, expected_raw: str) -> None:
    with pytest.raises(GPUSampleError, match="No valid GPU utilization") as exc_info:
        parse_nvidia_smi_output(output)
    assert "MIG" in str(exc_info.value)
    if expected_raw:
        assert expected_raw in str(exc_info.value)


@pytest.mark.parametrize(
    ("gpu", "timeout", "expected_timeout", "output", "usage"),
    [
        (None, None, 5.0, "14\n65\n", 65.0),
        ("0", None, 5.0, "0\n", 0.0),
        ("GPU-example", 1.5, 1.5, "33\n", 33.0),
    ],
)
def test_sample_nvidia_smi_success(
    gpu: str | None,
    timeout: float | None,
    expected_timeout: float,
    output: str,
    usage: float,
) -> None:
    cmd = ["nvidia-smi"]
    if gpu is not None:
        cmd.append(f"--id={gpu}")
    cmd.extend(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
    result = subprocess.CompletedProcess(cmd, 0, output, "99\n")
    kwargs = {} if timeout is None else {"timeout": timeout}
    with patch("watt_a_beat.gpu.subprocess.run", return_value=result) as run:
        assert sample_nvidia_smi(gpu=gpu, **kwargs) == usage

    run.assert_called_once_with(
        cmd, capture_output=True, text=True, timeout=expected_timeout, check=False
    )


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (FileNotFoundError("nvidia-smi"), "nvidia-smi not found.*NVIDIA driver.*PATH"),
        (PermissionError("denied"), "Could not run nvidia-smi"),
        (subprocess.TimeoutExpired("nvidia-smi", 5.0), r"nvidia-smi timed out\."),
    ],
)
def test_sample_nvidia_smi_cannot_run(failure: Exception, message: str) -> None:
    with (
        patch("watt_a_beat.gpu.subprocess.run", side_effect=failure),
        pytest.raises(GPUSampleError, match=message),
    ):
        sample_nvidia_smi()


@pytest.mark.parametrize(
    ("gpu", "rc", "stdout", "stderr", "message"),
    [
        ("99", 6, "No devices were found\n", "", "no NVIDIA GPU devices for --gpu '99'"),
        (None, 6, "", "No devices were found\n", r"no NVIDIA GPU devices\."),
        (
            None,
            9,
            "NVIDIA-SMI has failed because it couldn't communicate\n",
            "Make sure that the latest NVIDIA driver is installed.\n",
            r"nvidia-smi failed \(exit 9\): NVIDIA-SMI has failed because it couldn't communicate Make sure that the latest NVIDIA driver is installed\.$",
        ),
        (
            None, 2, "", "Unexpected error\n",
            r"nvidia-smi failed \(exit 2\): Unexpected error$",
        ),
    ],
)
def test_sample_nvidia_smi_exit_error(
    gpu: str | None, rc: int, stdout: str, stderr: str, message: str
) -> None:
    result = subprocess.CompletedProcess(["nvidia-smi"], rc, stdout, stderr)
    with (
        patch("watt_a_beat.gpu.subprocess.run", return_value=result),
        pytest.raises(GPUSampleError, match=message) as exc_info,
    ):
        sample_nvidia_smi(gpu=gpu)
    assert "\n" not in str(exc_info.value)


def test_resolve_explicit_backends() -> None:
    with patch("watt_a_beat.gpu.shutil.which") as which:
        apple = resolve_backend("apple")
        powermetrics = resolve_backend("powermetrics")
        nvidia = resolve_backend("nvidia")

    which.assert_not_called()
    assert apple.description == "macOS GPU via ioreg"
    assert not apple.supports_gpu_select
    assert powermetrics.description == "Apple Silicon GPU via powermetrics"
    assert not powermetrics.supports_gpu_select
    assert nvidia.description == "NVIDIA GPU via nvidia-smi"
    assert nvidia.supports_gpu_select
    with pytest.raises(ValueError, match="Unknown GPU backend.*unknown"):
        resolve_backend("unknown")


@pytest.mark.parametrize(("platform", "backend"), [("darwin", "apple"), ("linux", "nvidia")])
def test_resolve_auto_backend(platform: str, backend: str) -> None:
    with (
        patch("watt_a_beat.gpu.sys.platform", platform),
        patch("watt_a_beat.gpu.shutil.which", return_value="/bin/nvidia-smi") as which,
    ):
        assert resolve_backend() is resolve_backend(backend)
    if platform == "darwin":
        which.assert_not_called()
    else:
        which.assert_called_once_with("nvidia-smi")


def test_resolve_auto_without_backend() -> None:
    with (
        patch("watt_a_beat.gpu.sys.platform", "linux"),
        patch("watt_a_beat.gpu.shutil.which", return_value=None),
        pytest.raises(GPUSampleError, match="--backend apple.*macOS.*--backend nvidia.*nvidia-smi"),
    ):
        resolve_backend()


def test_sampler_apple_start_uses_ioreg() -> None:
    sampler = GPUSampler(interval_ms=250, backend="apple")
    with (
        patch("watt_a_beat.gpu.sample_ioreg", return_value=24.0) as sample,
        patch("watt_a_beat.gpu.threading.Thread") as thread,
    ):
        sampler.start()

    sample.assert_called_once_with()
    thread.return_value.start.assert_called_once_with()
    assert sampler.usage == 24.0


def test_sampler_nvidia_start_probes_selected_gpu() -> None:
    sampler = GPUSampler(interval_ms=250, backend="nvidia", gpu="GPU-example")
    with (
        patch("watt_a_beat.gpu.sample_nvidia_smi", return_value=35.0) as sample,
        patch("watt_a_beat.gpu.threading.Thread") as thread,
    ):
        sampler.start()

    sample.assert_called_once_with(gpu="GPU-example")
    thread.return_value.start.assert_called_once_with()
    assert sampler.usage == 35.0


@pytest.mark.parametrize(("elapsed", "delay"), [(0.2, 0.3), (0.6, 0.01)])
def test_sampler_paces_background_samples(elapsed: float, delay: float) -> None:
    sampler = GPUSampler(interval_ms=500, backend="nvidia", gpu="0")
    now = 10.0

    def fake_sample(*, gpu: str | None = None) -> float:
        nonlocal now
        assert gpu == "0"
        now += elapsed
        return 42.0

    with (
        patch.object(sampler, "_stop") as stop,
        patch("watt_a_beat.gpu.sample_nvidia_smi", side_effect=fake_sample) as sample,
        patch("watt_a_beat.gpu.time.monotonic", side_effect=lambda: now),
    ):
        stop.is_set.side_effect = [False, True]
        sampler._run()

    sample.assert_called_once_with(gpu="0")
    stop.wait.assert_called_once_with(pytest.approx(delay))
    assert sampler.usage == 42.0


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (GPUSampleError("test error"), "test error"),
        (RuntimeError("test error"), "Unexpected sampler error: test error"),
    ],
)
def test_sampler_error_backoff_and_recovery(failure: Exception, message: str) -> None:
    sampler = GPUSampler(interval_ms=500, backend="powermetrics")
    now = 10.0

    def fake_sample(_interval_ms: int) -> float:
        nonlocal now
        if now == 10.0:
            now += 0.05
            raise failure
        now += 0.5  # powermetrics blocks for interval_ms
        return 50.0

    with (
        patch.object(sampler, "_stop") as stop,
        patch("watt_a_beat.gpu.sample_once", side_effect=fake_sample),
        patch("watt_a_beat.gpu.time.monotonic", side_effect=lambda: now),
    ):
        stop.is_set.side_effect = [False, False, True]
        errors = []
        stop.wait.side_effect = lambda _: errors.append(sampler.error)
        sampler._run()

    assert stop.wait.call_args_list == [call(1.0), call(0.01)]
    assert errors == [message, None]
    assert sampler.usage == 50.0


def test_sampler_stop_waits_for_blocked_worker() -> None:
    sampler = GPUSampler(backend="powermetrics")
    sampling = threading.Event()
    release = threading.Event()
    stopped = threading.Event()
    joining = threading.Event()

    def sample(interval_ms: int) -> float:
        if threading.current_thread() is threading.main_thread():
            return 12.0
        sampling.set()
        release.wait()
        return 34.0

    def stop() -> None:
        try:
            sampler.stop()
        finally:
            stopped.set()
            joining.set()

    stopper = threading.Thread(target=stop)
    worker = None
    with patch("watt_a_beat.gpu.sample_once", side_effect=sample):
        try:
            sampler.start()
            worker = sampler._thread
            assert worker is not None
            assert sampling.wait(1.0)
            real_join = worker.join

            def join(timeout: float | None = None) -> None:
                if timeout is None:
                    joining.set()
                # Expire finite joins immediately, without waiting two seconds.
                real_join(timeout=0.0 if timeout is not None else None)

            with patch.object(worker, "join", side_effect=join):
                stopper.start()
                assert joining.wait(1.0)
                assert not stopped.is_set()
                assert sampler._thread is worker
                assert worker.is_alive()
                sampler.start()
                assert sampler._thread is worker
        finally:
            release.set()
            if stopper.ident is not None:
                stopper.join()
            sampler.stop()
            if worker is not None:
                worker.join()

    assert stopped.is_set()
    assert not worker.is_alive()
    assert sampler._thread is None
    assert sampler.usage == 34.0


def test_stopped_sampler_restarts_background_sampling() -> None:
    sampler = GPUSampler(backend="powermetrics")
    first_sampling = threading.Event()
    restarted_sampling = threading.Event()
    initial_usages = iter([10.0, 30.0])
    background_samples = iter([(first_sampling, 20.0), (restarted_sampling, 40.0)])

    def sample(interval_ms: int) -> float:
        if threading.current_thread() is threading.main_thread():
            return next(initial_usages)
        sampling, usage = next(background_samples)
        sampling.set()
        sampler._stop.wait()
        return usage

    with patch("watt_a_beat.gpu.sample_once", side_effect=sample):
        try:
            sampler.start()
            first_worker = sampler._thread
            assert first_worker is not None
            assert first_sampling.wait(1.0)
            assert sampler.usage == 10.0
            sampler.start()
            assert sampler._thread is first_worker
            sampler.stop()
            assert not first_worker.is_alive()
            assert sampler._thread is None
            assert sampler.usage == 20.0
            sampler.stop()

            sampler.start()
            restarted_worker = sampler._thread
            assert restarted_worker is not None
            assert restarted_worker is not first_worker
            assert restarted_sampling.wait(1.0)
            assert sampler.usage == 30.0
            sampler.stop()
            assert not restarted_worker.is_alive()
            assert sampler._thread is None
            assert sampler.usage == 40.0
        finally:
            sampler.stop()
