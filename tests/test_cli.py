"""Tests for CLI argument handling."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from watt_a_beat.audio import DroneSynth
from watt_a_beat.cli import build_parser, choose_track, main
from watt_a_beat.gpu import GPUSampleError, GPUSampler


def test_parser_backend_defaults() -> None:
    defaults = build_parser().parse_args([])
    assert defaults.backend == "auto"
    assert defaults.gpu is None


def test_parser_rejects_unknown_backend(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--backend", "unknown"])
    assert exc.value.code == 2
    assert "invalid choice: 'unknown'" in capsys.readouterr().err


@pytest.mark.parametrize("gpu", ["", " \t"])
def test_main_rejects_blank_gpu(gpu: str, capsys: pytest.CaptureFixture[str]) -> None:
    with patch("watt_a_beat.cli.GPUSampler") as sampler:
        assert main(["--backend", "nvidia", "--gpu", gpu]) == 2
    sampler.assert_not_called()
    assert "--gpu must be a non-empty GPU identifier" in capsys.readouterr().err


@pytest.mark.parametrize("backend", ["apple", "powermetrics", "auto"])
def test_main_rejects_gpu_for_macos_backends(
    backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with (
        patch("watt_a_beat.gpu.sys.platform", "darwin"),
        patch("watt_a_beat.gpu.shutil.which") as which,
        patch("watt_a_beat.cli.choose_track") as choose_track,
    ):
        assert main(["--backend", backend, "--gpu", "0"]) == 2
    which.assert_not_called()
    choose_track.assert_not_called()
    assert "GPU selection is not supported by" in capsys.readouterr().err


def test_main_rejects_unknown_track_before_backend_detection(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (
        patch("watt_a_beat.gpu.sys.platform", "linux"),
        patch("watt_a_beat.gpu.shutil.which", return_value=None),
    ):
        assert main(["--track", "bogus", "--no-drums"]) == 2
    assert "Unknown track" in capsys.readouterr().err


def test_main_reports_no_detected_backend(capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch("watt_a_beat.gpu.sys.platform", "linux"),
        patch("watt_a_beat.gpu.shutil.which", return_value=None),
        patch("watt_a_beat.cli.DroneSynth") as synth,
    ):
        assert main(["--track", "hum", "--no-drums"]) == 1
    synth.assert_not_called()
    assert "No GPU backend detected" in capsys.readouterr().err


def test_main_reports_detected_nvidia_startup_error(capsys: pytest.CaptureFixture[str]) -> None:
    result = subprocess.CompletedProcess(["nvidia-smi"], 6, "No devices were found\n", "")
    with (
        patch("watt_a_beat.gpu.sys.platform", "linux"),
        patch("watt_a_beat.gpu.shutil.which", return_value="/bin/nvidia-smi"),
        patch("watt_a_beat.gpu.subprocess.run", return_value=result),
        patch("watt_a_beat.cli.DroneSynth") as synth,
    ):
        assert main(["--track", "hum", "--no-drums", "--gpu", "99"]) == 1
    synth.return_value.start.assert_not_called()
    output = capsys.readouterr()
    assert "sampling NVIDIA GPU via nvidia-smi" in output.out
    assert "no NVIDIA GPU devices for --gpu '99'" in output.err


def test_choose_track_invalid() -> None:
    with pytest.raises(ValueError, match="Unknown track"):
        choose_track("nope")


@pytest.fixture
def cli_devices():
    """Stand-ins for the sampler and synth when testing CLI and GUI wiring."""
    with (
        patch("watt_a_beat.cli.GPUSampler") as sampler,
        patch("watt_a_beat.cli.DroneSynth") as synth,
    ):
        sampler.return_value = MagicMock(
            usage=12.5, error=None, backend_description="NVIDIA GPU via nvidia-smi"
        )
        synth.return_value = MagicMock(
            current_usage=12.5, current_hz=168, track_id="warm", drums_enabled=True, drum_bpm=96
        )
        yield sampler, synth


def test_main_passes_flags_to_sampler_and_synth(cli_devices, capsys) -> None:
    sampler, synth = cli_devices
    with patch("watt_a_beat.cli.time.sleep", side_effect=KeyboardInterrupt):
        code = main([
            "--track", "warm", "--drums", "--drum-level", "0.4", "--glide", "0", "--smooth", "0",
            "--backend", "nvidia", "--gpu", " GPU-example ", "--interval", "250",
        ])

    assert code == 0
    sampler.assert_called_once_with(interval_ms=250, backend="nvidia", gpu="GPU-example")
    options = synth.call_args.kwargs
    assert options["track"] == "warm"
    assert options["drums"] is True
    assert options["drum_level"] == pytest.approx(0.4)
    assert options["glide_ms"] == options["smooth_ms"] == 0
    assert "sampling NVIDIA GPU via nvidia-smi" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("option", "value"),
    [
        (option, value)
        for option in ("octaves", "glide", "smooth", "volume", "drum-level")
        for value in ("nan", "inf", "-inf")
    ]
    + [("glide", "-1"), ("smooth", "-1"), ("volume", "0"), ("drum-level", "2"), ("root", "G9")]
    + [("octaves", span) for span in ("1e308", "1020", "8")],
)
def test_main_rejects_invalid_settings_before_sampling(option: str, value: str) -> None:
    with patch("watt_a_beat.cli.GPUSampler", side_effect=AssertionError("runtime started")):
        assert main([f"--{option}={value}", "--track", "hum", "--no-drums"]) == 2


@pytest.fixture
def playback():
    """Run the real sampler and synth lifecycle with fake hardware."""
    sampler = GPUSampler(backend="apple")
    with (
        patch("watt_a_beat.gpu.sample_ioreg", return_value=12.5) as sample,
        patch("watt_a_beat.audio.sd.OutputStream") as output,
        patch("watt_a_beat.cli.GPUSampler", return_value=sampler),
    ):
        try:
            yield sampler, sample, output.return_value
        finally:
            sampler.stop()


@pytest.mark.parametrize(
    ("stage", "failure", "code"),
    [
        ("sampler", GPUSampleError("sampling failed"), 1),
        ("sampler", KeyboardInterrupt(), 130),
        ("audio", RuntimeError("start failed"), 1),
        ("audio", KeyboardInterrupt(), 130),
    ],
)
def test_startup_failure_cleans_up(
    playback, stage: str, failure: BaseException, code: int
) -> None:
    sampler, sample, stream = playback
    if stage == "sampler":
        sample.side_effect = failure
    else:
        stream.start.side_effect = failure
    assert main(["--track", "hum", "--no-drums"]) == code
    assert sampler._thread is None
    if stage == "audio":
        stream.close.assert_called_once()
    else:
        stream.start.assert_not_called()


def test_audio_stop_failure_closes_stream_and_stops_sampler(playback) -> None:
    sampler, _, stream = playback
    stream.stop.side_effect = RuntimeError("stop failed")
    with (
        patch("watt_a_beat.cli.time.sleep", side_effect=KeyboardInterrupt),
        pytest.raises(RuntimeError, match="stop failed"),
    ):
        main(["--track", "hum", "--no-drums"])
    stream.close.assert_called_once()
    assert sampler._thread is None


def test_main_gui_runs_widget_and_cleans_up(cli_devices, capsys) -> None:
    sampler_cls, synth_cls = cli_devices

    def tick(*, synth, mapper, sampler, on_tick) -> None:
        assert synth is synth_cls.return_value
        assert sampler is sampler_cls.return_value
        on_tick()

    with patch("watt_a_beat.cli.run_gui", side_effect=tick) as launcher:
        assert main(["--track", "warm", "--drums", "--gui"]) == 0

    launcher.assert_called_once()
    assert synth_cls.return_value.set_usage.call_count == 2  # priming and the first GUI tick
    synth_cls.return_value.stop.assert_called_once_with()
    sampler_cls.return_value.stop.assert_called_once_with()
    assert "close the widget" in capsys.readouterr().out


def test_main_gui_startup_error_cleans_up(cli_devices, capsys) -> None:
    sampler, synth = cli_devices
    with patch("watt_a_beat.cli.run_gui", side_effect=RuntimeError("no display")):
        assert main(["--track", "hum", "--no-drums", "--gui"]) == 1

    synth.return_value.stop.assert_called_once_with()
    sampler.return_value.stop.assert_called_once_with()
    assert "no display" in capsys.readouterr().err


def test_audio_starts_primed_at_initial_gpu_reading() -> None:
    sampler = MagicMock(usage=80.0)
    stream = MagicMock()
    synth = DroneSynth(drums=False)

    def start():
        sampler.start.assert_called_once()
        assert synth.current_usage == 80
        assert synth.current_hz == pytest.approx(783.9909)
        raise KeyboardInterrupt

    stream.start.side_effect = start
    with (
        patch("watt_a_beat.cli.GPUSampler", return_value=sampler),
        patch("watt_a_beat.cli.DroneSynth", return_value=synth),
        patch("watt_a_beat.audio.sd.OutputStream", return_value=stream),
    ):
        assert main(["--root", "C4", "--track", "hum", "--no-drums"]) == 130
    stream.start.assert_called_once()


def test_status_shows_gliding_pitch_and_erases_old_error(cli_devices, capsys) -> None:
    sampler_cls, synth_cls = cli_devices
    sampler = sampler_cls.return_value
    sampler.usage = 100
    sampler.error = "powermetrics timed out."
    synth_cls.return_value.configure_mock(
        current_usage=100, current_hz=168, track_id="hum", drums_enabled=False
    )

    def recover_then_stop(_seconds):
        if sampler.error is None:
            raise KeyboardInterrupt
        sampler.error = None

    with patch("watt_a_beat.cli.time.sleep", side_effect=recover_then_stop):
        assert main(["--track", "hum", "--no-drums", "--smooth", "0"]) == 0
    assert synth_cls.call_args.kwargs["drums"] is False
    _, failed, recovered = capsys.readouterr().out.split("\r")
    recovered = recovered.split("\n")[0]
    assert failed.endswith("[powermetrics timed out.]")
    assert recovered.rstrip() == "[hum] GPU 100.0% → E3 ( 168.0 Hz)"
    assert len(recovered) == len(failed)
