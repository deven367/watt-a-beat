"""Tests for CLI argument handling."""

from __future__ import annotations

import subprocess
from tempfile import TemporaryFile
from unittest.mock import MagicMock, patch

import pytest

from watt_a_beat.audio import DroneSynth
from watt_a_beat.cli import build_parser, choose_drums, choose_track, main
from watt_a_beat.gpu import GPUSampleError, GPUSampler


def test_parser_track_and_drums_flags() -> None:
    args = build_parser().parse_args(["--track", "warm", "--drums", "--drum-level", "0.4"])
    assert args.track == "warm"
    assert args.drums is True
    assert args.drum_level == pytest.approx(0.4)


def test_parser_no_drums() -> None:
    args = build_parser().parse_args(["--no-drums"])
    assert args.drums is False


def test_parser_backend_and_gpu_flags() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.backend == "auto"
    assert defaults.gpu is None

    args = parser.parse_args(["--backend", "nvidia", "--gpu", "GPU-example"])
    assert args.backend == "nvidia"
    assert args.gpu == "GPU-example"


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


def test_choose_track_explicit() -> None:
    assert choose_track("pulse") == "pulse"


def test_choose_track_invalid() -> None:
    with pytest.raises(ValueError, match="Unknown track"):
        choose_track("nope")


def test_choose_drums_explicit() -> None:
    assert choose_drums(True) is True
    assert choose_drums(False) is False


def test_main_rejects_bad_volume() -> None:
    assert main(["--volume", "0", "--track", "hum", "--no-drums"]) == 2


def test_main_rejects_bad_drum_level() -> None:
    assert main(["--drum-level", "2", "--track", "hum", "--no-drums"]) == 2


def test_parser_smooth_flag() -> None:
    args = build_parser().parse_args(["--smooth", "0"])
    assert args.smooth == 0.0


def test_main_rejects_negative_smooth() -> None:
    assert main(["--smooth", "-1", "--track", "hum", "--no-drums"]) == 2


def test_main_runs_until_interrupt(capsys: pytest.CaptureFixture[str]) -> None:
    fake_sampler = MagicMock()
    fake_sampler.usage = 12.5
    fake_sampler.error = None
    fake_sampler.backend_description = "NVIDIA GPU via nvidia-smi"
    fake_synth = MagicMock()
    fake_synth.drum_bpm = 96.0
    fake_synth.current_hz = 168.0
    fake_synth.current_usage = 12.5
    fake_synth.track_id = "warm"
    fake_synth.drums_enabled = True

    with (
        patch("watt_a_beat.cli.GPUSampler", return_value=fake_sampler) as sampler,
        patch("watt_a_beat.cli.DroneSynth", return_value=fake_synth),
        patch("watt_a_beat.cli.time.sleep", side_effect=KeyboardInterrupt),
    ):
        code = main(
            [
                "--track", "warm", "--drums", "--glide", "0", "--smooth", "0",
                "--backend", "nvidia", "--gpu", " GPU-example ", "--interval", "250",
            ]
        )

    assert code == 0
    sampler.assert_called_once_with(interval_ms=250, backend="nvidia", gpu="GPU-example")
    assert "sampling NVIDIA GPU via nvidia-smi" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("option", "value"),
    [
        (option, value)
        for option in ("octaves", "glide", "smooth", "volume", "drum-level")
        for value in ("nan", "inf", "-inf")
    ]
    + [("glide", "-1"), ("root", "G9")]
    + [("octaves", span) for span in ("1e308", "1020", "8")],
)
def test_main_rejects_invalid_numeric_values(option: str, value: str) -> None:
    with patch("watt_a_beat.cli.GPUSampler", side_effect=AssertionError("runtime started")):
        assert main([f"--{option}={value}", "--track", "hum", "--no-drums"]) == 2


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
    stage: str, failure: BaseException, code: int
) -> None:
    sampler = GPUSampler(backend="apple")
    synth = DroneSynth(drums=False)
    with TemporaryFile() as resource:
        stream = MagicMock()
        stream.close.side_effect = resource.close
        with (
            patch("watt_a_beat.gpu.sample_ioreg", return_value=12.5) as sample,
            patch("watt_a_beat.audio.sd.OutputStream", return_value=stream),
            patch("watt_a_beat.cli.GPUSampler", return_value=sampler),
            patch("watt_a_beat.cli.DroneSynth", return_value=synth),
        ):
            if stage == "sampler":
                sample.side_effect = failure
            else:
                stream.start.side_effect = failure
            try:
                assert main(["--track", "hum", "--no-drums"]) == code
                assert sampler._thread is None
                if stage == "audio":
                    assert resource.closed
            finally:
                sampler.stop()


def test_audio_stop_failure_still_stops_sampler() -> None:
    sampler = GPUSampler(backend="apple")
    synth = DroneSynth(drums=False)
    with TemporaryFile() as resource:
        stream = MagicMock()
        stream.stop.side_effect = RuntimeError("stop failed")
        stream.close.side_effect = resource.close
        with (
            patch("watt_a_beat.gpu.sample_ioreg", return_value=12.5),
            patch("watt_a_beat.audio.sd.OutputStream", return_value=stream),
            patch("watt_a_beat.cli.GPUSampler", return_value=sampler),
            patch("watt_a_beat.cli.DroneSynth", return_value=synth),
            patch("watt_a_beat.cli.time.sleep", side_effect=KeyboardInterrupt),
        ):
            try:
                with pytest.raises(RuntimeError):
                    main(["--track", "hum", "--no-drums"])
                assert resource.closed
                assert sampler._thread is None
            finally:
                sampler.stop()


def test_main_gui_runs_widget_and_cleans_up(capsys: pytest.CaptureFixture[str]) -> None:
    fake_sampler = MagicMock()
    fake_sampler.usage = 25.0
    fake_sampler.error = None
    fake_sampler.backend_description = "macOS GPU via ioreg"
    fake_synth = MagicMock()
    fake_synth.drum_bpm = 91.0
    fake_synth.current_hz = 168.0
    fake_synth.current_usage = 25.0
    fake_synth.track_id = "hum"
    fake_synth.drums_enabled = True

    def fake_run_gui(*, synth, mapper, sampler, on_tick) -> None:
        assert synth is fake_synth
        assert sampler is fake_sampler
        on_tick()

    with (
        patch("watt_a_beat.cli.GPUSampler", return_value=fake_sampler),
        patch("watt_a_beat.cli.DroneSynth", return_value=fake_synth),
        patch("watt_a_beat.cli.run_gui", side_effect=fake_run_gui) as launcher,
    ):
        code = main(["--track", "hum", "--drums", "--gui"])

    assert code == 0
    launcher.assert_called_once()
    assert fake_synth.set_usage.call_count == 2  # priming and the first GUI tick
    fake_synth.stop.assert_called_once_with()
    fake_sampler.stop.assert_called_once_with()
    assert "close the widget" in capsys.readouterr().out


def test_main_gui_startup_error_cleans_up(capsys: pytest.CaptureFixture[str]) -> None:
    fake_sampler = MagicMock()
    fake_sampler.usage = 25.0
    fake_sampler.backend_description = "macOS GPU via ioreg"
    fake_synth = MagicMock()

    with (
        patch("watt_a_beat.cli.GPUSampler", return_value=fake_sampler),
        patch("watt_a_beat.cli.DroneSynth", return_value=fake_synth),
        patch("watt_a_beat.cli.run_gui", side_effect=RuntimeError("no display")),
    ):
        code = main(["--track", "hum", "--no-drums", "--gui"])

    assert code == 1
    fake_synth.stop.assert_called_once_with()
    fake_sampler.stop.assert_called_once_with()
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


def test_status_shows_gliding_pitch_and_erases_old_error(capsys) -> None:
    sampler = MagicMock(usage=100, error="powermetrics timed out.")
    synth = MagicMock(current_usage=100, current_hz=168, track_id="hum", drums_enabled=False)

    def recover_then_stop(_seconds):
        if sampler.error is None:
            raise KeyboardInterrupt
        sampler.error = None

    with (
        patch("watt_a_beat.cli.GPUSampler", return_value=sampler),
        patch("watt_a_beat.cli.DroneSynth", return_value=synth),
        patch("watt_a_beat.cli.time.sleep", side_effect=recover_then_stop),
    ):
        assert main(["--track", "hum", "--no-drums", "--smooth", "0"]) == 0
    _, failed, recovered = capsys.readouterr().out.split("\r")
    recovered = recovered.split("\n")[0]
    assert failed.endswith("[powermetrics timed out.]")
    assert recovered.rstrip() == "[hum] GPU 100.0% → E3 ( 168.0 Hz)"
    assert len(recovered) == len(failed)
