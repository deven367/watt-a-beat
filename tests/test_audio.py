"""Tests for note mapping and timbre renderers."""

from __future__ import annotations

from tempfile import TemporaryFile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from watt_a_beat.audio import (
    DroneSynth,
    UsageMapper,
    _render_additive,
    build_scale_freqs,
    midi_to_hz,
    midi_to_name,
    parse_note,
)


def test_parse_note_a2() -> None:
    assert parse_note("A2") == 45
    assert parse_note("a2") == 45


def test_parse_note_sharp() -> None:
    assert parse_note("C#3") == 49  # C3=48, C#3=49 (middle C = C4 = 60)


def test_parse_note_invalid() -> None:
    with pytest.raises(ValueError):
        parse_note("H2")
    with pytest.raises(ValueError):
        parse_note("A")


def test_midi_roundtrip_name() -> None:
    assert midi_to_name(45) == "A2"
    assert midi_to_hz(69) == pytest.approx(440.0)


def test_scale_freqs_ascending() -> None:
    freqs = build_scale_freqs(root_midi=45, octaves=2.0)
    assert len(freqs) >= 2
    assert freqs == sorted(freqs)
    assert freqs[0] == pytest.approx(midi_to_hz(45))


def test_usage_mapper_endpoints() -> None:
    mapper = UsageMapper(root_midi=45, octaves=2.0)
    _, note_lo, hz_lo = mapper.describe(0)
    _, note_hi, hz_hi = mapper.describe(100)
    assert hz_lo < hz_hi
    assert note_lo == "A2"
    assert note_hi == "A4"


def test_usage_mapper_clamps() -> None:
    mapper = UsageMapper(root_midi=45, octaves=2.0)
    assert mapper.target_hz(-10) == mapper.target_hz(0)
    assert mapper.target_hz(200) == mapper.target_hz(100)


def test_scale_reserves_room_for_warm_detune() -> None:
    # A4 is below 441 Hz, but its detuned partner is above it.
    with pytest.raises(ValueError, match="frequency range"):
        build_scale_freqs(sample_rate=882)
    assert build_scale_freqs(sample_rate=884)[-1] == 440


@pytest.mark.parametrize("track_id", ["hum", "warm", "buzz", "pulse", "glass"])
def test_renderers_finite(track_id: str) -> None:
    synth = DroneSynth(track=track_id, drums=False)
    out = np.empty((256, 1), dtype=np.float32)
    synth._callback(out, len(out), None, None)
    assert np.isfinite(out).all()
    assert out.any()


@pytest.mark.parametrize(("track", "gains"), [
    ("buzz", np.array([1, 1 / 2, 1 / 3]) * 2 / np.pi),
    ("pulse", np.array([1, 0, 1 / 3]) * 4 * 0.55 / np.pi),
    ("glass", [0.7, 0, 0.22]),
])
def test_additive_partials_cut_off_during_glide(track, gains) -> None:
    hz = np.array([6000, 7350, 12000])
    phases = np.array([0.3, 0.5, 0.7])
    # Three, two, then one harmonic below Nyquist. Equality is excluded.
    expected = [
        sum(gains[n - 1] * np.sin(n * phase) for n in range(1, count + 1))
        for phase, count in zip(phases, [3, 2, 1])
    ]
    np.testing.assert_allclose(_render_additive(track, phases, hz, 22050), expected)


def test_drone_synth_track_and_drums_flags() -> None:
    synth = DroneSynth(track="glass", drums=True)
    assert synth.track_id == "glass"
    assert synth.drums_enabled is True
    synth.set_track("buzz")
    synth.set_drums(False)
    assert synth.track_id == "buzz"
    assert synth.drums_enabled is False


def test_drone_synth_rejects_unknown_track() -> None:
    with pytest.raises(ValueError, match="Unknown track"):
        DroneSynth(track="nope")


def _run_buffers(synth: DroneSynth, count: int = 1) -> None:
    out = np.zeros((1024, 1), dtype=np.float32)
    for _ in range(count):
        synth._callback(out, 1024, None, None)


@pytest.mark.parametrize("usage", [0, 80])
def test_first_buffer_starts_at_scale_pitch(usage: int) -> None:
    mapper = UsageMapper(root_midi=parse_note("C4"))
    synth = DroneSynth(scale=mapper.freqs, drums=False)
    synth.set_usage(usage, 110)  # With a scale, the fallback pitch is ignored.
    hz = mapper.target_hz(usage)
    out = np.empty((32, 1), dtype=np.float32)
    synth._callback(out, len(out), None, None)
    assert synth.current_usage == usage
    assert synth.current_hz == hz
    phase = 2 * np.pi * hz * np.arange(1, len(out) + 1) / synth.sample_rate
    amp = synth.volume * (synth.volume_floor + (1 - synth.volume_floor) * usage / 100)
    np.testing.assert_allclose(out[:, 0], np.tanh(np.tanh(np.sin(phase) * 1.2) * amp), atol=1e-7)


def test_smoothed_usage_ramps_gradually_up() -> None:
    mapper = UsageMapper(root_midi=45, octaves=2.0)
    synth = DroneSynth(
        sample_rate=44100, smooth_ms=500.0, scale=mapper.freqs, drums=False
    )
    synth.set_usage(5.0, mapper.target_hz(5.0))  # first sample primes the smoother
    _run_buffers(synth)
    synth.set_usage(95.0, mapper.target_hz(95.0))
    prev = synth.current_usage
    for _ in range(20):
        _run_buffers(synth)
        assert synth.current_usage > prev
        prev = synth.current_usage
    assert synth.current_usage < 95.0  # still ramping
    _run_buffers(synth, 80)
    assert synth.current_usage == pytest.approx(95.0, abs=1.5)


def test_smoothed_usage_ramps_gradually_down() -> None:
    mapper = UsageMapper(root_midi=45, octaves=2.0)
    synth = DroneSynth(
        sample_rate=44100, smooth_ms=500.0, scale=mapper.freqs, drums=False
    )
    synth.set_usage(95.0, mapper.target_hz(95.0))
    _run_buffers(synth)
    synth.set_usage(4.0, mapper.target_hz(4.0))
    _run_buffers(synth, 20)
    assert 4.0 < synth.current_usage < 90.0  # descending, not stepped
    _run_buffers(synth, 120)
    assert synth.current_usage == pytest.approx(4.0, abs=1.5)


@pytest.mark.parametrize("ms", [0.0, 0.2, 5e-324])
def test_first_sample_respects_short_glide_and_smoothing(ms: float) -> None:
    synth = DroneSynth(glide_ms=ms, smooth_ms=ms, drums=False)
    synth.set_usage(0, 110)
    synth.set_usage(100, 440)
    synth._callback(np.empty((1, 1), dtype=np.float32), 1, None, None)
    decay = np.exp(-1 / (synth.sample_rate * 0.0002)) if ms == 0.2 else 0
    assert synth.current_hz == pytest.approx(440 - 330 * decay)
    assert synth.current_usage == pytest.approx(100 * (1 - decay))


def test_zero_glide_jumps_on_first_sample_and_stays_on_pitch() -> None:
    synth = DroneSynth(glide_ms=0, drums=False, volume=1)
    synth.set_usage(100, 110)
    synth.set_usage(100, 440)
    out = np.empty((64, 1), dtype=np.float32)
    for block in np.split(out, 2):
        synth._callback(block, len(block), None, None)
    phases = 2 * np.pi * 440 * np.arange(1, len(out) + 1) / synth.sample_rate
    np.testing.assert_allclose(out[:, 0], np.tanh(np.tanh(np.sin(phases) * 1.2)), atol=1e-7)


def test_zero_smoothing_is_passthrough() -> None:
    mapper = UsageMapper(root_midi=45, octaves=2.0)
    synth = DroneSynth(
        sample_rate=44100, smooth_ms=0.0, scale=mapper.freqs, drums=False
    )
    synth.set_usage(5.0, mapper.target_hz(5.0))
    synth.set_usage(95.0, mapper.target_hz(95.0))
    _run_buffers(synth)
    assert synth.current_usage == pytest.approx(95.0)


def test_scale_pitch_follows_smoothed_usage() -> None:
    mapper = UsageMapper(root_midi=45, octaves=2.0)
    freqs = mapper.freqs
    synth = DroneSynth(
        sample_rate=44100, smooth_ms=500.0, scale=freqs, drums=False
    )
    synth.set_usage(2.0, mapper.target_hz(2.0))
    _run_buffers(synth)
    synth.set_usage(98.0, mapper.target_hz(98.0))
    _run_buffers(synth, 3)
    assert synth.current_hz < (freqs[0] + freqs[-1]) / 2.0
    _run_buffers(synth, 200)
    assert synth.current_hz == pytest.approx(freqs[-1], rel=0.02)


def test_warm_oscillators_remain_continuous_across_buffers() -> None:
    synth = DroneSynth(track="warm", drums=False, smooth_ms=0, volume=1)
    synth.set_usage(100, 110)
    chunks = []
    for _ in range(64):
        out = np.zeros((1024, 1), dtype=np.float32)
        synth._callback(out, 1024, None, None)
        chunks.append(out[:, 0].copy())
    actual = np.concatenate(chunks)
    phases = 2 * np.pi * 110 * np.arange(1, actual.size + 1) / synth.sample_rate
    wave = 0.55 * np.sin(phases) + 0.45 * np.sin(phases * 1.004)
    expected = np.tanh(np.tanh(wave * 1.2))
    np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_warm_pitch_changes_do_not_depend_on_buffer_partition() -> None:
    whole = DroneSynth(track="warm", drums=False, smooth_ms=0)
    split = DroneSynth(track="warm", drums=False, smooth_ms=0)
    for hz in (110, 330):
        whole.set_usage(100, hz)
        split.set_usage(100, hz)
        expected = np.zeros((16384, 1), dtype=np.float32)
        whole._callback(expected, 16384, None, None)
        chunks = []
        for _ in range(16):
            out = np.zeros((1024, 1), dtype=np.float32)
            split._callback(out, 1024, None, None)
            chunks.append(out.copy())
        np.testing.assert_allclose(np.concatenate(chunks), expected, atol=1e-7)


@pytest.mark.parametrize("failure", [RuntimeError("start failed"), KeyboardInterrupt()])
def test_start_failure_closes_stream_and_can_restart(failure: BaseException) -> None:
    synth = DroneSynth(drums=False)
    with TemporaryFile() as failed_resource, TemporaryFile() as resource:
        failed = MagicMock()
        failed.start.side_effect = failure
        failed.close.side_effect = failed_resource.close
        stream = MagicMock()
        stream.close.side_effect = resource.close
        with patch("watt_a_beat.audio.sd.OutputStream", side_effect=[failed, stream]):
            with pytest.raises(type(failure)):
                synth.start()
            assert failed_resource.closed
            synth.start()
            synth.stop()
            assert resource.closed


def test_stop_failure_still_closes_stream() -> None:
    synth = DroneSynth(drums=False)
    with TemporaryFile() as resource:
        stream = MagicMock()
        stream.stop.side_effect = RuntimeError("stop failed")
        stream.close.side_effect = resource.close
        with patch("watt_a_beat.audio.sd.OutputStream", return_value=stream):
            synth.start()
            with pytest.raises(RuntimeError):
                synth.stop()
        assert resource.closed


def test_synth_live_controls_mute_and_visual_snapshot() -> None:
    synth = DroneSynth(track="hum", drums=True, smooth_ms=0)
    synth.set_usage(60.0, 220.0)
    synth.set_volume(0.5)
    synth.set_drum_level(0.4)
    assert synth.current_volume == pytest.approx(0.5)
    assert synth.current_drum_level == pytest.approx(0.4)

    out = np.zeros((1024, 1), dtype=np.float32)
    synth._callback(out, 1024, None, None)
    snap = synth.visual_snapshot()
    assert snap["rms"] > 0.0
    assert len(snap["bands"]) == 20
    assert len(snap["scope"]) == 128
    assert max(snap["bands"]) > 0.0

    synth.set_muted(True)
    assert synth.muted is True
    synth._callback(out, 1024, None, None)
    assert np.all(out == 0.0)
    muted_snap = synth.visual_snapshot()
    assert muted_snap["muted"] is True
    assert muted_snap["rms"] == 0.0

    with pytest.raises(ValueError, match="volume"):
        synth.set_volume(0.0)
    with pytest.raises(ValueError, match="drum_level"):
        synth.set_drum_level(1.5)
