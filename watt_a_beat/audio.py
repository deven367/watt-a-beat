"""Musical scale mapping and continuous drone synthesis."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np
import sounddevice as sd

from watt_a_beat.drums import DrumMachine
from watt_a_beat.spec import SPEC
from watt_a_beat.tracks import DEFAULT_TRACK, resolve_track

_SAMPLE_RATE = 44100
_SCALE = SPEC["scale"]
_SYNTH = SPEC["synth"]
_DETUNE_RATIO = _SYNTH["detune_ratio"]
_SHIMMER_HZ = _SYNTH["shimmer_hz"]

# A minor pentatonic MIDI degrees relative to root: 1, b3, 4, 5, b7
_PENTATONIC_INTERVALS = tuple(_SCALE["pentatonic_intervals"])

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_name(midi: int) -> str:
    name = NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{name}{octave}"


def parse_note(note: str) -> int:
    """Parse a note name like 'A2' or 'C#3' into a MIDI number."""
    text = note.strip().upper().replace("♯", "#")
    if len(text) < 2:
        raise ValueError(f"Invalid note: {note!r}")

    if text[1] == "#":
        letter, rest = text[:2], text[2:]
    else:
        letter, rest = text[0], text[1:]

    if letter not in NOTE_NAMES or not rest or not rest.lstrip("-").isdigit():
        raise ValueError(f"Invalid note: {note!r}")

    octave = int(rest)
    midi = NOTE_NAMES.index(letter) + (octave + 1) * 12
    if not 0 <= midi <= 127:
        raise ValueError(f"Note out of MIDI range: {note!r}")
    return midi


def build_scale_freqs(
    root_midi: int = _SCALE["root_midi"],
    octaves: float = _SCALE["octaves"],
    sample_rate: int = _SAMPLE_RATE,
) -> list[float]:
    """Build ascending minor-pentatonic frequencies from root across octaves."""
    max_midi = root_midi + int(12 * octaves)
    freqs: list[float] = []
    degree = 0
    while True:
        octave_offset = (degree // len(_PENTATONIC_INTERVALS)) * 12
        interval = _PENTATONIC_INTERVALS[degree % len(_PENTATONIC_INTERVALS)]
        midi = root_midi + octave_offset + interval
        if midi > max_midi:
            break
        hz = midi_to_hz(midi)
        # The widget can switch to warm at any time.
        if not 0 < hz * _DETUNE_RATIO < sample_rate / 2:
            raise ValueError("--root and --octaves exceed the supported frequency range")
        freqs.append(hz)
        degree += 1
    if not freqs:
        freqs.append(midi_to_hz(root_midi))
    return freqs


@dataclass
class UsageMapper:
    """Map GPU usage percent to a target frequency on a musical scale."""

    root_midi: int = _SCALE["root_midi"]
    octaves: float = _SCALE["octaves"]
    freqs: list[float] = field(init=False)

    def __post_init__(self) -> None:
        self.freqs = build_scale_freqs(self.root_midi, self.octaves)

    def target_hz(self, usage_pct: float) -> float:
        usage = max(0.0, min(100.0, usage_pct))
        if len(self.freqs) == 1:
            return self.freqs[0]
        index = int(round((usage / 100.0) * (len(self.freqs) - 1)))
        return self.freqs[index]

    def describe(
        self, usage_pct: float, *, hz: float | None = None
    ) -> tuple[float, str, float]:
        """Name the heard pitch during a glide, or the scale target by default."""
        if hz is None:
            hz = self.target_hz(usage_pct)
        midi = int(round(hz_to_midi(hz)))
        return usage_pct, midi_to_name(midi), hz


_PARTIALS = {
    "buzz": tuple((n, 2 / (math.pi * n)) for n in range(1, 9)),
    "pulse": tuple((n, 0.55 * 4 / (math.pi * n)) for n in range(1, 8, 2)),
    "glass": ((1, 0.7), (3, 0.22), (5, 0.08)),
}


def _render_additive(
    track: str, phases: np.ndarray, hz: np.ndarray, nyquist: float
) -> np.ndarray:
    wave = np.zeros_like(phases)
    for n, gain in _PARTIALS[track]:
        # A glide can cross a partial's cutoff within a single buffer.
        wave += np.where(n * hz < nyquist, gain * np.sin(n * phases), 0.0)
    return wave


_ROOT_HZ = midi_to_hz(_SCALE["root_midi"])


@dataclass
class DroneSynth:
    """Streaming drone with portamento, usage smoothing, and track timbres."""

    sample_rate: int = _SAMPLE_RATE
    volume: float = _SYNTH["volume"]
    volume_floor: float = _SYNTH["volume_floor"]  # fraction of volume at 0% usage
    glide_ms: float = _SYNTH["glide_ms"]
    blocksize: int = 1024
    track: str = DEFAULT_TRACK
    drums: bool = True
    drum_level: float = SPEC["drums"]["level"]
    smooth_ms: float = _SYNTH["smooth_ms"]
    scale: list[float] | None = None

    _lifecycle: threading.Lock = field(default_factory=threading.Lock, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _target_hz: float = field(default=_ROOT_HZ, init=False)
    _current_hz: float = field(default=_ROOT_HZ, init=False)
    _usage: float = field(default=0.0, init=False)
    _target_usage: float = field(default=0.0, init=False)
    _phase: float = field(default=0.0, init=False)
    _warm_phase: float = field(default=0.0, init=False)
    _sample_index: int = field(default=0, init=False)
    _scale: np.ndarray | None = field(default=None, init=False)
    _primed: bool = field(default=False, init=False)
    _track_id: str = field(init=False)
    _drums: DrumMachine = field(init=False)
    _muted: bool = field(default=False, init=False)
    _last_block: np.ndarray = field(
        default_factory=lambda: np.zeros(1024, dtype=np.float32), init=False, repr=False
    )
    _stream: sd.OutputStream | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._track_id = resolve_track(self.track).id
        self._drums = DrumMachine(
            sample_rate=self.sample_rate,
            enabled=self.drums,
            level=self.drum_level,
        )
        self._scale = (
            np.asarray(self.scale, dtype=np.float64) if self.scale else None
        )

    def set_track(self, track_id: str) -> None:
        resolved = resolve_track(track_id)
        with self._lock:
            self._track_id = resolved.id

    def set_drums(self, enabled: bool) -> None:
        with self._lock:
            self._drums.enabled = bool(enabled)

    def set_volume(self, volume: float) -> None:
        if not math.isfinite(volume) or not 0.0 < volume <= 1.0:
            raise ValueError("volume must be finite and in (0, 1]")
        with self._lock:
            self.volume = float(volume)

    def set_drum_level(self, level: float) -> None:
        if not math.isfinite(level) or not 0.0 <= level <= 1.0:
            raise ValueError("drum_level must be finite and in [0, 1]")
        with self._lock:
            self.drum_level = float(level)
            self._drums.level = float(level)

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    @property
    def track_id(self) -> str:
        with self._lock:
            return self._track_id

    @property
    def drums_enabled(self) -> bool:
        with self._lock:
            return self._drums.enabled

    @property
    def drum_bpm(self) -> float:
        with self._lock:
            return self._drums.bpm

    @property
    def current_volume(self) -> float:
        with self._lock:
            return self.volume

    @property
    def current_drum_level(self) -> float:
        with self._lock:
            return self._drums.level

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def visual_snapshot(
        self, bands: int = 20, scope_points: int = 128
    ) -> dict[str, object]:
        """Return a thread-safe audio + synth snapshot for visualizers."""
        with self._lock:
            block = self._last_block
            usage = self._usage
            hz = self._current_hz
            track_id = self._track_id
            drums_on = self._drums.enabled
            bpm = self._drums.bpm
            volume = self.volume
            drum_level = self._drums.level
            muted = self._muted

        n = block.size
        if n == 0:
            scope = [0.0] * scope_points
            spectrum = [0.0] * bands
            rms = 0.0
        else:
            idx = np.linspace(0, n - 1, scope_points, dtype=np.intp)
            scope = [round(float(v), 4) for v in block[idx]]
            rms = float(min(1.0, math.sqrt(float(np.mean(block * block))) * 2.2))

            window = np.hanning(n)
            mag = np.abs(np.fft.rfft(block * window)) * (2.0 / max(1, n))
            freqs = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)
            edges = np.geomspace(50.0, min(10000.0, self.sample_rate / 2.0), bands + 1)
            spectrum = []
            for i in range(bands):
                lo, hi = edges[i], edges[i + 1]
                mask = (freqs >= lo) & (freqs < hi)
                if np.any(mask):
                    val = float(np.max(mag[mask]))
                else:
                    nearest = int(np.argmin(np.abs(freqs - 0.5 * (lo + hi))))
                    val = float(mag[nearest])
                # Log-compress so both fundamental drone and harmonics read clearly.
                level = min(1.0, math.log1p(val * 18.0) / math.log1p(9.0))
                spectrum.append(round(level, 3))

        return {
            "usage": round(usage, 2),
            "hz": round(hz, 2),
            "track": track_id,
            "drums": drums_on,
            "bpm": round(bpm, 2),
            "volume": round(volume, 3),
            "drum_level": round(drum_level, 3),
            "muted": muted,
            "rms": round(rms, 3),
            "bands": spectrum,
            "scope": scope,
        }

    def _pitch_for_usage(self, usage: float, fallback: float) -> float:
        if self._scale is None:
            return fallback
        index = round(usage / 100.0 * (len(self._scale) - 1))
        return float(self._scale[index])

    def set_usage(self, usage_pct: float, target_hz: float) -> None:
        with self._lock:
            usage = max(0.0, min(100.0, usage_pct))
            self._target_usage = usage
            self._target_hz = max(20.0, target_hz)
            if not self._primed:
                # Adopt the first real sample without an artificial ramp.
                self._usage = usage
                self._current_hz = self._pitch_for_usage(usage, self._target_hz)
                self._primed = True

    @property
    def current_hz(self) -> float:
        with self._lock:
            return self._current_hz

    @property
    def current_usage(self) -> float:
        with self._lock:
            return self._usage

    def start(self) -> None:
        with self._lifecycle:
            if self._stream is not None:
                return
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.blocksize,
                callback=self._callback,
            )
            try:
                self._stream.start()
            except BaseException:
                stream, self._stream = self._stream, None
                stream.close()
                raise

    def stop(self) -> None:
        with self._lifecycle:
            if self._stream is not None:
                stream, self._stream = self._stream, None
                try:
                    stream.stop()
                finally:
                    stream.close()

    def _callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time,
        _status: sd.CallbackFlags,
    ) -> None:
        with self._lock:
            target_hz = self._target_hz
            target_usage = self._target_usage
            current_hz = self._current_hz
            usage = self._usage
            phase = self._phase
            warm_phase = self._warm_phase
            sample_index = self._sample_index
            track_id = self._track_id
            drums = self._drums
            volume = self.volume
            muted = self._muted

        # Ease the usage signal toward the latest sample so pitch, volume,
        # and drums all ramp up *and* down instead of stepping.
        # Keep time in milliseconds so tiny positive settings don't round to zero.
        step_ms = 1000.0 / self.sample_rate
        if self.smooth_ms > 0.0:
            alpha_usage = -math.expm1(-frames * step_ms / self.smooth_ms)
            usage += (target_usage - usage) * alpha_usage
        else:
            usage = target_usage

        # With a scale, the pitch target follows the *smoothed* usage so
        # big jumps walk the scale gradually.
        target_hz = self._pitch_for_usage(usage, target_hz)

        if self.glide_ms > 0.0:
            decay = math.exp(-step_ms / self.glide_ms)
            steps = np.arange(1, frames + 1, dtype=np.float64)
            hz = target_hz + (current_hz - target_hz) * (decay**steps)
        else:
            hz = np.full(frames, target_hz, dtype=np.float64)

        amp = volume * (
            self.volume_floor + (1.0 - self.volume_floor) * (usage / 100.0)
        )

        phase_inc = 2.0 * math.pi * hz / self.sample_rate
        phase_steps = np.cumsum(phase_inc)
        phases = phase + phase_steps

        if track_id == "hum":
            wave = np.sin(phases)
        elif track_id == "warm":
            detuned = warm_phase + phase_steps * _DETUNE_RATIO
            wave = 0.55 * np.sin(phases) + 0.45 * np.sin(detuned)
        else:
            wave = _render_additive(track_id, phases, hz, self.sample_rate / 2)
            if track_id == "glass":
                t = (sample_index + np.arange(frames)) / self.sample_rate
                wave *= 1.0 + 0.08 * np.sin(2.0 * math.pi * _SHIMMER_HZ * t)
        # Gentle soft-clip so additive tracks stay tame.
        drone = np.tanh(wave * 1.2) * amp
        drum = drums.render(frames, usage)
        mixed = np.tanh(drone + drum).astype(np.float32)
        if muted:
            outdata[:, 0] = 0.0
            last_block = np.zeros_like(mixed)
        else:
            outdata[:, 0] = mixed
            last_block = mixed

        with self._lock:
            self._usage = usage
            self._current_hz = float(hz[-1])
            self._phase = float(phases[-1] % (2.0 * math.pi))
            self._warm_phase = float(
                (warm_phase + phase_steps[-1] * _DETUNE_RATIO) % (2.0 * math.pi)
            )
            self._sample_index = sample_index + frames
            self._last_block = last_block
