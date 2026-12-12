"""Tests for the frameless tkinter Winamp-style floating widget."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from watt_a_beat.audio import DroneSynth, UsageMapper
from watt_a_beat.gui import (
    PeakHoldTracker,
    WinampWidget,
    bar_segment_color,
    format_marquee,
    format_shade_readout,
    run_gui,
    slider_ratio_from_x,
)


def test_peak_hold_tracker_smooths_decays_and_mutes() -> None:
    tracker = PeakHoldTracker(bands=4, smoothing=0.5, peak_decay=0.1)
    levels, peaks = tracker.update([1.0, 0.5, 0.0, 2.0])
    assert levels == pytest.approx([0.5, 0.25, 0.0, 0.5])
    assert peaks == pytest.approx([0.5, 0.25, 0.0, 0.5])

    levels, peaks = tracker.update([0.0, 0.0, 0.0, 0.0])
    assert levels[0] == pytest.approx(0.25)
    assert peaks[0] == pytest.approx(0.4)

    levels, peaks = tracker.update([1.0, 1.0, 1.0, 1.0], muted=True)
    assert levels[0] < 0.25
    assert peaks[0] == pytest.approx(0.3)


def test_bar_segment_color_ramp() -> None:
    assert bar_segment_color(0, 14) == "#2be34b"
    assert bar_segment_color(8, 14) == "#f5d128"
    assert bar_segment_color(13, 14) == "#ff3b30"


def test_slider_ratio_from_x() -> None:
    assert slider_ratio_from_x(0, 100, pad=5) == 0.0
    assert slider_ratio_from_x(50, 100, pad=5) == pytest.approx(0.5)
    assert slider_ratio_from_x(200, 100, pad=5) == 1.0


def test_formatters() -> None:
    assert format_marquee("warm", "macOS GPU via ioreg", 120.4, True, None) == (
        "* WARM · macOS GPU via ioreg · 120.4 BPM *"
    )
    assert "DRUMS OFF" in format_marquee("hum", "NVIDIA GPU", 90.0, False, None)
    assert format_marquee("hum", "NVIDIA GPU", 90.0, True, "driver lost") == "! driver lost"
    assert format_shade_readout(42.2, "G3", 104.6, True) == " 42% G3  105BPM"
    assert format_shade_readout(0.0, "A2", 72.0, False) == "  0% A2  DRONE"


def _make_fake_tk() -> SimpleNamespace:
    class FakeWidget:
        def __init__(self, *args, **kwargs) -> None:
            self.config: dict[str, object] = dict(kwargs)
            self.bindings: dict[str, object] = {}
            self.items: dict[int, dict[str, object]] = {}
            self._next_id = 1
            self.packed = False
            self.destroyed = False
            self.quit_called = False
            self.attrs: dict[str, object] = {}
            self.geometries: list[str] = []
            self.after_calls: list[tuple[int, object]] = []

        def title(self, _t: str) -> None:
            pass

        def configure(self, **kwargs) -> None:
            self.config.update(kwargs)

        def overrideredirect(self, _flag: bool) -> None:
            pass

        def attributes(self, name: str, value: object) -> None:
            self.attrs[name] = value

        def resizable(self, _w: bool, _h: bool) -> None:
            pass

        def geometry(self, spec: str) -> None:
            self.geometries.append(spec)

        def protocol(self, _name: str, _fn: object) -> None:
            pass

        def lift(self) -> None:
            pass

        def focus_force(self) -> None:
            pass

        def pack(self, **_kwargs) -> None:
            self.packed = True

        def pack_forget(self) -> None:
            self.packed = False

        def pack_propagate(self, _flag: bool) -> None:
            pass

        def bind(self, seq: str, fn: object) -> None:
            self.bindings[seq] = fn

        def winfo_x(self) -> int:
            return 100

        def winfo_y(self) -> int:
            return 80

        def winfo_width(self) -> int:
            return 40

        def winfo_height(self) -> int:
            return 20

        def create_oval(self, *coords, **kwargs) -> int:
            return self._new_item(coords, kwargs)

        def create_line(self, *coords, **kwargs) -> int:
            return self._new_item(coords, kwargs)

        def create_rectangle(self, *coords, **kwargs) -> int:
            return self._new_item(coords, kwargs)

        def _new_item(self, coords: tuple[object, ...], kwargs: dict[str, object]) -> int:
            iid = self._next_id
            self._next_id += 1
            self.items[iid] = {"coords": coords, **kwargs}
            return iid

        def itemconfigure(self, iid: int, **kwargs) -> None:
            self.items[iid].update(kwargs)

        def coords(self, iid: int, *coords) -> None:
            self.items[iid]["coords"] = coords

        def after(self, ms: int, fn: object) -> None:
            self.after_calls.append((ms, fn))

        def mainloop(self) -> None:
            pass

        def quit(self) -> None:
            self.quit_called = True

        def destroy(self) -> None:
            self.destroyed = True

    return SimpleNamespace(
        Tk=FakeWidget,
        Frame=FakeWidget,
        Label=FakeWidget,
        Canvas=FakeWidget,
    )


def test_winamp_widget_ticks_modes_controls_and_shade() -> None:
    mapper = UsageMapper()
    synth = DroneSynth(scale=mapper.freqs, track="warm", drums=True)
    synth.set_usage(55.0, mapper.target_hz(55.0))
    out = np.zeros((1024, 1), dtype=np.float32)
    synth._callback(out, 1024, None, None)

    sampler = MagicMock()
    sampler.backend_description = "macOS GPU via ioreg"
    sampler.error = None
    on_tick = MagicMock()

    with patch.dict(sys.modules, {"tkinter": _make_fake_tk()}):
        widget = WinampWidget(
            synth=synth, mapper=mapper, sampler=sampler, on_tick=on_tick
        )
        # Initial tick in BARS mode
        widget._tick()
        on_tick.assert_called_once()
        assert widget.root.after_calls

        # The note and frequency should agree even mid-glide.
        snap = synth.visual_snapshot()
        snap.update(usage=100, hz=168)
        with patch.object(synth, "visual_snapshot", return_value=snap):
            widget._tick()
        assert widget._note_lbl.config["text"] == "E3"
        assert widget._hz_lbl.config["text"] == "168Hz"

        # Switch to SCOPE mode and tick
        widget.cycle_mode()
        assert widget._mode == "scope"
        widget._tick()

        # Toggle WindowShade collapse and tick
        widget.toggle_shade()
        assert widget._shaded is True
        widget._tick()
        widget.toggle_shade()
        assert widget._shaded is False

        # Controls + dragging + pin + sliders
        widget.toggle_drums()
        assert synth.drums_enabled is False
        widget.toggle_mute()
        assert synth.muted is True
        widget.toggle_pin()
        assert widget.root.attrs["-topmost"] is False

        widget._start_drag(SimpleNamespace(x_root=120, y_root=100))
        widget._do_drag(SimpleNamespace(x_root=150, y_root=140))
        assert widget.root.geometries[-1] == "+130+120"

        widget._vol_slider._on_drag(SimpleNamespace(x=52))
        assert synth.current_volume == pytest.approx(0.5, abs=0.05)

        widget.close()
        assert widget.root.quit_called and widget.root.destroyed


def test_run_gui_wraps_display_errors() -> None:
    mapper = UsageMapper()
    synth = DroneSynth(scale=mapper.freqs)
    sampler = MagicMock()
    fake_tk = SimpleNamespace(Tk=MagicMock(side_effect=RuntimeError("no $DISPLAY")))
    with (
        patch.dict(sys.modules, {"tkinter": fake_tk}),
        pytest.raises(RuntimeError, match="Could not open desktop GUI window"),
    ):
        run_gui(synth=synth, mapper=mapper, sampler=sampler)
