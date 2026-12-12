"""Zero-dependency frameless Winamp-style floating desktop widget (tkinter)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from watt_a_beat.audio import DroneSynth, UsageMapper
from watt_a_beat.gpu import GPUSampler
from watt_a_beat.tracks import TRACKS

_BANDS = 20
_SEGS = 14
_SCOPE_POINTS = 96
_TICK_MS = 33
_SHADE_BARS = 8

_MONO = "Menlo" if sys.platform == "darwin" else "Courier"

# Classic Winamp dark metallic + phosphor green palette
_BG_OUTER = "#525b70"
_BG_CHASSIS = "#232732"
_BG_INSET = "#14171f"
_BG_CRT = "#050809"
_BG_LCD = "#060a07"
_BG_TITLE = "#1e3d6b"
_BG_BTN = "#353c4c"
_BG_BTN_DOWN = "#242934"
_FG_TEXT = "#cfd7e6"
_FG_DIM = "#6a7589"
_FG_GREEN = "#39ff5a"
_FG_GREEN_SOFT = "#26b843"
_FG_GREEN_DIM = "#1b6e2c"
_FG_AMBER = "#ffb224"
_FG_RED = "#ff3b30"
_FG_YELLOW = "#f5d128"
_FG_PEAK = "#e8fff0"


class PeakHoldTracker:
    """Smooth FFT band levels and track gravity-falling peak-hold caps."""

    def __init__(
        self,
        bands: int = _BANDS,
        smoothing: float = 0.52,
        peak_decay: float = 0.016,
    ) -> None:
        self.levels = [0.0] * bands
        self.peaks = [0.0] * bands
        self._smoothing = smoothing
        self._peak_decay = peak_decay

    def update(self, raw_bands: list[float], muted: bool = False) -> tuple[list[float], list[float]]:
        n = len(self.levels)
        for i in range(n):
            target = 0.0 if muted else (float(raw_bands[i]) if i < len(raw_bands) else 0.0)
            target = max(0.0, min(1.0, target))
            lvl = self.levels[i] * self._smoothing + target * (1.0 - self._smoothing)
            self.levels[i] = lvl
            if lvl >= self.peaks[i]:
                self.peaks[i] = lvl
            else:
                self.peaks[i] = max(0.0, self.peaks[i] - self._peak_decay)
        return self.levels, self.peaks


def bar_segment_color(seg_index: int, total_segs: int = _SEGS) -> str:
    """Return Winamp LED segment color (green -> yellow -> red)."""
    ratio = seg_index / max(1, total_segs - 1)
    if ratio > 0.78:
        return _FG_RED
    if ratio > 0.5:
        return _FG_YELLOW
    return "#2be34b"


def slider_ratio_from_x(x: float, width: float, pad: float = 5.0) -> float:
    """Map a horizontal click coordinate on a slider canvas to [0.0, 1.0]."""
    span = max(1.0, width - 2.0 * pad)
    return max(0.0, min(1.0, (x - pad) / span))


def format_marquee(
    track: str, backend: str, bpm: float, drums: bool, error: str | None
) -> str:
    if error:
        return f"! {error}"
    tempo = f"{bpm:.1f} BPM" if drums else "DRUMS OFF"
    return f"* {track.upper()} · {backend} · {tempo} *"


def format_shade_readout(usage: float, note: str, bpm: float, drums: bool) -> str:
    tempo = f"{round(bpm):>3d}BPM" if drums else "DRONE"
    return f"{round(usage):>3d}% {note:<3s} {tempo}"


class _WinampButton:
    """Flat beveled Label-based button that keeps custom dark colors on macOS Aqua."""

    def __init__(
        self,
        parent: Any,
        text: str,
        command: Callable[[], None],
        *,
        font: tuple[Any, ...],
        padx: int = 6,
        pady: int = 2,
        bg: str = _BG_BTN,
        fg: str = _FG_TEXT,
        width: int | None = None,
    ) -> None:
        import tkinter as tk

        opts: dict[str, Any] = {
            "text": text,
            "font": font,
            "bg": bg,
            "fg": fg,
            "bd": 1,
            "relief": "raised",
            "padx": padx,
            "pady": pady,
            "cursor": "hand2",
        }
        if width is not None:
            opts["width"] = width
        self.widget = tk.Label(parent, **opts)
        self._command = command
        self._bg = bg
        self.widget.bind("<ButtonPress-1>", self._on_press)
        self.widget.bind("<ButtonRelease-1>", self._on_release)

    def _on_press(self, _event: Any) -> None:
        self.widget.configure(relief="sunken", bg=_BG_BTN_DOWN)

    def _on_release(self, event: Any) -> None:
        self.widget.configure(relief="raised", bg=self._bg)
        w = self.widget.winfo_width()
        h = self.widget.winfo_height()
        if 0 <= event.x <= w and 0 <= event.y <= h:
            self._command()

    def set_style(self, *, fg: str | None = None, text: str | None = None) -> None:
        cfg: dict[str, Any] = {}
        if fg is not None:
            cfg["fg"] = fg
        if text is not None:
            cfg["text"] = text
        if cfg:
            self.widget.configure(**cfg)


class _WinampSlider:
    """Compact custom canvas slider matching the Winamp deck aesthetic."""

    def __init__(
        self,
        parent: Any,
        value: float,
        min_value: float,
        on_change: Callable[[float], None],
        width: int = 104,
        height: int = 14,
    ) -> None:
        import tkinter as tk

        self._min = min_value
        self._on_change = on_change
        self._width = width
        self._height = height
        self._value = max(min_value, min(1.0, value))

        self.canvas = tk.Canvas(
            parent,
            width=width,
            height=height,
            bg=_BG_INSET,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        cy = height // 2
        self._track_bg = self.canvas.create_rectangle(
            4, cy - 2, width - 4, cy + 2, fill="#080a0e", outline="#000000"
        )
        self._fill = self.canvas.create_rectangle(
            5, cy - 1, 5, cy + 1, fill="#2be34b", outline=""
        )
        self._thumb = self.canvas.create_rectangle(
            0, 2, 8, height - 2, fill="#58637a", outline="#8c99b5"
        )
        self.canvas.bind("<ButtonPress-1>", self._on_drag)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.set_value(self._value)

    def _on_drag(self, event: Any) -> None:
        ratio = slider_ratio_from_x(float(event.x), float(self._width))
        val = max(self._min, ratio)
        self.set_value(val)
        self._on_change(val)

    def set_value(self, value: float) -> None:
        self._value = max(self._min, min(1.0, value))
        pad = 5.0
        span = self._width - 2.0 * pad
        x = pad + self._value * span
        cy = self._height // 2
        self.canvas.coords(self._fill, pad, cy - 1, max(pad, x), cy + 1)
        self.canvas.coords(self._thumb, x - 4, 2, x + 4, self._height - 2)


class WinampWidget:
    """Frameless, always-on-top, WindowShade-capable Winamp floating deck."""

    def __init__(
        self,
        synth: DroneSynth,
        mapper: UsageMapper,
        sampler: GPUSampler,
        on_tick: Callable[[], None] | None = None,
    ) -> None:
        import tkinter as tk

        self._tk = tk
        self._synth = synth
        self._mapper = mapper
        self._sampler = sampler
        self._on_tick = on_tick

        self._mode = "bars"
        self._shaded = False
        self._pinned = True
        self._closed = False
        self._drag_offset = (0, 0)
        self._tracker = PeakHoldTracker(bands=_BANDS)

        self.root = tk.Tk()
        self.root.title("watt-a-beat")
        self.root.configure(bg=_BG_OUTER)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)
        self.root.geometry("+60+60")

        self._chassis = tk.Frame(self.root, bg=_BG_CHASSIS, padx=6, pady=6)
        self._chassis.pack(fill="both", expand=True, padx=2, pady=2)

        self._build_titlebar()
        self._body = tk.Frame(self._chassis, bg=_BG_CHASSIS)
        self._body.pack(fill="both", expand=True, pady=(5, 0))
        self._build_main_display()
        self._build_mid_strip()
        self._build_track_bar()
        self._build_sliders()
        self._build_footer()
        self._bind_keys()

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.lift()

    def _bind_drag(self, widget: Any) -> None:
        widget.bind("<ButtonPress-1>", self._start_drag)
        widget.bind("<B1-Motion>", self._do_drag)
        widget.bind("<Double-Button-1>", lambda _e: self.toggle_shade())

    def _start_drag(self, event: Any) -> None:
        self._drag_offset = (
            event.x_root - self.root.winfo_x(),
            event.y_root - self.root.winfo_y(),
        )

    def _do_drag(self, event: Any) -> None:
        nx = event.x_root - self._drag_offset[0]
        ny = event.y_root - self._drag_offset[1]
        self.root.geometry(f"+{nx}+{ny}")

    def _build_titlebar(self) -> None:
        tk = self._tk
        bar = tk.Frame(self._chassis, bg=_BG_TITLE, height=20, padx=5, pady=2)
        bar.pack(fill="x")
        self._titlebar = bar
        self._bind_drag(bar)

        self._led_canvas = tk.Canvas(
            bar, width=10, height=10, bg=_BG_TITLE, highlightthickness=0
        )
        self._led_canvas.pack(side="left", padx=(0, 5))
        self._led_dot = self._led_canvas.create_oval(
            1, 1, 9, 9, fill=_FG_GREEN, outline="#0a2910"
        )
        self._bind_drag(self._led_canvas)

        title = tk.Label(
            bar,
            text="WATT-A-BEAT",
            font=(_MONO, 9, "bold"),
            bg=_BG_TITLE,
            fg="#e6f0ff",
        )
        title.pack(side="left")
        self._bind_drag(title)

        # Compact inline readout + micro-meter shown only in WindowShade mode.
        self._shade_box = tk.Frame(bar, bg=_BG_TITLE)
        self._shade_lbl = tk.Label(
            self._shade_box,
            text="  0% A2   90BPM",
            font=(_MONO, 9, "bold"),
            bg="#060a07",
            fg=_FG_GREEN,
            padx=5,
        )
        self._shade_lbl.pack(side="left", padx=(6, 4))
        self._bind_drag(self._shade_lbl)

        self._shade_canvas = tk.Canvas(
            self._shade_box,
            width=54,
            height=14,
            bg="#050809",
            highlightthickness=0,
        )
        self._shade_canvas.pack(side="left", padx=(0, 4))
        self._shade_rects = [
            self._shade_canvas.create_rectangle(
                2 + i * 6, 12, 6 + i * 6, 12, fill="#2be34b", outline=""
            )
            for i in range(_SHADE_BARS)
        ]
        self._bind_drag(self._shade_canvas)

        # Grip lines shown in full mode.
        self._grip = tk.Canvas(bar, height=12, width=120, bg=_BG_TITLE, highlightthickness=0)
        self._grip.pack(side="left", fill="x", expand=True, padx=6)
        for y in (3, 6, 9):
            self._grip.create_line(0, y, 220, y, fill="#4e79b8")
        self._bind_drag(self._grip)

        # Right-side window buttons: TOP (pin), _ (WindowShade), X (quit).
        self._close_btn = _WinampButton(
            bar, "x", self.close, font=(_MONO, 8, "bold"), padx=4, pady=0
        )
        self._close_btn.widget.pack(side="right", padx=(2, 0))

        self._shade_btn = _WinampButton(
            bar, "_", self.toggle_shade, font=(_MONO, 8, "bold"), padx=4, pady=0
        )
        self._shade_btn.widget.pack(side="right", padx=(2, 0))

        self._pin_btn = _WinampButton(
            bar, "TOP", self.toggle_pin, font=(_MONO, 8, "bold"), padx=4, pady=0, fg=_FG_GREEN
        )
        self._pin_btn.widget.pack(side="right", padx=(2, 0))

        self._shade_mute_btn = _WinampButton(
            self._shade_box, "M", self.toggle_mute, font=(_MONO, 8, "bold"), padx=4, pady=0
        )
        self._shade_mute_btn.widget.pack(side="left")

    def _build_main_display(self) -> None:
        tk = self._tk
        row = tk.Frame(self._body, bg=_BG_CHASSIS)
        row.pack(fill="x", pady=(0, 5))

        # Left phosphor green LCD panel
        lcd = tk.Frame(
            row, bg=_BG_LCD, bd=1, relief="sunken", width=112, height=96, padx=6, pady=5
        )
        lcd.pack(side="left", fill="y", padx=(0, 5))
        lcd.pack_propagate(False)

        tk.Label(
            lcd, text="GPU UTIL", font=(_MONO, 8), bg=_BG_LCD, fg=_FG_GREEN_DIM, anchor="w"
        ).pack(fill="x")
        self._pct_lbl = tk.Label(
            lcd, text=" 0%", font=(_MONO, 21, "bold"), bg=_BG_LCD, fg=_FG_GREEN, anchor="w"
        )
        self._pct_lbl.pack(fill="x")
        self._bpm_lbl = tk.Label(
            lcd, text="90 BPM", font=(_MONO, 9), bg=_BG_LCD, fg=_FG_GREEN_SOFT, anchor="w"
        )
        self._bpm_lbl.pack(fill="x")

        sub = tk.Frame(lcd, bg=_BG_LCD)
        sub.pack(fill="x", side="bottom")
        self._note_lbl = tk.Label(
            sub, text="A2", font=(_MONO, 9, "bold"), bg=_BG_LCD, fg=_FG_GREEN_SOFT
        )
        self._note_lbl.pack(side="left")
        self._hz_lbl = tk.Label(
            sub, text="110Hz", font=(_MONO, 9), bg=_BG_LCD, fg=_FG_GREEN_SOFT
        )
        self._hz_lbl.pack(side="right")

        # Right visualizer CRT box
        vis_box = tk.Frame(row, bg=_BG_CRT, bd=1, relief="sunken", padx=4, pady=4)
        vis_box.pack(side="left", fill="both", expand=True)

        self._marquee_lbl = tk.Label(
            vis_box,
            text="* WATT-A-BEAT *",
            font=(_MONO, 8),
            bg="#0a120c",
            fg=_FG_GREEN,
            anchor="w",
            padx=4,
            pady=1,
            width=30,
        )
        self._marquee_lbl.pack(fill="x", pady=(0, 3))

        self._vis_w = 240
        self._vis_h = 72
        self._vis = tk.Canvas(
            vis_box,
            width=self._vis_w,
            height=self._vis_h,
            bg=_BG_CRT,
            highlightthickness=0,
            cursor="hand2",
        )
        self._vis.pack(fill="both", expand=True)
        self._vis.bind("<Button-1>", lambda _e: self.cycle_mode())

        # Background scanline grid
        for y in range(8, self._vis_h, 8):
            self._vis.create_line(0, y, self._vis_w, y, fill="#102415")

        # Pre-allocate LED bar segments + peak caps for zero-allocation 30 fps updates
        bw = (self._vis_w - 8) / _BANDS
        self._bar_segs: list[list[int]] = []
        self._peak_caps: list[int] = []
        for i in range(_BANDS):
            x0 = 4 + i * bw
            x1 = x0 + bw - 2
            col_segs: list[int] = []
            for s in range(_SEGS):
                y1 = self._vis_h - 3 - s * 5
                y0 = y1 - 3
                rect = self._vis.create_rectangle(
                    x0, y0, x1, y1,
                    fill=bar_segment_color(s, _SEGS),
                    outline="",
                    state="hidden",
                )
                col_segs.append(rect)
            self._bar_segs.append(col_segs)
            cap = self._vis.create_rectangle(
                x0, self._vis_h - 4, x1, self._vis_h - 2,
                fill=_FG_PEAK,
                outline="",
                state="hidden",
            )
            self._peak_caps.append(cap)

        # Pre-allocate oscilloscope line + ghost trail
        flat = [0, self._vis_h / 2, self._vis_w, self._vis_h / 2]
        self._scope_ghost = self._vis.create_line(
            *flat, fill="#165a28", width=3, state="hidden"
        )
        self._scope_line = self._vis.create_line(
            *flat, fill="#4dff75", width=1.6, state="hidden"
        )
        self._prev_scope_coords: list[float] = list(flat)

    def _build_mid_strip(self) -> None:
        tk = self._tk
        mid = tk.Frame(self._body, bg=_BG_INSET, bd=1, relief="sunken", padx=5, pady=3)
        mid.pack(fill="x", pady=(0, 5))

        self._track_badge = tk.Label(
            mid, text="HUM", font=(_MONO, 8, "bold"), bg="#09100b", fg=_FG_GREEN, padx=4
        )
        self._track_badge.pack(side="left", padx=(0, 3))
        self._drum_badge = tk.Label(
            mid, text="DRUMS", font=(_MONO, 8, "bold"), bg="#09100b", fg=_FG_GREEN, padx=4
        )
        self._drum_badge.pack(side="left", padx=(0, 3))
        rate_khz = round(self._synth.sample_rate / 1000)
        tk.Label(
            mid, text=f"{rate_khz}kHz", font=(_MONO, 8), bg="#09100b", fg=_FG_GREEN_SOFT, padx=4
        ).pack(side="left", padx=(0, 6))

        self._meter_w = 190
        self._meter = tk.Canvas(
            mid, width=self._meter_w, height=10, bg="#07090d", highlightthickness=0
        )
        self._meter.pack(side="left", fill="x", expand=True)
        self._meter_segs = []
        n_meter = 24
        seg_w = self._meter_w / n_meter
        for i in range(n_meter):
            x0 = 1 + i * seg_w
            x1 = x0 + seg_w - 2
            r = self._meter.create_rectangle(
                x0, 2, x1, 8, fill=bar_segment_color(i, n_meter), outline="", state="hidden"
            )
            self._meter_segs.append(r)

    def _build_track_bar(self) -> None:
        tk = self._tk
        bar = tk.Frame(self._body, bg=_BG_CHASSIS)
        bar.pack(fill="x", pady=(0, 5))
        self._track_btns: dict[str, _WinampButton] = {}
        for idx, track in enumerate(TRACKS):
            btn = _WinampButton(
                bar,
                track.id.upper(),
                lambda tid=track.id: self._synth.set_track(tid),
                font=(_MONO, 8, "bold"),
                padx=4,
                pady=2,
            )
            btn.widget.pack(side="left", fill="x", expand=True, padx=(0 if idx == 0 else 3, 0))
            self._track_btns[track.id] = btn

    def _build_sliders(self) -> None:
        tk = self._tk
        row = tk.Frame(self._body, bg=_BG_INSET, bd=1, relief="sunken", padx=6, pady=4)
        row.pack(fill="x", pady=(0, 5))

        tk.Label(row, text="VOL", font=(_MONO, 8), bg=_BG_INSET, fg=_FG_DIM).pack(side="left")
        self._vol_slider = _WinampSlider(
            row,
            value=self._synth.current_volume,
            min_value=0.01,
            on_change=self._synth.set_volume,
        )
        self._vol_slider.canvas.pack(side="left", padx=(4, 3))
        self._vol_lbl = tk.Label(
            row, text="25%", font=(_MONO, 8), bg=_BG_INSET, fg=_FG_GREEN, width=4, anchor="e"
        )
        self._vol_lbl.pack(side="left", padx=(0, 10))

        tk.Label(row, text="DRM", font=(_MONO, 8), bg=_BG_INSET, fg=_FG_DIM).pack(side="left")
        self._drm_slider = _WinampSlider(
            row,
            value=self._synth.current_drum_level,
            min_value=0.0,
            on_change=self._synth.set_drum_level,
        )
        self._drm_slider.canvas.pack(side="left", padx=(4, 3))
        self._drm_lbl = tk.Label(
            row, text="55%", font=(_MONO, 8), bg=_BG_INSET, fg=_FG_GREEN, width=4, anchor="e"
        )
        self._drm_lbl.pack(side="left")

    def _build_footer(self) -> None:
        tk = self._tk
        row = tk.Frame(self._body, bg=_BG_CHASSIS)
        row.pack(fill="x")

        self._bars_btn = _WinampButton(
            row, "BARS", lambda: self.set_mode("bars"), font=(_MONO, 8, "bold"), fg=_FG_GREEN
        )
        self._bars_btn.widget.pack(side="left")

        self._scope_btn = _WinampButton(
            row, "SCOPE", lambda: self.set_mode("scope"), font=(_MONO, 8, "bold")
        )
        self._scope_btn.widget.pack(side="left", padx=(3, 0))

        self._mute_btn = _WinampButton(
            row, "MUTE", self.toggle_mute, font=(_MONO, 8, "bold"), width=5
        )
        self._mute_btn.widget.pack(side="right")

        self._drums_btn = _WinampButton(
            row, "DRUMS", self.toggle_drums, font=(_MONO, 8, "bold"), fg=_FG_GREEN
        )
        self._drums_btn.widget.pack(side="right", padx=(0, 3))

    def _bind_keys(self) -> None:
        self.root.bind("<ButtonPress-1>", lambda _e: self.root.focus_force())
        self.root.bind("<Escape>", lambda _e: self.close())
        self.root.bind("q", lambda _e: self.close())
        self.root.bind("m", lambda _e: self.toggle_mute())
        self.root.bind("d", lambda _e: self.toggle_drums())
        self.root.bind("s", lambda _e: self.toggle_shade())
        self.root.bind("v", lambda _e: self.cycle_mode())
        self.root.bind("<space>", lambda _e: self.cycle_mode())
        for idx, track in enumerate(TRACKS, start=1):
            self.root.bind(str(idx), lambda _e, tid=track.id: self._synth.set_track(tid))

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._bars_btn.set_style(fg=_FG_GREEN if mode == "bars" else _FG_TEXT)
        self._scope_btn.set_style(fg=_FG_GREEN if mode == "scope" else _FG_TEXT)

    def cycle_mode(self) -> None:
        self.set_mode("scope" if self._mode == "bars" else "bars")

    def toggle_drums(self) -> None:
        self._synth.set_drums(not self._synth.drums_enabled)

    def toggle_mute(self) -> None:
        self._synth.set_muted(not self._synth.muted)

    def toggle_pin(self) -> None:
        self._pinned = not self._pinned
        self.root.attributes("-topmost", self._pinned)
        self._pin_btn.set_style(fg=_FG_GREEN if self._pinned else _FG_DIM)

    def toggle_shade(self) -> None:
        self._shaded = not self._shaded
        if self._shaded:
            self._body.pack_forget()
            self._grip.pack_forget()
            self._shade_box.pack(side="left", padx=(4, 4))
            self._shade_btn.set_style(text="+")
        else:
            self._shade_box.pack_forget()
            self._grip.pack(side="left", fill="x", expand=True, padx=6)
            self._body.pack(fill="both", expand=True, pady=(5, 0))
            self._shade_btn.set_style(text="_")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.root.quit()
            self.root.destroy()

    def _render_bars(self, levels: list[float], peaks: list[float]) -> None:
        self._vis.itemconfigure(self._scope_line, state="hidden")
        self._vis.itemconfigure(self._scope_ghost, state="hidden")
        for i in range(_BANDS):
            lit = round(levels[i] * _SEGS)
            segs = self._bar_segs[i]
            for s in range(_SEGS):
                self._vis.itemconfigure(segs[s], state="normal" if s < lit else "hidden")
            if peaks[i] > 0.02:
                bw = (self._vis_w - 8) / _BANDS
                x0 = 4 + i * bw
                x1 = x0 + bw - 2
                py = max(2.0, self._vis_h - 3 - round(peaks[i] * (_SEGS - 1)) * 5)
                self._vis.coords(self._peak_caps[i], x0, py - 2, x1, py)
                self._vis.itemconfigure(self._peak_caps[i], state="normal")
            else:
                self._vis.itemconfigure(self._peak_caps[i], state="hidden")

    def _render_scope(self, scope: list[float], muted: bool) -> None:
        for i in range(_BANDS):
            for seg in self._bar_segs[i]:
                self._vis.itemconfigure(seg, state="hidden")
            self._vis.itemconfigure(self._peak_caps[i], state="hidden")

        n = max(2, len(scope))
        coords: list[float] = []
        mid_y = self._vis_h / 2.0
        amp = self._vis_h * 0.44
        for i, sample in enumerate(scope):
            x = (i / (n - 1)) * self._vis_w
            y = mid_y - sample * amp
            coords.extend((x, y))

        self._vis.coords(self._scope_ghost, *self._prev_scope_coords)
        self._vis.coords(self._scope_line, *coords)
        self._vis.itemconfigure(
            self._scope_ghost, state="hidden" if muted else "normal"
        )
        self._vis.itemconfigure(
            self._scope_line,
            state="normal",
            fill="#3c4b41" if muted else "#4dff75",
        )
        self._prev_scope_coords = coords

    def _render_shade_bars(self, levels: list[float]) -> None:
        step = max(1, len(levels) // _SHADE_BARS)
        for i in range(_SHADE_BARS):
            chunk = levels[i * step : (i + 1) * step]
            val = max(chunk) if chunk else 0.0
            h = max(1.0, val * 12.0)
            x0 = 2 + i * 6
            self._shade_canvas.coords(self._shade_rects[i], x0, 13 - h, x0 + 4, 13)
            self._shade_canvas.itemconfigure(
                self._shade_rects[i], fill=bar_segment_color(int(val * 13), 14)
            )

    def _tick(self) -> None:
        if self._closed:
            return
        if self._on_tick is not None:
            self._on_tick()

        snap = self._synth.visual_snapshot(bands=_BANDS, scope_points=_SCOPE_POINTS)
        usage = float(snap["usage"])  # type: ignore[arg-type]
        hz = float(snap["hz"])  # type: ignore[arg-type]
        bpm = float(snap["bpm"])  # type: ignore[arg-type]
        track = str(snap["track"])
        drums = bool(snap["drums"])
        muted = bool(snap["muted"])
        vol = float(snap["volume"])  # type: ignore[arg-type]
        drm_lvl = float(snap["drum_level"])  # type: ignore[arg-type]
        rms = float(snap["rms"])  # type: ignore[arg-type]
        raw_bands: list[float] = snap["bands"]  # type: ignore[assignment]
        scope: list[float] = snap["scope"]  # type: ignore[assignment]
        err = self._sampler.error
        _, note, _ = self._mapper.describe(usage, hz=hz)

        levels, peaks = self._tracker.update(raw_bands, muted=muted)

        self._led_canvas.itemconfigure(
            self._led_dot,
            fill=_FG_AMBER if (err or muted) else _FG_GREEN,
        )

        if self._shaded:
            self._shade_lbl.configure(text=format_shade_readout(usage, note, bpm, drums))
            self._shade_mute_btn.set_style(fg=_FG_AMBER if muted else _FG_TEXT)
            self._render_shade_bars(levels)
        else:
            self._pct_lbl.configure(text=f"{round(usage):>2d}%")
            self._bpm_lbl.configure(text=f"{round(bpm)} BPM" if drums else "DRONE")
            self._note_lbl.configure(text=note)
            self._hz_lbl.configure(text=f"{round(hz)}Hz")
            self._marquee_lbl.configure(
                text=format_marquee(
                    track, self._sampler.backend_description, bpm, drums, err
                ),
                fg=_FG_AMBER if err else _FG_GREEN,
            )
            self._track_badge.configure(text=track.upper())
            self._drum_badge.configure(fg=_FG_GREEN if drums else _FG_DIM)
            for tid, btn in self._track_btns.items():
                btn.set_style(fg=_FG_GREEN if tid == track else _FG_TEXT)
            self._drums_btn.set_style(fg=_FG_GREEN if drums else _FG_TEXT)
            self._mute_btn.set_style(
                fg=_FG_AMBER if muted else _FG_TEXT,
                text="MUTED" if muted else "MUTE",
            )
            self._vol_lbl.configure(text=f"{round(vol * 100)}%")
            self._drm_lbl.configure(text=f"{round(drm_lvl * 100)}%")

            meter_frac = 0.0 if muted else max(rms, (usage / 100.0) * 0.45)
            lit_meter = round(min(1.0, meter_frac) * len(self._meter_segs))
            for idx, seg in enumerate(self._meter_segs):
                self._meter.itemconfigure(
                    seg, state="normal" if idx < lit_meter else "hidden"
                )

            if self._mode == "bars":
                self._render_bars(levels, peaks)
            else:
                self._render_scope(scope, muted=muted)

        self.root.after(_TICK_MS, self._tick)

    def run(self) -> None:
        self._tick()
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.close()
            raise


def run_gui(
    synth: DroneSynth,
    mapper: UsageMapper,
    sampler: GPUSampler,
    on_tick: Callable[[], None] | None = None,
) -> None:
    """Launch the frameless floating Winamp widget on the main thread."""
    try:
        widget = WinampWidget(
            synth=synth, mapper=mapper, sampler=sampler, on_tick=on_tick
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Could not open desktop GUI window (tkinter requires a display): {exc}"
        ) from exc
    widget.run()
