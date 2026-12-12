# watt-a-beat

A **Winamp-style floating desktop widget** and CLI that hums a continuous
musical drone and procedural beat pitched from your GPU usage (macOS or NVIDIA).

Higher GPU load → higher note on a minor pentatonic scale, faster drums, and
bouncing 20-band peak-hold FFT bars in a frameless, always-on-top retro deck
you can collapse into a 30 px Winamp WindowShade mini-bar.

![watt-a-beat Winamp-style floating widget](docs/winamp-widget.png)

- **Winamp Classic Deck (`watt-a-beat --gui`):** zero extra dependencies (`tkinter`), no browser tab or local server — draggable titlebar, always-on-top `TOP` pin, `BARS` / `SCOPE` visualizers, live track/drums/mute/volume controls, and one-click WindowShade mini-bar collapse
- **Rootless GPU telemetry:** no `sudo` needed on macOS (`ioreg`) or NVIDIA (`nvidia-smi`)

## Requirements

- **macOS (Apple Silicon / Intel):** `ioreg` (built-in, no `sudo`); optional `--backend powermetrics` uses `powermetrics` (requires `sudo`)
- **NVIDIA (Linux / Windows):** NVIDIA driver with `nvidia-smi` on `PATH` (no `sudo`; on Linux, install system PortAudio such as `portaudio` / `libportaudio2`)
- Python 3.12+

## Install

From PyPI:

```bash
pip install watt-a-beat
# or with uv:
uv tool install watt-a-beat
```

From source (for development):

```bash
uv sync --group dev
```

## Test

```bash
uv run pytest
```

## Run

Auto-detect selects `apple` (`ioreg`) on macOS and `nvidia` wherever `nvidia-smi` is on `PATH` — neither requires `sudo`:

```bash
uv run watt-a-beat
# launch as a frameless always-on-top floating Winamp widget (no browser, zero extra deps):
uv run watt-a-beat --gui
# or target a specific NVIDIA GPU (index, UUID, PCI bus ID, or comma-separated list):
uv run watt-a-beat --gpu 0
# or use Apple Silicon powermetrics HW active residency (requires sudo):
sudo uv run watt-a-beat --backend powermetrics
```

Or as a module:

```bash
uv run python -m watt_a_beat
```

> Note: On Linux NVIDIA machines without persistence mode enabled, each `nvidia-smi` invocation can take longer than `--interval`. Enabling `nvidia-persistenced` keeps queries fast (~25 ms).

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--backend NAME` | `auto` | GPU backend: `auto`, `apple` (`ioreg`), `powermetrics`, or `nvidia` |
| `--gpu ID` | *(all)* | NVIDIA GPU index, UUID, PCI bus ID, or comma-separated list (default: busiest GPU visible to `nvidia-smi`) |
| `--interval MS` | `500` | GPU sample interval; at least `100` ms |
| `--root NOTE` | `A2` | Root of the minor pentatonic (e.g. `C3`) |
| `--octaves N` | `2.0` | Positive span in octaves. All notes including warm detuning must stay below 22,050 Hz. |
| `--volume V` | `0.25` | Peak volume in `(0, 1]` |
| `--glide MS` | `120` | Portamento time constant in ms, `0` disables glide |
| `--smooth MS` | `500` | Nonnegative usage smoothing time constant; `0` disables |
| `--track NAME` | *(dropdown)* | Timbre: `hum`, `warm`, `buzz`, `pulse`, `glass` |
| `--drums` / `--no-drums` | *(ask / on)* | Procedural kick/snare/hats under the drone |
| `--drum-level V` | `0.55` | Drum mix level `0–1` |
| `--gui` | *(off)* | Launch the frameless always-on-top Winamp-style floating widget (`tkinter`, with `BARS`/`SCOPE`, live controls, and WindowShade mini-bar collapse) |

Numeric options must be finite. Invalid values exit with code `2` before GPU
sampling or audio startup.

If `--track` is omitted and stdin is a TTY, an interactive dropdown asks which
timbre to use. A confirm prompt asks about drums unless `--drums` /
`--no-drums` is set. Non-interactive runs default to `hum` + drums on.

Example:

```bash
uv run watt-a-beat --track warm --drums --drum-level 0.6
```

Status line while running:

```text
[hum] GPU  42.3% → G3 ( 196.0 Hz)  drums 104.1 BPM
```

Ctrl+C stops cleanly, including during startup. Shutdown waits for any
in-flight GPU sample to finish or reach its subprocess timeout. Audio streams
are closed on startup and shutdown failures.

## How it works

1. Background thread polls GPU utilization via `ioreg` on macOS (no `sudo`, reading `IOAccelerator` `PerformanceStatistics`), optional `powermetrics` on Apple Silicon, or `nvidia-smi` on NVIDIA (takes the highest utilization across visible GPUs unless `--gpu` is set)
2. The usage signal is exponentially eased (`--smooth`), then mapped onto a
   minor pentatonic spanning `--octaves` from `--root`, so jumps in GPU load
   glide through the scale up *and* down
3. A streaming drone glides toward that pitch; timbre comes from the selected track (`hum` / `warm` / `buzz` / `pulse` / `glass`)
   — `warm` keeps two independent oscillator phases continuous across buffers
4. Optional procedural drums (kick / snare / hats) ride underneath — BPM and pattern density rise with GPU load; hits are scheduled at sixteenth-note boundaries

## Roadmap

- Additional GPU backends (AMD, Intel) alongside Apple Silicon (`powermetrics`) and NVIDIA (`nvidia-smi`)
