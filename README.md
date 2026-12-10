# watt-a-beat

Hum a continuous musical drone whose pitch follows Apple Silicon GPU usage.

Higher GPU load → higher note on a minor pentatonic scale, with a short
portamento glide so it feels like humming rather than jumping.

## Requirements

- macOS on Apple Silicon
- Python 3.12+
- Root access for `powermetrics` (GPU residency sampling)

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

`powermetrics` must run as root:

```bash
sudo uv run watt-a-beat
```

Or as a module:

```bash
sudo uv run python -m watt_a_beat
```

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--interval MS` | `500` | Sample interval for powermetrics; at least `100` ms |
| `--root NOTE` | `A2` | Root of the minor pentatonic (e.g. `C3`) |
| `--octaves N` | `2.0` | Positive scale span in octaves |
| `--volume V` | `0.25` | Peak volume in `(0, 1]` |
| `--glide MS` | `120` | Nonnegative portamento time constant |
| `--smooth MS` | `500` | Nonnegative usage smoothing time constant; `0` disables |
| `--track NAME` | *(dropdown)* | Timbre: `hum`, `warm`, `buzz`, `pulse`, `glass` |
| `--drums` / `--no-drums` | *(ask / on)* | Procedural kick/snare/hats under the drone |
| `--drum-level V` | `0.55` | Drum mix level `0–1` |

Numeric options must be finite. Invalid values exit with code `2` before GPU
sampling or audio startup.

If `--track` is omitted and stdin is a TTY, an interactive dropdown asks which
timbre to use. A confirm prompt asks about drums unless `--drums` /
`--no-drums` is set. Non-interactive runs default to `hum` + drums on.

Example:

```bash
sudo uv run watt-a-beat --track warm --drums --drum-level 0.6
```

Status line while running:

```text
[hum] GPU  42.3% → G3 ( 196.0 Hz)  drums 104.1 BPM
```

Ctrl+C stops cleanly, including during startup. Shutdown waits for any
in-flight GPU sample to finish or reach its subprocess timeout. Audio streams
are closed on startup and shutdown failures.

## How it works

1. Background thread samples GPU HW active residency via `powermetrics`
2. The usage signal is exponentially eased (`--smooth`), then mapped onto a
   minor pentatonic spanning `--octaves` from `--root`, so jumps in GPU load
   glide through the scale up *and* down
3. A streaming drone glides toward that pitch; timbre comes from the selected track (`hum` / `warm` / `buzz` / `pulse` / `glass`)
   — `warm` keeps two independent oscillator phases continuous across buffers
4. Optional procedural drums (kick / snare / hats) ride underneath — BPM and pattern density rise with GPU load; hits are scheduled at sixteenth-note boundaries

## Roadmap

- Multi-GPU backend support (NVIDIA, AMD, Intel, and pluggable samplers alongside Apple Silicon `powermetrics`)
