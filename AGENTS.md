# AGENTS.md

Project guidance for AI agents working on **watt-a-beat**.

`CLAUDE.md` is a symlink to this file — keep one source of truth.

## Project

Python CLI that hums a continuous musical drone pitched from GPU usage (Apple Silicon and NVIDIA).

- Package: `watt_a_beat/`; console script `watt-a-beat` → `watt_a_beat.cli:entry` (raises `SystemExit` so exit codes work)
- Invoke via `uv run watt-a-beat` or `python -m watt_a_beat`. **No top-level `main.py`** — it was removed on purpose; do not reintroduce it
- Targets: macOS (rootless via `ioreg`, optional `powermetrics` with `sudo`) and NVIDIA GPUs on Linux/Windows (via `nvidia-smi`, no root required). Planned roadmap: additional pluggable GPU backends for AMD, Intel, etc.
- Sound: minor pentatonic (root `A2`, default span 2 octaves), portamento glide (~120 ms), volume soft-linked to usage with a floor

## File map

- `spec.json` and `spec.py` — shared musical defaults, track presets, and drum patterns. The Python loader reads the package resource. Update the copy embedded in `docs/index.html` when the spec changes. A parity test checks both copies.
- `gpu.py` — pluggable `GPUBackend` registry (`apple` via rootless `ioreg`, `powermetrics` via `powermetrics`, `nvidia` via `nvidia-smi`), `resolve_backend` (`auto` picks `apple` on macOS, `nvidia` if `nvidia-smi` is on `PATH`), and `GPUSampler` background poller with interval pacing under a lock
- `audio.py` — `UsageMapper` (usage → scale frequency) and `DroneSynth` (streaming callback: portamento, usage-linked volume, usage smoothing, drum mix, live mute/volume/drum-level controls, and thread-safe `visual_snapshot` FFT/scope readout); renderers for the 5 timbres
- `gui.py` — zero-dependency frameless always-on-top `tkinter` Winamp Classic Deck widget (`WinampWidget`, `run_gui`) with real-time 20-band peak-hold FFT `BARS` + `SCOPE` oscilloscope, live track/drums/mute/volume/drum-level controls, and collapsible WindowShade mini-bar (no HTTP server or browser)
- `tracks.py` — frozen `TrackPreset` registry: `hum`, `warm`, `buzz`, `pulse`, `glass`
- `drums.py` — `DrumMachine`: synthesized kick/snare/hat, 16-step patterns, BPM ~72–148 from usage, denser hits when busy
- `cli.py` — argparse flags, `questionary` prompts (track dropdown, drums confirm; both skipped when non-TTY or explicit flag → defaults `hum` + drums on), main loop, status line (usage %, note, Hz, drum BPM)
- `docs/` — static landing page (`index.html`, featuring the merged interactive Web Audio Winamp Classic Deck audition), SVG favicon (`favicon.svg`), and `winamp-widget.png` (used by `README.md`), GitHub Pages ready
- `tests/` — `test_gpu.py`, `test_audio.py`, `test_drums.py`, `test_tracks.py`, `test_cli.py`, `test_lifecycle.py`, `test_gui.py`, `test_docs.py`

## Invariants

- The audio callback must stay vectorized (`numpy`) — a per-sample Python loop underruns easily with `sounddevice`. Soft-clip additive waves with `tanh`
- Sampler runs on a background thread; the callback only reads the latest state under the synth's lock
- Separate lifecycle locks serialize sampler and stream startup and shutdown. Keep the callback lock free of stream I/O and thread joins. Audio streams close even if startup or shutdown fails.
- Validate scale notes including the warm detune below Nyquist before sampling. Mask additive harmonics at or above Nyquist per sample during glides.
- The `warm` timbre keeps independent primary and detuned oscillator phases across buffers, including pitch changes.
- `import sounddevice` in `audio.py` is at module level, so **tests also need PortAudio** (bundled on macOS/Windows; system PortAudio package required on Linux — CI uses `macos-latest`)
- Drum hits are scheduled by step boundary, not per sample; one-shots carry tails across buffers, mixing carried voices before queueing new hits.
- Prime usage and pitch before starting PortAudio. With a scale, derive pitch from smoothed usage. The supplied Hz value is the fallback without a scale. Both `--smooth` and `--glide` accept fractional milliseconds, with zero disabling the respective easing.
- The CLI shows `synth.current_usage` and names the note from `synth.current_hz`. Pad shorter redraws to clear old errors. The widget uses the pitch in its visual snapshot.

## GPU sampling

- `resolve_backend("auto")` selects `apple` (`ioreg`, rootless) when `sys.platform == "darwin"`, else `nvidia` if `shutil.which("nvidia-smi")` succeeds, else raises `GPUSampleError`
- `apple` (`ioreg`): no root required; queries `ioreg -r -d 1 -c IOAccelerator -a` (XML plist parsed via `plistlib`), reads `PerformanceStatistics["Device Utilization %"]` (fallback `"GPU Activity(%)"`), and takes `max` across accelerator entries
- `powermetrics`: opt-in (`--backend powermetrics`); must run as root; without sudo it prints `powermetrics must be invoked as the superuser`. Suggest `sudo uv run watt-a-beat --backend powermetrics` only for privilege errors. Preserve other diagnostics on one line. Parse `GPU HW active residency: X.XX%` first; fall back to `100 - GPU idle residency`
- `nvidia` (`nvidia-smi`): no root required; queries `nvidia-smi [--id=<gpu>] --query-gpu=utilization.gpu --format=csv,noheader,nounits`, skips unavailable entries (`[N/A]` / `[Not Supported]`), and takes `max` across visible GPUs. Multi-line stderr/stdout errors are whitespace-flattened so the `\r` status line never wraps
- `GPUSampler._run()` uniformly paces iterations via `stop.wait(max(0.01, interval_s - elapsed))`, which yields `0.01` s after blocking `powermetrics` calls and paces fast `ioreg` / `nvidia-smi` queries to `--interval` while waking immediately on `stop()`
- Sampler shutdown retains and joins its worker until the in-flight sample finishes or reaches its bounded subprocess timeout; each worker gets a fresh stop event so a restart cannot revive a delayed launch after Ctrl+C.

## Conventions

- Every agent's overall goal is to always reduce complexity and minimize the lines of code written, without sacrificing correctness or required behavior.
- Prefer editing within `watt_a_beat/`; keep the package small and focused
- Commands: `make sync` (deps, default goal), `make test` (pytest + coverage gate `--cov-fail-under=75`); dev deps live in `[dependency-groups] dev`
- Unit tests never touch real `powermetrics` or audio devices — mock `subprocess.run`, `GPUSampler`, and `DroneSynth` at the CLI boundary; drive callback math via `synth._callback(out, frames, None, None)` with a fake buffer
- Do not edit plan files the user attaches unless asked
- Do not commit unless the user asks
- After meaningful sessions, update the relevant sections above so this file stays current

## Tooling & CI

- `Makefile`: `sync` (`uv sync --group dev`) and `test` (`uv run pytest`, depends on `sync`)
- `.github/workflows/ci.yml`: `make sync` + `make test` on pushes to `main` and on PRs, on `macos-latest`
- `.github/workflows/publish.yml`: builds wheel/sdist via `uv build` and publishes to PyPI via Trusted Publishing (`pypa/gh-action-pypi-publish@release/v1`) on published GitHub releases and `workflow_dispatch`

## Releases

- Bump `version` in `pyproject.toml`, `__version__` in `watt_a_beat/__init__.py`, and the tag together: `vX.Y.Z` — minor for features, patch for fixes — tagging the current `main`
- Create with `gh release create vX.Y.Z --title "watt-a-beat vX.Y.Z" --notes-file <notes>`; write notes by hand (features, requirements, install & run) rather than `--generate-notes` (publishing the release triggers `.github/workflows/publish.yml`)
- Latest release is `v0.5.1` (2026-12-12), with startup, pitch, timing, status and GPU diagnostic fixes.
