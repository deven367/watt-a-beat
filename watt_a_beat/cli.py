"""CLI for watt-a-beat."""

from __future__ import annotations

import argparse
import math
import sys
import time

import questionary
from questionary import Style

from watt_a_beat import __version__
from watt_a_beat.audio import DroneSynth, UsageMapper, parse_note
from watt_a_beat.gpu import BACKEND_NAMES, GPUSampleError, GPUSampler
from watt_a_beat.gui import run_gui
from watt_a_beat.spec import SPEC
from watt_a_beat.tracks import (
    DEFAULT_TRACK,
    TRACK_BY_ID,
    TRACKS,
    resolve_track,
    track_choices,
)

_DROPDOWN_STYLE = Style(
    [
        ("qmark", "fg:cyan bold"),
        ("question", "bold"),
        ("answer", "fg:cyan"),
        ("pointer", "fg:cyan bold"),
        ("highlighted", "fg:cyan bold"),
        ("selected", "fg:cyan"),
    ]
)


def build_parser() -> argparse.ArgumentParser:
    track_ids = ", ".join(t.id for t in TRACKS)
    synth = SPEC["synth"]
    parser = argparse.ArgumentParser(
        prog="watt-a-beat",
        description="Hum a continuous musical drone whose pitch follows GPU usage.",
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_NAMES,
        default="auto",
        help="GPU sampling backend (default: %(default)s)",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        metavar="ID",
        help=(
            "NVIDIA GPU index, UUID, PCI bus ID, or comma-separated list "
            "(default: busiest GPU visible to nvidia-smi)"
        ),
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=synth["interval_ms"],
        metavar="MS",
        help="GPU sample interval in milliseconds (default: %(default)s)",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=SPEC["scale"]["root_note"],
        help="root note of the minor pentatonic scale (default: %(default)s)",
    )
    parser.add_argument(
        "--octaves",
        type=float,
        default=SPEC["scale"]["octaves"],
        help="scale span in octaves (default: %(default)s)",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=synth["volume"],
        help="peak volume 0–1 (default: %(default)s)",
    )
    parser.add_argument(
        "--glide",
        type=float,
        default=synth["glide_ms"],
        metavar="MS",
        help="portamento in milliseconds, 0 disables glide (default: %(default)g)",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=synth["smooth_ms"],
        metavar="MS",
        help=(
            "usage smoothing time constant in milliseconds; "
            "0 disables smoothing (default: %(default)g)"
        ),
    )
    parser.add_argument(
        "--track",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            f"track timbre ({track_ids}). "
            "If omitted, shows an interactive dropdown when stdin is a TTY."
        ),
    )
    parser.add_argument(
        "--drums",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="layer procedural drums under the drone (default: ask / on)",
    )
    parser.add_argument(
        "--drum-level",
        type=float,
        default=SPEC["drums"]["level"],
        metavar="V",
        help="drum mix level 0–1 (default: %(default)s)",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        default=False,
        help="launch the floating Winamp-style desktop widget (tkinter)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def choose_track(explicit: str | None) -> str:
    """Resolve track from --track, interactive dropdown, or default."""
    if explicit is not None:
        return resolve_track(explicit).id

    if not sys.stdin.isatty():
        print(
            f"watt-a-beat: no TTY for track dropdown; using default track "
            f"{DEFAULT_TRACK!r}",
            file=sys.stderr,
        )
        return DEFAULT_TRACK

    choices = [
        questionary.Choice(title=label, value=track_id)
        for label, track_id in track_choices()
    ]
    selected = questionary.select(
        "Select a track timbre:",
        choices=choices,
        default=DEFAULT_TRACK,
        style=_DROPDOWN_STYLE,
        use_shortcuts=True,
    ).ask()

    if selected is None:
        raise KeyboardInterrupt
    return selected


def choose_drums(explicit: bool | None) -> bool:
    """Resolve drums on/off from flag, prompt, or default-on."""
    if explicit is not None:
        return explicit
    if not sys.stdin.isatty():
        return True
    answer = questionary.confirm(
        "Add drums? (tempo rises with GPU load)",
        default=True,
        style=_DROPDOWN_STYLE,
    ).ask()
    if answer is None:
        raise KeyboardInterrupt
    return bool(answer)


def _status_line(
    sampler: GPUSampler, synth: DroneSynth, mapper: UsageMapper
) -> str:
    raw_usage = sampler.usage
    err = sampler.error
    # Feed in the raw sample; the status line shows what is heard.
    synth.set_usage(raw_usage, mapper.target_hz(raw_usage))
    heard = synth.current_usage
    _, note, hz = mapper.describe(heard, hz=synth.current_hz)
    status = f"[{synth.track_id}] GPU {heard:5.1f}% → {note} ({hz:6.1f} Hz)"
    if synth.drums_enabled:
        status += f"  drums {synth.drum_bpm:5.1f} BPM"
    if err:
        status += f"  [{err}]"
    return status


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not 0.0 < args.volume <= 1.0:
        print("error: --volume must be in (0, 1]", file=sys.stderr)
        return 2
    if not 0.0 <= args.drum_level <= 1.0:
        print("error: --drum-level must be in [0, 1]", file=sys.stderr)
        return 2
    if args.interval < 100:
        print("error: --interval must be >= 100 ms", file=sys.stderr)
        return 2
    if args.gpu is not None:
        args.gpu = args.gpu.strip()
        if not args.gpu:
            print("error: --gpu must be a non-empty GPU identifier", file=sys.stderr)
            return 2
    if not math.isfinite(args.octaves) or args.octaves <= 0:
        print("error: --octaves must be finite and > 0", file=sys.stderr)
        return 2
    if not math.isfinite(args.glide) or args.glide < 0:
        print("error: --glide must be finite and >= 0 ms", file=sys.stderr)
        return 2
    if not math.isfinite(args.smooth) or args.smooth < 0:
        print("error: --smooth must be finite and >= 0 ms", file=sys.stderr)
        return 2

    try:
        root_midi = parse_note(args.root)
        if args.track is not None:
            resolve_track(args.track)
        try:
            mapper = UsageMapper(root_midi=root_midi, octaves=args.octaves)
        except OverflowError:
            raise ValueError("--octaves exceeds the supported frequency range") from None
        sampler = GPUSampler(
            interval_ms=args.interval, backend=args.backend, gpu=args.gpu
        )
        track_id = choose_track(args.track)
        drums_on = choose_drums(args.drums)
    except GPUSampleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130

    preset = TRACK_BY_ID[track_id]
    synth = DroneSynth(
        volume=args.volume,
        glide_ms=args.glide,
        smooth_ms=args.smooth,
        scale=mapper.freqs,
        track=track_id,
        drums=drums_on,
        drum_level=args.drum_level,
    )

    print(f"Track: {preset.label} ({preset.id})")
    print(f"Drums: {'on' if drums_on else 'off'}")
    print(f"watt-a-beat: sampling {sampler.backend_description}…")
    previous_width = 0

    def update_status() -> None:
        nonlocal previous_width
        line = _status_line(sampler, synth, mapper)
        print("\r" + line.ljust(previous_width), end="", flush=True)
        previous_width = len(line)

    running = False
    try:
        try:
            sampler.start()
        except GPUSampleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        # PortAudio can invoke the first callback inside start().
        initial_usage = sampler.usage
        synth.set_usage(initial_usage, mapper.target_hz(initial_usage))
        try:
            synth.start()
        except Exception as exc:  # noqa: BLE001
            print(f"error: could not open audio device: {exc}", file=sys.stderr)
            return 1

        running = True
        if args.gui:
            print("Humming — close the widget or press Ctrl+C to stop.")
            try:
                run_gui(
                    synth=synth,
                    mapper=mapper,
                    sampler=sampler,
                    on_tick=update_status,
                )
            except RuntimeError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            print("\nStopping…")
        else:
            print("Humming — Ctrl+C to stop.")
            while True:
                update_status()
                time.sleep(0.1)
    except KeyboardInterrupt:
        if not running:
            print("\nCancelled.", file=sys.stderr)
            return 130
        print("\nStopping…")
    finally:
        try:
            synth.stop()
        finally:
            sampler.stop()

    return 0


def entry() -> None:
    """Console-script entry that preserves process exit codes."""
    raise SystemExit(main())


if __name__ == "__main__":
    entry()
