"""Parity tests keeping docs/index.html and docs/favicon.svg aligned with watt_a_beat."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from watt_a_beat.audio import _PENTATONIC_INTERVALS, DroneSynth, UsageMapper
from watt_a_beat.cli import build_parser
from watt_a_beat.drums import _KICK_BUSY, _KICK_IDLE, _SNARE, DrumMachine
from watt_a_beat.tracks import DEFAULT_TRACK, TRACKS

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "docs" / "index.html"
FAVICON_SVG = ROOT / "docs" / "favicon.svg"


def _html() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


def test_favicon_is_valid_svg() -> None:
    root = ET.parse(FAVICON_SVG).getroot()
    assert root.tag.endswith("svg")
    assert root.attrib.get("viewBox")
    title = root.find("{http://www.w3.org/2000/svg}title")
    assert title is not None and title.text == "watt-a-beat"


def test_tracks_match_registry() -> None:
    html = _html()
    expected_ids = [t.id for t in TRACKS]

    # Radio controls in the Audition widget
    radio_ids = re.findall(r'<input type="radio" name="track" value="([^"]+)"', html)
    assert radio_ids == expected_ids

    checked = re.findall(
        r'<input type="radio" name="track" value="([^"]+)"[^>]*\bchecked\b', html
    )
    assert checked == [DEFAULT_TRACK]

    # Showcase list items (id, label, description)
    presets = re.findall(
        r'<svg data-wave="([^"]+)"[^>]*></svg><code>([^<]+)</code>'
        r"<div><strong>([^<]+)</strong><p>([^<]+)</p></div>",
        html,
    )
    assert presets == [(t.id, t.id, t.label, t.description) for t in TRACKS]

    # JS TRACKS object keys
    tracks_block = re.search(r"const TRACKS = \{(.+?)\};", html, re.DOTALL)
    assert tracks_block is not None
    js_keys = re.findall(r"^\s*([a-z]+)\s*:", tracks_block.group(1), re.MULTILINE)
    assert js_keys == expected_ids


def test_cli_options_table_matches_parser() -> None:
    html = _html()
    tbody = re.search(r"<tbody>(.+?)</tbody>", html, re.DOTALL)
    assert tbody is not None
    rows = re.findall(
        r"<tr><td>(.*?)</td><td>(.*?)</td><td>(.*?)</td></tr>", tbody.group(1)
    )

    doc_flags: dict[str, str] = {}
    for flag_cell, default_cell, _meaning in rows:
        flags = re.findall(r"--[a-z0-9-]+", flag_cell)
        assert flags, f"no flag parsed from row: {flag_cell!r}"
        clean_default = re.sub(r"<[^>]+>", "", default_cell).strip()
        for flag in flags:
            doc_flags[flag] = clean_default

    parser = build_parser()
    parser_flags: set[str] = set()
    defaults_by_flag: dict[str, object] = {}
    for action in parser._actions:
        if action.dest == "help":
            continue
        for opt in action.option_strings:
            parser_flags.add(opt)
            defaults_by_flag[opt] = action.default

    assert set(doc_flags) == parser_flags

    # Verify concrete default values shown in the table match parser defaults
    for flag in ("--interval", "--root", "--octaves", "--volume", "--glide", "--smooth", "--drum-level"):
        expected = defaults_by_flag[flag]
        actual = doc_flags[flag]
        if isinstance(expected, float):
            assert float(actual) == expected, f"{flag}: {actual!r} != {expected!r}"
        else:
            assert actual == str(expected), f"{flag}: {actual!r} != {expected!r}"


def test_web_audio_synth_constants_match_python_defaults() -> None:
    html = _html()
    synth = DroneSynth()
    mapper = UsageMapper()
    drums = DrumMachine()

    consts = dict(
        re.findall(
            r"\b(SMOOTH|GLIDE|VOLUME|FLOOR|DRUM_LEVEL)\s*=\s*([0-9.]+)", html
        )
    )
    assert float(consts["SMOOTH"]) == synth.smooth_ms / 1000.0
    assert float(consts["GLIDE"]) == synth.glide_ms / 1000.0
    assert float(consts["VOLUME"]) == synth.volume
    assert float(consts["FLOOR"]) == synth.volume_floor
    assert float(consts["DRUM_LEVEL"]) == synth.drum_level

    # Scale definition: root MIDI, 2-octave span, minor pentatonic intervals
    intervals_str = ", ".join(str(i) for i in _PENTATONIC_INTERVALS)
    assert f"const midi = {mapper.root_midi} + 12 * Math.floor(d / 5) + [{intervals_str}][d % 5];" in html
    assert f"if (midi > {mapper.root_midi} + {int(12 * mapper.octaves)}) break;" in html

    # Drum 16-step patterns and BPM range
    def bits(pat: tuple[int, ...]) -> str:
        return "".join(str(b) for b in pat)

    assert f"KICK_IDLE = '{bits(_KICK_IDLE)}'" in html
    assert f"KICK_BUSY = '{bits(_KICK_BUSY)}'" in html
    assert f"SNARE = '{bits(_SNARE)}'" in html
    assert f"{int(drums.bpm_min)} + ({int(drums.bpm_max)} - {int(drums.bpm_min)}) * u" in html
