"""Parity tests keeping docs/index.html and docs/favicon.svg aligned with watt_a_beat."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from watt_a_beat.cli import build_parser
from watt_a_beat.tracks import DEFAULT_TRACK, TRACKS

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "docs" / "index.html"
FAVICON_SVG = ROOT / "docs" / "favicon.svg"
WIDGET_PNG = ROOT / "docs" / "winamp-widget.png"


def _html() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


def test_favicon_is_valid_svg() -> None:
    root = ET.parse(FAVICON_SVG).getroot()
    assert root.tag.endswith("svg")
    assert root.attrib.get("viewBox")
    title = root.find("{http://www.w3.org/2000/svg}title")
    assert title is not None and title.text == "watt-a-beat"


def test_widget_screenshot_exists_and_is_referenced() -> None:
    assert WIDGET_PNG.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/winamp-widget.png" in readme
    assert 'id="winamp-deck"' in _html()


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


def test_embedded_spec_matches_package_spec() -> None:
    script = re.search(
        r'<script type="application/json" id="watt-a-beat-spec">(.*?)</script>',
        _html(),
        re.DOTALL,
    )
    assert script is not None
    package_spec = (ROOT / "watt_a_beat" / "spec.json").read_text(encoding="utf-8")
    assert json.loads(script.group(1)) == json.loads(package_spec)
