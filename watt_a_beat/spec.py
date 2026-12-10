"""Load the defaults shared by the CLI and the web demo."""

import json
from importlib.resources import files

SPEC = json.loads(files("watt_a_beat").joinpath("spec.json").read_text(encoding="utf-8"))
