"""Trace generated documentation and packaged sources without producing either artifact."""

import ast
from collections.abc import Mapping
from hashlib import sha256
import json
import re

from Scripts.make_rules import REVIEWER

_RESULT = "examples/demo-analysis/Stacking/Cache_Results/Cache-Probe_Results_Run_1.csv"
_VIEWER = "docs/architecture/experimental-path/index.html"
_DIAGRAM = "docs/architecture/experimental-path/experimental-path.architecture.json"


def _viewer(files: Mapping[str, bytes]) -> None:
    """Check the declared output and source revision against the viewer's embedded evidence."""
    try:
        meta = json.loads(files[_DIAGRAM])["meta"]
        (payload,) = re.findall(
            rb'<script id="archify-source-evidence-data" type="application/json">(.+?)</script>', files[_VIEWER], re.S
        )
        repository = json.loads(payload)["repository"]
        if meta["output"] == _VIEWER and all(
            repository[key] and meta["repository"][key] == repository[key] for key in ("url", "revision")
        ):
            return
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{_VIEWER}: invalid source evidence for {_DIAGRAM}") from error
    raise ValueError(f"{_VIEWER}: inconsistent source evidence for {_DIAGRAM}")


def generated_sources(files: Mapping[str, bytes]) -> dict[str, str]:
    """Map generated source copies to their maintained originals without counting them twice.

    Validate reviewer inventory and guide bytes against the generator's literal
    pins. The demo CSV is packaged inside results.zip. Package metadata and
    configuration contain no callable source.
    """
    # Reconcile the complete output and packaging logic after regeneration or payload changes.
    for path, expected in (
        (_VIEWER, "fbb81263abcd3ff54928f25a4e93c258f0670c6c831527af464d021e0531b75e"),
        ("utils/reviewer.py", "8c79902f2880c0798d466f37646febd9142c2d2dadbee4bec93cea50fae6f677"),
    ):
        if path not in files or sha256(files[path]).hexdigest() != expected:
            raise ValueError(f"{path}: missing or changed generated source evidence")
    _viewer(files)
    origins = {_VIEWER: _DIAGRAM, "reviewer/Makefile": REVIEWER, "reviewer/README.md": "Scripts/reviewer.md"}
    generator = "utils/reviewer.py"
    pins = "Scripts/reviewer.sha256"
    try:
        tree = ast.parse(files[generator], filename=generator)
        for key, path in (("INVENTORY", pins), ("GUIDE", "Scripts/reviewer.md")):
            (digest,) = [
                ast.literal_eval(node.value)
                for node in tree.body
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == key
            ]
            if sha256(files[path]).hexdigest() != digest:
                raise ValueError(f"{generator}: stale {path}")
        for row in files[pins].decode("ascii").splitlines():
            digest, path = row.split("  ")
            output = "reviewer/results.zip" if path == _RESULT else f"reviewer/{path}"
            if output in origins or sha256(files[path]).hexdigest() != digest:
                raise ValueError(f"{pins}: duplicate or stale source {path}")
            origins[output] = path
    except KeyError as error:
        raise ValueError(f"{generator}: missing source {error}") from error
    return origins
