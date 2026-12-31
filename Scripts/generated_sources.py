"""Trace generated documentation and packaged sources without producing either artifact."""

import ast
from collections.abc import Mapping
from hashlib import sha256
import json
import re

from Scripts import generated_pins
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


# Before the dedicated pin file, the two fingerprints were inline. These
# reviewed versions differ only in those two literals. Key by the complete
# checker bytes so a snapshot cannot authorize its own modified generator.
_EARLY_REVIEWER = "8c79902f2880c0798d466f37646febd9142c2d2dadbee4bec93cea50fae6f677"
_LATE_REVIEWER = "71db4fdaaa5730d67018e778bde62056b41009873a54f579d256c1a1f19594bc"
_SHARED_VIEWER = "6ed1c6de7e6381ae2221c2460ec2363f0ac9e6bd20214498986f7f394571eef1"
_INLINE = {
    "181ba1386e2853912b654ded5e733941271b92e9288be6586272319de646dd5d": (
        "fbb81263abcd3ff54928f25a4e93c258f0670c6c831527af464d021e0531b75e",
        _EARLY_REVIEWER,
    ),
    "dc6a960d1c69bc15319112347ae932c9e09d3bcf8ac825bf49c08e553398ecc2": (_SHARED_VIEWER, _EARLY_REVIEWER),
    "ade024b7e859f39bb501a1e89cd20efb5875da20564d7f83be0eabdab797bdbb": (_SHARED_VIEWER, _LATE_REVIEWER),
    "9480aa94b40c6c275c6327944773c41b9772131f4f6b647fa6318193d667e5e3": (
        "1ba59d5ffe2ce7bbd4708a0d7db4dbfc5bb605b64a4f2f81b01f73a25cdc5dbc",
        _LATE_REVIEWER,
    ),
    "4a46c7fd2bf4b980bfb0a6d35185c8553744a7b2867f1f44b6269c181848685d": (
        "7dfcfba4b770e814429d65f483c76dd7e63f38f4ab6b33fb815584b3661e384d",
        _LATE_REVIEWER,
    ),
}
_CURRENT_DIGEST = "38c01cd59d0fda4ad30b40be8cfcfd8ca0d43f98e32c575cd13a492f06ab8a34"
# Before changing generated_pins.py, retain its reviewed digest and literal
# pair here. Never derive accepted fingerprints from the supplied artifacts.
_STANDALONE = {
    "38c01cd59d0fda4ad30b40be8cfcfd8ca0d43f98e32c575cd13a492f06ab8a34": (
        "7dfcfba4b770e814429d65f483c76dd7e63f38f4ab6b33fb815584b3661e384d",
        _LATE_REVIEWER,
    ),
}


def _checkout_pins(files: Mapping[str, bytes]) -> tuple[str, str]:
    """Require the checkout pin bytes and imported values to match the current reviewed pair.

    Raise ValueError for a missing module, a stale import or an unreviewed
    regeneration. Historical fingerprints never authorize a checkout.
    """
    module = "Scripts/generated_pins.py"
    expected = _STANDALONE.get(_CURRENT_DIGEST)
    if sha256(files.get(module, b"")).hexdigest() != _CURRENT_DIGEST or expected != (
        generated_pins.VIEWER,
        generated_pins.REVIEWER,
    ):
        raise ValueError(f"{module}: missing or changed checkout evidence")
    return expected


def _revision_pins(files: Mapping[str, bytes]) -> tuple[str, str]:
    """Return reviewed viewer and generator hashes for the supplied Git blobs.

    Compare the pin module as data with a reviewed digest. Raise ValueError on missing, unknown or competing
    evidence. Never load Python from the selected revision.
    """
    checker = "Scripts/generated_sources.py"
    module = "Scripts/generated_pins.py"
    if not files.get(checker):
        raise ValueError(f"{checker}: missing evidence checker")
    inline = _INLINE.get(sha256(files[checker]).hexdigest())
    if inline is not None:
        if module in files:
            raise ValueError(f"{module}: duplicate inline and standalone evidence")
        return inline
    if module not in files:
        raise ValueError(f"{module}: missing generated source evidence")
    try:
        tree = ast.parse(files[checker], filename=checker)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"{checker}: malformed evidence checker") from error
    if not any(
        isinstance(node, ast.ImportFrom)
        and not node.level
        and node.module == "Scripts"
        and any(name.name == "generated_pins" and not name.asname for name in node.names)
        for node in tree.body
    ):
        raise ValueError(f"{checker}: missing standalone evidence import")
    source = files[module]
    try:
        return _STANDALONE[sha256(source).hexdigest()]
    except KeyError as error:
        raise ValueError(f"{module}: unreviewed generated source evidence") from error


def generated_sources(files: Mapping[str, bytes], *, revision: bool = False) -> dict[str, str]:
    """Map generated source copies to their maintained originals without counting them twice.

    Validate reviewer inventory and guide bytes against the generator's literal
    pins. The demo CSV is packaged inside results.zip. Package metadata and
    configuration contain no callable source. Set revision only for a complete
    Git snapshot. The default always enforces checkout fingerprints. Missing
    or inconsistent evidence raises ValueError.
    """
    viewer, reviewer = _revision_pins(files) if revision else _checkout_pins(files)
    for path, expected in ((_VIEWER, viewer), ("utils/reviewer.py", reviewer)):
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
