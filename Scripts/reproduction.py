"""Create or verify the fixed local reviewer package. Never upload files."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import sys
from typing import Never

from Scripts.help_reproduction import ENTRY, standalone
from utils import provenance_options

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "~/.local/state/ddos-detector/reviewer-v1.zip"
CREATE = "reproduction-package"
VERIFY = "reproduction-verify"


class Parser(argparse.ArgumentParser):
    """Keep untrusted values out of diagnostics."""

    def format_help(self) -> str:
        """Render reviewed notes for the current native declarations before any worker starts."""
        return standalone(self) + "\n"

    def error(self, message: str) -> Never:
        """Discard argument text, including unknown flags."""
        super().error("Invalid reviewer arguments. See --help.")


def build_parser(prog: str | None = None) -> Parser:
    """Create a fresh parser with an optional stable invocation for offline verification."""
    parser = Parser(prog=prog, description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=(CREATE, VERIFY))
    parser.add_argument("--config", action="append", help="Select a YAML profile instead of config.yaml")
    parser.add_argument("--reproduction-archive", action="append", help=f"Reviewer ZIP (default {DEFAULT})")
    parser.add_argument(
        "--reproduction-extract", action="append", help="New directory for verified files (default none)"
    )
    provenance_options.add_arguments(parser)
    return parser


def location(value: object) -> Path:
    """Resolve a private local path without following links for I/O."""
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError("Invalid location")
    path = Path(value).expanduser().absolute()
    if (
        ".." in path.parts
        or not path.name
        or path.resolve().is_relative_to(ROOT)
        or ROOT.is_relative_to(path.resolve())
    ):
        raise ValueError("Keep reviewer artifacts outside the checkout")
    return path


def options(argv: list[str]) -> tuple[str, Path, Path | None, provenance_options.Settings]:
    """Use explicit CLI selections over the chosen YAML profile and built-ins."""
    parser = build_parser()
    args = parser.parse_args(argv)
    import yaml

    from utils.demo_profile import ProfileLoader

    for values in (args.config, args.reproduction_archive, args.reproduction_extract):
        if values and len(set(values)) > 1:
            parser.error("Conflicting options")
    path = Path(args.config[0]) if args.config else ROOT / "config.yaml"
    text = path.read_text(encoding="utf8") if args.config or path.exists() else "{}"
    config = yaml.load(text, Loader=ProfileLoader)
    if config is None:
        config = {}
    if not isinstance(config, dict) or any(str(k).startswith("reproduction") and k != "reproduction" for k in config):
        raise ValueError("Invalid configuration")
    section = config.get("reproduction", {})
    if not isinstance(section, dict) or section.keys() - {"archive", "extract"}:
        raise ValueError("Invalid reproduction settings")
    archive = location((args.reproduction_archive or [section.get("archive", DEFAULT)])[0])
    if archive.suffix != ".zip":
        raise ValueError("Expected ZIP file")
    if args.action == CREATE and args.reproduction_extract:
        parser.error("Extraction requires verification")
    target = (args.reproduction_extract or [section.get("extract")])[0] if args.action == VERIFY else None
    folder = location(target) if target is not None else None
    settings = provenance_options.resolve(config, args)
    paths = [archive]
    if folder:
        paths.append(folder)
    if settings.enabled:
        paths.append(location(str(settings.directory)))
    for i, left in enumerate(paths):
        for right in paths[i + 1 :]:
            if left.resolve().is_relative_to(right.resolve()) or right.resolve().is_relative_to(left.resolve()):
                raise ValueError("Keep archive, extraction and provenance separate")
    return args.action, archive, folder, settings


def run(argv: list[str]) -> dict:
    """Accept only byte-exact metadata and content, including nested members and checksums."""
    action, archive, folder, settings = options(argv)
    from utils import reviewer
    from utils.provenance import Attempt

    attempt = Attempt(settings.directory, action, Path(__file__), argv, {}) if settings.enabled else None
    try:
        files = reviewer.payload(ROOT)
        expected = reviewer.zip_bytes(files)
        digest = sha256(expected).hexdigest()
        if attempt:
            attempt.observe(ROOT / "Scripts/reviewer.sha256", "input")
        if action == CREATE:
            reviewer.publish(archive, expected)
        if reviewer.read(archive) != expected:
            raise ValueError(reviewer.BLOCKED)
        if folder:
            reviewer.extract(folder, files)
        result = dict(
            status="verified",
            commit=reviewer.REVISION,
            sha256=digest,
            members=len(files),
            extracted=bool(folder),
            publication="manual review required",
        )
        if attempt:
            attempt.add(role="output" if action == CREATE else "input", sha256=digest, size=len(expected))
            if action == VERIFY:
                receipt = json.dumps(result, sort_keys=True).encode()
                attempt.add(role="output", sha256=sha256(receipt).hexdigest(), size=len(receipt))
            attempt.outcome = "completed"
        return result
    finally:
        if attempt:
            attempt.finish()


if __name__ == "__main__":
    try:
        argv = [*sys.argv[1:], *shlex.split(os.environ.get("ARGS", ""))]
    except ValueError:
        sys.exit("Check argument quoting. See --help.")
    if any(word.startswith(("-h", "--help")) for word in argv):
        build_parser(ENTRY).parse_args(argv)
    import yaml

    from utils import reviewer

    try:
        print(json.dumps(run(argv), sort_keys=True))
    except (ValueError, OSError, RuntimeError, yaml.YAMLError):
        sys.exit("Check configuration, source pins and new destinations. " + reviewer.BLOCKED)
