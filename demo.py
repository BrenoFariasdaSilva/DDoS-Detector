"""Run or replay the isolated CPU classification control from Make."""

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import sys
from uuid import uuid4

import yaml

from utils import provenance_options, provenance_store as store
from utils.demo_control import Control, FEATURES, PROFILES, SEED, verify_cache
from utils.provenance import Attempt, _ordered


class ProfileLoader(yaml.SafeLoader):
    """Reject ambiguous duplicate YAML keys before applying any defaults."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("Duplicate YAML key in demo configuration")
        return mapping


def options(argv: list[str]) -> tuple[str, Path, bool, provenance_options.Settings]:
    """Read only the selected YAML, resolving explicit values before profile defaults."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, action="append", help="Select YAML instead of config.yaml")
    parser.add_argument("--demo-profile", choices=PROFILES, action="append", help="tiny (64 rows) or small (128)")
    parser.add_argument("--demo-output", action="append", help="Private parent directory outside the checkout")
    fresh = parser.add_mutually_exclusive_group()
    fresh.add_argument("--fresh", action="store_true", default=None, help="Create a new run without deleting evidence")
    fresh.add_argument(
        "--resume", action="store_false", dest="fresh", default=None, help="Reuse verified work (default)"
    )
    provenance_options.add_arguments(parser)
    args = parser.parse_args(argv)
    for values in (args.config, args.demo_profile, args.demo_output):
        if values and len(set(values)) > 1:
            parser.error("Conflicting repeated demo arguments")
    path = args.config[0] if args.config else Path("config.yaml")
    config = {}
    if args.config or path.exists():
        config = yaml.load(path.read_text(encoding="utf8"), Loader=ProfileLoader)
        if config is None:
            config = {}
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    demo = config.get("demo", {})
    if not isinstance(demo, dict) or demo.keys() - {"profile", "output", "fresh"}:
        raise ValueError("Expected demo.profile, demo.output and demo.fresh")
    profile = args.demo_profile[0] if args.demo_profile else demo.get("profile", "tiny")
    output = args.demo_output[0] if args.demo_output else demo.get("output", "~/.local/state/ddos-detector/demo")
    new = args.fresh if args.fresh is not None else demo.get("fresh", False)
    if not isinstance(profile, str) or profile not in PROFILES or type(new) is not bool:
        raise ValueError("Expected tiny or small and a boolean demo.fresh")
    if not isinstance(output, str) or not output.strip() or "\0" in output:
        raise ValueError("Expected a demo output directory")
    root = Path(output).expanduser().absolute()
    settings = provenance_options.resolve(config, args)
    if ".." in root.parts or root.resolve().is_relative_to(Path(__file__).resolve().parent) or root == Path("/"):
        raise ValueError("Use a dedicated demo output directory outside the checkout")
    if settings.enabled:
        evidence = settings.directory.resolve()
        if evidence.is_relative_to(root.resolve()) or root.resolve().is_relative_to(evidence):
            raise ValueError("Keep provenance and demo output separate")
    return profile, root, new, settings


def read(directory: int, name: str) -> bytes | None:
    """Read bounded ordinary files only, through the locked directory."""
    try:
        return b"".join(store._stream(directory, name, bounded=True))
    except FileNotFoundError:
        return None


def ensure(directory: int, name: str, data: bytes) -> None:
    """Publish a missing artifact atomically. Never replace a previous result."""
    if read(directory, name) is None:
        temp = ".pending-" + uuid4().hex
        fd = os.open(temp, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            os.link(temp, name, src_dir_fd=directory, dst_dir_fd=directory)
            os.fsync(directory)
        finally:
            os.unlink(temp, dir_fd=directory)
    if read(directory, name) != data:
        raise ValueError(f"Conflicting {name}. Preserve this directory and use --fresh")


def observe(attempt: Attempt, path: Path, role: str, data: bytes) -> None:
    """Require evidence about the actual validated bytes, including after a rename."""
    attempt.observe(path, role)
    if attempt.events[-1].get("sha256") != sha256(data).hexdigest():
        raise ValueError("Demo evidence changed during capture")


def experiment(control: Control, folder: Path, directory: int, attempt: Attempt | None) -> dict:
    """Use predictions as the recovery boundary, validating all exports before returning."""
    fixture = control.fixture()
    predictions = read(directory, "predictions.json")
    outputs = ("cache.csv", "cache.bak.csv", "report.json")
    if predictions is None and any(read(directory, name) is not None for name in outputs):
        raise ValueError("Existing results lack predictions. Preserve them and use --fresh")
    if predictions is not None and read(directory, "fixture.json") != fixture:
        raise ValueError("Missing or conflicting demo fixture")
    ensure(directory, "fixture.json", fixture)
    if attempt:
        observe(attempt, folder / "fixture.json", "input", fixture)
        attempt.add(role="features", **_ordered(FEATURES, indices=False))
        attempt.add(
            role="holdout",
            train=_ordered(control.train, indices=True),
            test=_ordered(control.test, indices=True),
            seed=SEED,
        )
    trained = predictions is None
    if predictions is None:
        predictions = control.fit_predict()
    scores = control.measure(predictions)
    exports = control.exports(scores)
    for name, data in exports.items():
        if read(directory, name) not in (None, data):
            raise ValueError(f"Conflicting {name}. Preserve evidence and use --fresh")
    expected = {"predictions.json": predictions, **exports}
    for name, data in expected.items():
        ensure(directory, name, data)
    for name, data in {"fixture.json": fixture, **expected}.items():
        actual = read(directory, name)
        if actual is None or actual != data:
            raise ValueError(f"Unstable demo artifact {name}")
        if name.endswith(".csv"):
            verify_cache(actual, name)
        if attempt and name != "fixture.json":
            observe(attempt, folder / name, "output", data)
    if not os.path.samestat(os.fstat(directory), folder.lstat()):
        raise ValueError("Demo directory replaced")
    if attempt:
        if not trained:
            attempt.hits = 1
            attempt.add(role="cache", state="cached", count=1)
        attempt.outcome = "completed" if trained else "cached"
    return dict(
        profile=control.name,
        directory=str(folder),
        train=len(control.train),
        test=len(control.test),
        fits=int(trained),
        pending=0,
        weighted_f1=scores["weighted_f1_score"],
        accuracy=scores["accuracy"],
    )


def run(argv: list[str]) -> dict:
    """Serialize each profile separately and record only this invocation's evidence."""
    profile, root, fresh, settings = options(argv)
    if fresh:
        root = root / uuid4().hex
    folder = root / f"v1-{profile}"
    with store._directory(folder, create=True) as directory:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = None
        if settings.enabled:
            attempt = Attempt(
                settings.directory, "demo", Path(__file__), argv, {"dataset": {"random_state": SEED, "test_size": 0.25}}
            )
        try:
            result = experiment(Control.create(profile), folder, directory, attempt)
        finally:
            if attempt:
                final = attempt.finish()
                if store.read(final)["state"] != attempt.outcome:
                    raise ValueError("Unverified demo manifest")
        if not os.path.samestat(os.fstat(directory), folder.lstat()):
            raise ValueError("Demo directory replaced")
        result["manifest"] = str(final) if attempt else None
        return result


if __name__ == "__main__":
    try:
        print(json.dumps(run([*sys.argv[1:], *shlex.split(os.environ.get("ARGS", ""))]), sort_keys=True))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        sys.exit(f"Demo failed: {exc}")
