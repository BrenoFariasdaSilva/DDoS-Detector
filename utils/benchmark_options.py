"""Strict CLI and YAML controls for bounded local benchmark runs."""

import argparse
from itertools import combinations
from dataclasses import dataclass
from pathlib import Path
import re

from utils import provenance_options
from utils.wgangp_benchmark_resources import available_cpu_budget

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("local", "pipeline", "scaling", "installation", "complete")
LIMITS = {
    "warmups": (0, 3, 0, "discarded rounds"),
    "repetitions": (1, 10, 3, "measured rounds"),
    "seconds": (1, 7200, 900, "wall seconds, checked at stage boundaries"),
    "sample_ms": (10, 1000, 50, "RSS sample interval in milliseconds"),
    "trees": (1, 128, 16, "forest estimator budget"),
}


@dataclass(frozen=True)
class Plan:
    """All effective settings for a single private run."""

    profile: str
    output: Path
    assets: Path | None
    sizes: tuple[int, ...]
    workers: tuple[int, ...]
    warmups: int
    repetitions: int
    seconds: int
    sample_ms: int
    trees: int
    provenance: provenance_options.Settings


def grid(value: object, key: str, low: int, high: int) -> tuple[int, ...]:
    """Accept short ordered integer lists without duplicates."""
    if (
        not isinstance(value, list)
        or not 1 <= len(value) <= 6
        or any(type(n) is not int or not low <= n <= high for n in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"Expected 1–6 distinct {key} values in {low}–{high}")
    return tuple(value)


def integers(text: str) -> list[int]:
    """Parse the comma-separated CLI form, leaving YAML types strict."""
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", text):
        raise argparse.ArgumentTypeError("Use comma-separated integers")
    return list(map(int, text.split(",")))


class BenchmarkParser(argparse.ArgumentParser):
    """Keep native option handling and supply the reviewed long form for the help action."""

    def format_help(self) -> str:
        """Render the actual declarations without reading a profile or probing the machine."""
        from Scripts.help_benchmark import standalone

        return standalone(self) + "\n"


def build_parser(prog: str | None = None) -> BenchmarkParser:
    """Declare all grids and bounds without querying resources, reading profiles or loading workers."""
    parser = BenchmarkParser(prog=prog, description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, action="append", help="YAML file instead of config.yaml")
    parser.add_argument("--demo-assets", action="append", help="Prepared offline installation assets")
    parser.add_argument(
        "--benchmark-profile", dest="profile", choices=PROFILES, action="append", help="Stages (local by default)"
    )
    parser.add_argument("--benchmark-output", dest="output", action="append", help="Private parent outside checkout")
    parser.add_argument(
        "--benchmark-sizes",
        dest="sizes",
        action="append",
        type=integers,
        help="Rows per scaling run (128–50000, default 512,2048)",
    )
    parser.add_argument(
        "--benchmark-workers",
        dest="workers",
        action="append",
        type=integers,
        help="CPU workers per run (1–8, include 1, default 1)",
    )
    for key, (low, high, default, unit) in LIMITS.items():
        parser.add_argument(
            "--benchmark-" + key.replace("_", "-"),
            type=int,
            action="append",
            dest=key,
            help=f"{unit} ({low}–{high}, default {default})",
        )
    provenance_options.add_arguments(parser)
    return parser


def options(argv: list[str]) -> Plan:
    """Use CLI over a single selected YAML profile over portable defaults."""
    args = build_parser().parse_args(argv)
    import yaml

    from Scripts.demo_assets import directory
    from Scripts.demo_setup import settings
    from utils.demo_profile import ProfileLoader

    def one(key, default):
        """Return the first explicit value, reject conflicting repeats and otherwise use the fallback."""
        values = getattr(args, key)
        if values and any(v != values[0] for v in values):
            raise ValueError(f"Conflicting {key} arguments")
        return values[0] if values else default

    path = one("config", ROOT / "config.yaml")
    text = path.read_text(encoding="utf8") if args.config or path.exists() else "{}"
    config = yaml.load(text, Loader=ProfileLoader)
    if config is None:
        config = {}
    if not isinstance(config, dict) or any(str(k).startswith("benchmark") and k != "benchmark" for k in config):
        raise ValueError("Expected a YAML mapping with a benchmark section")
    fields = config.get("benchmark", {})
    if not isinstance(fields, dict) or fields.keys() - {"profile", "output", "sizes", "workers", *LIMITS}:
        raise ValueError("Unknown benchmark settings")

    def resolve(key, default):
        """Prefer explicit arguments over benchmark YAML, retaining zero and empty values for validation."""
        return one(key, fields.get(key, default))

    profile = resolve("profile", "local")
    if profile not in PROFILES:
        raise ValueError("Unknown benchmark profile")
    setup = settings(text)
    assets = None
    if profile in ("installation", "complete"):
        assets = directory(one("demo_assets", setup.get("assets")), ROOT)
        if not assets.is_dir():
            raise ValueError("Run make demo-assets before installation benchmarks")
    elif args.demo_assets:
        raise ValueError("Use --demo-assets with installation or complete")
    sizes = grid(resolve("sizes", [512, 2048]), "sizes", 128, 50000)
    workers = grid(resolve("workers", [1]), "workers", 1, 8)
    if 1 not in workers or max(workers) > available_cpu_budget():
        raise ValueError("Include one worker and respect the local CPU budget")
    limits = {}
    for key, (low, high, default, _) in LIMITS.items():
        value = resolve(key, default)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"benchmark.{key} must be an integer in {low}–{high}")
        limits[key] = value
    output = resolve("output", "~/.local/state/ddos-detector/benchmarks")
    if not isinstance(output, str) or not output.strip() or not output.isprintable():
        raise ValueError("Expected a private benchmark output path")
    root = Path(output).expanduser().absolute()
    if root == Path("/") or ".." in root.parts or root.resolve().is_relative_to(ROOT):
        raise ValueError("Keep benchmark outputs outside the checkout")
    provenance = provenance_options.resolve(config, args)
    if provenance.policy == "strict" and profile in ("local", "pipeline", "complete"):
        raise ValueError("Strict replay requires original manifests unavailable for the synthetic analysis fixture")
    paths = [root.resolve()]
    if assets:
        paths.append(assets.resolve())
    if provenance.enabled:
        path = provenance.directory
        if path.resolve().is_relative_to(ROOT) or ".." in path.parts or path.resolve() == Path("/"):
            raise ValueError("Keep benchmark provenance outside the checkout")
        paths.append(path.resolve())
    for left, right in combinations(paths, 2):
        if left.is_relative_to(right) or right.is_relative_to(left):
            raise ValueError("Separate benchmark outputs, provenance and assets")
    return Plan(profile, root, assets, sizes, workers, provenance=provenance, **limits)
