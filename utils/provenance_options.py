"""Provenance controls shared by producers and artifact consumers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

_POLICIES = ("compatibility", "strict")


@dataclass(frozen=True)
class Settings:
    """Validated operational settings, separate from scientific parameters."""

    enabled: bool
    directory: Path
    policy: str


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Leave absent CLI fields out of producer namespaces and checkpoints."""
    group = parser.add_argument_group("provenance", argument_default=argparse.SUPPRESS)
    switch = group.add_mutually_exclusive_group()
    switch.add_argument(
        "--enable-provenance", action="store_true", dest="provenance_enabled", help="Record provenance (default)"
    )
    switch.add_argument(
        "--disable-provenance",
        action="store_false",
        dest="provenance_enabled",
        help="Skip optional provenance recording",
    )
    add_consumer_arguments(group)


def add_consumer_arguments(group: argparse._ActionsContainer) -> None:
    """Register only settings that affect reading existing evidence."""
    group.add_argument("--provenance-dir", default=argparse.SUPPRESS, help="Directory for local provenance records")
    group.add_argument(
        "--provenance-policy",
        choices=_POLICIES,
        default=argparse.SUPPRESS,
        help="Artifact consumer policy (default compatibility)",
    )


def resolve(config: dict, args: argparse.Namespace) -> Settings:
    """Resolve explicit CLI options ahead of YAML, then built-in defaults."""
    section = config.get("provenance", {})
    if not isinstance(section, dict):
        raise ValueError("provenance must be a mapping")
    if section.keys() - {"enabled", "directory", "policy"}:
        raise ValueError("Unknown provenance setting. Expected enabled, directory or policy")
    enabled = getattr(args, "provenance_enabled", section.get("enabled", True))
    directory = getattr(args, "provenance_dir", section.get("directory"))
    policy = getattr(args, "provenance_policy", section.get("policy", "compatibility"))
    if not isinstance(enabled, bool):
        raise ValueError("provenance.enabled must be a boolean")
    if directory is None:
        directory = "~/.local/state/ddos-detector/provenance"
    if not isinstance(directory, str) or not directory.strip() or "\x00" in directory:
        raise ValueError("provenance.directory must be a nonempty path or null")
    if policy not in _POLICIES:
        raise ValueError("provenance.policy must be compatibility or strict")
    return Settings(enabled, Path(directory).expanduser() if enabled else Path(directory), policy)


def _config_path(script_path: str, script_name: str, explicit: str | None) -> Path:
    """Mirror producer discovery without importing ML modules or loading .env secrets."""
    if explicit:
        path = Path(explicit.strip() if script_name == "hyperparameters_optimization" else explicit)
        if script_name == "extra_trees":
            return path.expanduser()
        if script_name == "wgangp" and not path.exists():
            return Path("config.yaml.example")
        return path

    base = Path(script_path).parent if script_name in {"stacking", "pca", "rfe"} else Path.cwd()
    path = base / "config.yaml"
    if not path.exists():
        if script_name in {"pca", "rfe", "extra_trees", "wgangp"}:
            return base / "config.yaml.example"
        if script_name == "genetic_algorithm":
            return base / "config.yml"
    return path


def load_settings(script_path: str, script_name: str, argv: list[str]) -> tuple[Settings, dict]:
    """Return operational settings and the selected raw YAML mapping for local use."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config")
    add_arguments(parser)
    args, _ = parser.parse_known_args(argv)
    path = _config_path(script_path, script_name, args.config)
    config = {}
    if path.is_file() and (script_name != "genetic_algorithm" or path.suffix in {".yaml", ".yml"}):
        import yaml  # Keep early CLI help independent of optional runtime imports.

        with path.open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
        if value is not None:
            if not isinstance(value, dict):
                raise ValueError("Configuration file must contain a YAML mapping")
            config = value
    return resolve(config, args), config
