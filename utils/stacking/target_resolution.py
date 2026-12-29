"""Resolve a classification target before selecting or filtering predictors."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from utils.label_detection import DEFAULT_LABEL_CANDIDATES


class TargetColumn(argparse.Action):
    """Allow identical repeats but reject conflicting target selections."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) not in (None, values):
            raise argparse.ArgumentError(self, "conflicting --target-column values")
        setattr(namespace, self.dest, values)


@dataclass(frozen=True)
class Target:
    """Record the actual column and how it was identified."""

    column: Any
    method: str


def validate_header(path: str, separator: str) -> None:
    """Catch duplicate source names before pandas can silently number them."""
    import csv

    with open(path, encoding="utf-8-sig", newline="") as stream:
        header = next(
            (row for row in csv.reader(stream, delimiter=separator) if len(row) > 1 or (row and row[0].strip())), []
        )
    names = [name.strip() for name in header]
    if len(set(names)) != len(names):
        raise ValueError("Classification requires unique column names before CSV parsing")


def configure_target(config: dict, args: Any) -> None:
    """Apply an explicit CLI name over the selected YAML without changing legacy defaults."""
    dataset = config.setdefault("dataset", {})
    for key in dataset:
        if str(key).startswith(("target_col", "target-col")) and key != "target_column":
            raise ValueError(f"Unknown dataset option {key!r}. Use dataset.target_column")
    cli = getattr(args, "target_column", None)
    name = cli if cli is not None else dataset.get("target_column")
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("dataset.target_column must be a nonempty column name or null")
        # Resume keys omit the target. Scope the entire output root before discovery.
        settings = config.setdefault("stacking", {})
        directory = Path(settings.get("results_dir", "Stacking"))
        namespace = "Target-v1-" + sha256(name.encode()).hexdigest()[:24]
        if directory.name != namespace:
            settings["results_dir"] = str(directory / namespace)
        dataset["target_column"] = name
        dataset["_target_source"] = "CLI" if cli is not None else "YAML"


def resolve_target(frame: Any, config: dict) -> Target:
    """Reject conflicts with the historical last-column contract before training."""
    columns = frame.columns
    if not len(columns) or not columns.is_unique:
        raise ValueError("Classification requires a target and unique column names")
    dataset = config.get("dataset", {})
    name = dataset.get("target_column")
    last = columns[-1]
    source = frame.attrs.get("classification_source")
    if isinstance(source, Target) and source.column == name and last == "attack_type":
        # The combiner already resolved each source and renamed its target.
        target = Target(last, "combined")
    elif name is not None:
        if name not in columns:
            raise ValueError(f"Configured target {name!r} is missing. Check --target-column or dataset.target_column")
        target = Target(name, dataset.get("_target_source", "YAML"))
    else:
        candidates = dataset.get("label_candidates", DEFAULT_LABEL_CANDIDATES)
        if not isinstance(candidates, (tuple, list)) or not all(isinstance(c, str) for c in candidates):
            raise ValueError("dataset.label_candidates must be a list of names")
        names = ({c.casefold() for c in candidates} | {"attack_type"}) - {"y"}
        # A coordinate named y does not identify the response on its own.
        matches = [c for c in columns if str(c).casefold() in names]
        if not matches:
            matches = [c for c in columns if any(key in str(c).casefold() for key in ("label", "target"))]
        if matches and matches != [last]:
            raise ValueError(
                f"Ambiguous target candidates {matches!r} with final column {last!r}. "
                "Set --target-column or dataset.target_column explicitly"
            )
        target = Target(last, "detected" if matches else "fallback")
    print(f"Classification target={target.column!r} method={target.method} fallback={target.method == 'fallback'}")
    return target


def target_last(frame: Any, config: dict) -> Any:
    """Normalize the source for positional consumers without copying unchanged frames."""
    target = resolve_target(frame, config).column
    if target == frame.columns[-1]:
        return frame
    ordered = frame.copy(deep=False)
    ordered[target] = ordered.pop(target)
    return ordered
