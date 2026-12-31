"""Cross-check isolated parser inventories against independently assigned source sites."""

import argparse
from collections.abc import Mapping
import json
from typing import Any

from Scripts.cli_exposure import Decision
from Scripts.cli_manual import Names
from Scripts.cli_publication_flags import publication_actions
from Scripts.parser_metadata import snapshot

_PUBLISHER = "Scripts/zenodo_publish.py"


def _groups(parser: dict[str, Any]) -> Names:
    """List complete spelling groups including subcommand aliases and nested declarations."""
    groups = []
    for action in parser["actions"]:
        if "commands" in action:
            for child in action["commands"]:
                groups.append(tuple(child["names"]))
                groups.extend(_groups(child["parser"]))
        else:
            groups.append(tuple(action["flags"]) or (action["dest"],))
    return tuple(groups)


def _publication_group(parser: dict[str, Any], source: bytes) -> None:
    """Require the real action group once inside the full parser without adding to its counts."""
    projection = json.loads(snapshot(publication_actions(source)))["parser"]["actions"]
    selected = [i for i, action in enumerate(parser["actions"]) if action["dest"] == "action"]
    observed = [parser["actions"][i] for i in selected]
    conflicts = [group for group in parser["conflicts"] if set(selected).intersection(group["members"])]
    if json.dumps(observed) != json.dumps(projection) or conflicts != [{"members": selected, "required": False}]:
        raise ValueError("publication action group differs")


def registration_groups(
    cli: argparse.ArgumentParser,
    launcher: str,
    decisions: tuple[Decision, ...],
    sources: Mapping[str, bytes],
) -> Names:
    """Check assigned literal registrations against a fresh parser and return its spelling groups.

    Treat literals only as a lower bound. A source site may expand into
    several actions or be shared across scopes. The reviewed snapshot
    remains responsible for exact scope, effective values and order.
    """
    parser = json.loads(snapshot(cli))["parser"]
    groups = _groups(parser)
    if launcher == _PUBLISHER or any(d.site.path == _PUBLISHER and d.site.kind == "argument" for d in decisions):
        _publication_group(parser, sources[_PUBLISHER])
    for decision in decisions:
        site = decision.site
        if (
            site.kind in ("argument", "command")
            and site.names
            and not any(set(site.names).issubset(group) for group in groups)
        ):
            raise ValueError(f"missing registration at {site.path}:{site.line}:{site.column}")
    return groups
