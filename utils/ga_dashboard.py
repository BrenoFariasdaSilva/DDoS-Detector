"""Bounded, observational GA population snapshots, separate from checkpoints."""

from typing import Any

import math
from pathlib import Path
from uuid import uuid4

from utils.dashboard_metadata import publish_metadata


def population_snapshot(population, batch):
    """Record actual surviving individuals; do not change selection or RNG."""
    if not population or len(population) > 10000:
        return None
    width = len(population[0])
    if not width or len(population) * width > 1000000:
        return None
    members: list[dict[str, Any]] = []
    for individual in population:
        if len(individual) != width or not individual.fitness.valid or len(individual.fitness.values) < 2:
            return None
        mask = list(individual)
        if any(value not in (0, 1) for value in mask):
            return None
        f1, cost = map(float, individual.fitness.values[:2])
        count = sum(int(value) for value in mask)
        if not math.isfinite(f1) or not 0 <= f1 <= 1 or cost != -count:
            return None
        members.append(
            {
                "mask": "".join(str(int(value)) for value in mask),
                "f1_score": f1,
                "selected_count": count,
            }
        )
    best_by_cost: dict[Any, Any] = {}
    for member in members:
        selected_count = member["selected_count"]
        best_by_cost[selected_count] = max(best_by_cost.get(selected_count, -1), member["f1_score"])
    frontier = set()
    best = -1
    for cost, score in sorted(best_by_cost.items()):
        if score > best:
            frontier.add((cost, score))
            best = score
    for member in members:
        member["pareto_optimal"] = (
            member["selected_count"],
            member["f1_score"],
        ) in frontier
    counts = [sum(member["mask"][i] == "1" for member in members) for i in range(width)]
    return {
        "population_count": len(members),
        "members": members,
        "feature_selection_counts": counts,
        "evaluation_batch": batch,
    }


def publish_generation(output_dir, state_id, generation, expected, run, population, batch):
    """Never interrupt GA for metadata. Each publication has a distinct event ID."""
    try:
        snapshot = population_snapshot(population, batch)
        if snapshot is None or not state_id:
            return False
        directory = Path(output_dir) / "ga_dashboard" / str(state_id)
        directory.mkdir(parents=True, exist_ok=True)
        event_id = uuid4().hex
        return publish_metadata(
            directory / f"{generation}-{event_id}.population_meta.json",
            {
                "schema_version": 1,
                "state_id": str(state_id),
                "event_id": event_id,
                "generation": int(generation),
                "configured_generations": int(expected),
                "run": run,
                **snapshot,
            },
        )
    except Exception:
        return False
