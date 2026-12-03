"""Configuration and CLI contracts for current-run pending metric ordering."""

import argparse
from pathlib import Path

import pytest
import yaml

from utils.stacking import cli_config, defaults, pending_sort


def parser():
    """Construct the actual pipeline argument group without ML dependencies."""
    result = argparse.ArgumentParser()
    cli_config.register_pipeline_options(result, int, int)
    return result


def test_defaults_match_both_yaml_files_and_are_independent():
    expected = pending_sort.PendingSortPolicy().as_config()
    config = defaults.get_default_stacking_config(HPO_DEFAULT_POLICY="policy")
    assert config["pending_sort"] == expected
    for name in ("config.yaml", "config.yaml.example"):
        path = Path(__file__).resolve().parents[1] / name
        assert yaml.safe_load(path.read_text())["stacking"]["pending_sort"] == expected
    config["pending_sort"]["criteria"].clear()
    assert defaults.get_default_stacking_config(HPO_DEFAULT_POLICY="policy")["pending_sort"] == expected


@pytest.mark.parametrize(
    "flag,choice",
    [
        ("--sort-pending-by-f1", "f1"),
        ("--sort-pending-by-accuracy", "accuracy"),
        ("--sort-pending-by-metrics", "metrics"),
    ],
)
def test_cli_flags_override_yaml(flag, choice):
    config = {"stacking": {"sort_pending_by_elapsed_time": True}}
    pending_sort.apply_cli_policy(config, parser().parse_args([flag]))
    expected = pending_sort.PendingSortPolicy(True, pending_sort.CLI_CRITERIA[choice])
    assert pending_sort.resolve_policy(config) == expected
    assert config["stacking"]["sort_pending_by_elapsed_time"] is False


@pytest.mark.parametrize("flag", ["--sort-pending-by-elapsed-time", "--no-sort-pending-by-metrics"])
def test_explicit_alternative_disables_yaml_metric_sort(flag):
    config = {"stacking": {"pending_sort": {"enabled": True}}}
    pending_sort.apply_cli_policy(config, parser().parse_args([flag]))
    assert not pending_sort.resolve_policy(config).enabled


def test_absent_cli_preserves_yaml_custom_criteria():
    config = {"stacking": {"pending_sort": {"enabled": True, "criteria": [{"accuracy": "desc"}]}}}
    pending_sort.apply_cli_policy(config, parser().parse_args([]))
    assert pending_sort.resolve_policy(config).criteria == (("accuracy", "desc"),)
    assert pending_sort.resolve_policy(config).enabled


@pytest.mark.parametrize(
    "flags",
    [
        ["--sort-pending-by-f1", "--sort-pending-by-accuracy"],
        ["--sort-pending-by-metrics", "--sort-pending-by-elapsed-time"],
        ["--sort-pending-by-f1", "--no-sort-pending-by-metrics"],
    ],
)
def test_conflicting_sort_flags_rejected(flags):
    with pytest.raises(SystemExit):
        parser().parse_args(flags)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        True,
        {"enabled": "true"},
        {"cache_scope": "all_runs"},
        {"missing_metrics": "first"},
        {"unknown": 1},
        {"criteria": []},
        {"criteria": [{"accuracy": "asc"}]},
        {"criteria": [{"unknown": "desc"}]},
        {"criteria": [{"accuracy": "desc"}, {"accuracy": "desc"}]},
        {"criteria": [{"elapsed_time_s": "asc"}]},
        {"criteria": [{"accuracy": "desc"}, {"elapsed_time_s": "asc"}, {"weighted_f1_score": "desc"}]},
        {"criteria": ["accuracy"]},
        {"criteria": [{"accuracy": "desc", "weighted_f1_score": "desc"}]},
    ],
)
def test_invalid_policy_rejected(raw):
    with pytest.raises(ValueError, match="stacking.pending_sort"):
        pending_sort.resolve_policy({"stacking": {"pending_sort": raw}})


def test_cached_rerun_is_a_separate_mode():
    config = {"stacking": {"rerun_cached_experiments": 5}}
    with pytest.raises(ValueError, match="incompatible"):
        pending_sort.apply_cli_policy(config, parser().parse_args(["--sort-pending-by-metrics"]))
