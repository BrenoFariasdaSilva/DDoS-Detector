"""Provenance discovery, CLI precedence and historical producer identities."""

import argparse
from pathlib import Path

import pytest
import yaml

from utils.configuration import parse_yaml
from utils.oom_policy import add_oom_recovery_arguments
from utils.provenance_options import Settings, add_arguments, load_settings, resolve


def test_shared_parser_preserves_historical_namespace():
    parser = argparse.ArgumentParser()
    add_oom_recovery_arguments(parser)
    assert not any(name.startswith("provenance") for name in vars(parser.parse_args([])))
    assert parser.parse_args(["--enable-provenance"]).provenance_enabled is True
    assert parser.parse_args(["--disable-provenance"]).provenance_enabled is False
    with pytest.raises(SystemExit):
        parser.parse_args(["--enable-provenance", "--disable-provenance"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--provenance-policy", "unchecked"])


@pytest.mark.parametrize("name", ["config.yaml", "config.yaml.example"])
def test_shipped_defaults(name, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = Path(__file__).resolve().parents[1] / name
    settings, config = load_settings("main.py", "main", ["--config", str(path)])
    assert config["provenance"] == {"enabled": True, "directory": None, "policy": "compatibility"}
    assert settings == resolve({}, argparse.Namespace())
    assert settings == Settings(True, tmp_path / ".local/state/ddos-detector/provenance", "compatibility")
    assert not settings.directory.exists()


@pytest.mark.parametrize(
    ("script", "source"),
    [
        ("stacking", "app/config.yaml"),
        ("rfe", "app/config.yaml.example"),
        ("pca", "app/config.yaml.example"),
        ("extra_trees", "config.yaml.example"),
        ("wgangp", "config.yaml.example"),
        ("genetic_algorithm", "config.yml"),
        ("main", "config.yaml"),
        ("hyperparameters_optimization", "config.yaml"),
        ("dataset_converter", "config.yaml"),
        ("dataset_descriptor", "config.yaml"),
    ],
)
def test_discovery_and_cli_priority(tmp_path, monkeypatch, script, source):
    monkeypatch.chdir(tmp_path)
    Path("app").mkdir()
    Path(source).write_text("provenance: {enabled: false, directory: records, policy: strict}")
    entry = str(tmp_path / "app" / f"{script}.py")
    settings, raw = load_settings(entry, script, ["--other-producer-option", "5"])
    assert settings == Settings(False, Path("records"), "strict")
    assert raw["provenance"]["enabled"] is False
    Path("custom.yaml").write_text("provenance: {enabled: true, directory: custom, policy: strict}")
    cli = [
        "--config=custom.yaml",
        "--provenance-dir",
        "cli",
        "--disable-provenance",
        "--provenance-policy=compatibility",
    ]
    settings, raw = load_settings(entry, script, cli)
    assert settings == Settings(False, Path("cli"), "compatibility")
    assert raw["provenance"]["directory"] == "custom"
    assert load_settings(entry, script, ["--enable-provenance"])[0].enabled is True


def test_producer_specific_fallbacks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path(".env").write_text("PRIVATE_VALUE=example")
    Path("config.yaml.example").write_text("provenance: {enabled: false}")
    assert load_settings("ga.py", "genetic_algorithm", ["--config", ".env"])[1] == {}
    assert load_settings("wgangp.py", "wgangp", ["--config", "missing.yaml"])[0].enabled is False
    Path("config.yaml").write_text("provenance: {enabled: true}")
    assert load_settings("wgangp.py", "wgangp", [])[0].enabled is True
    assert load_settings("rfe.py", "rfe", [])[0].enabled is True


@pytest.mark.parametrize("section", [False, {"enabled": 1}, {"enabled": "false"}, {"directory": " "}, {"policy": True}])
def test_invalid_settings(section):
    with pytest.raises(ValueError, match="provenance"):
        resolve({"provenance": section}, argparse.Namespace())


def test_only_effective_values_are_validated():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["--disable-provenance", "--provenance-policy", "strict"])
    settings = resolve({"provenance": {"enabled": "typo", "policy": "invalid"}}, args)
    assert settings.enabled is False and settings.policy == "strict"


def test_full_mapping_training_identity_ignores_operational_changes():
    old = "dataset: {target_column: Response}\nexecution: {oom_recovery: {enabled: true}}\n"
    baseline = yaml.safe_load(old)
    for value in ("true", "false"):
        current = old + f"provenance: {{enabled: {value}, directory: records, policy: strict}}"
        assert parse_yaml(current, yaml.safe_load) == baseline
    assert parse_yaml(old.replace("Response", "Other"), yaml.safe_load) != baseline
