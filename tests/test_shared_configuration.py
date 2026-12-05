"""Regression tests for shared configuration primitives."""

from typing import cast

from typing import Any

import pytest
import yaml

from utils import configuration as cfg


@pytest.mark.parametrize("text, expected", [("", {}), ("false", {}), ("[]", {}), ("[1]", [1]), ("a: 2", {"a": 2})])
def test_yaml(tmp_path, text, expected):
    path = tmp_path / "settings.yaml"
    path.write_text(text, encoding="utf-8")
    assert cfg.read_yaml(path, yaml.safe_load) == expected


def test_yaml_raw_and_failures(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("false", encoding="utf-8")
    assert cfg.read_yaml(path, yaml.safe_load, empty_mapping=False) is False
    path.write_text("a: [", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        cfg.read_yaml(path, yaml.safe_load)
    with pytest.raises(FileNotFoundError):
        cfg.read_yaml(tmp_path / "missing", yaml.safe_load)
    with pytest.raises(ValueError, match="mapping"):
        cfg.require_mapping([], "mapping")


@pytest.mark.parametrize("copy_method", [False, True])
def test_merge(copy_method):
    def merge(base, override):
        return cfg.merge_dicts(base, override, merge, copy_method=copy_method)

    base: dict[str, Any] = {"nested": {"a": 1, "b": 2}, "untouched": [3], "replace": {"x": 1}}
    override = {"nested": {"b": 4}, "replace": None}
    result = merge(base, override)
    assert result == {"nested": {"a": 1, "b": 4}, "untouched": [3], "replace": None}
    assert result["untouched"] is base["untouched"]
    assert result["nested"] is not base["nested"]
    assert base["nested"]["b"] == 2
    assert cfg.merge_dicts(base, cast(Any, None), merge, allow_empty_override=True) == base
    with pytest.raises(AttributeError):
        merge(base, None)


@pytest.mark.parametrize("value, valid", [(-2, False), (-1, True), (0, False), (1, True), (True, False), (1.0, False)])
def test_worker_count(value, valid):
    if valid:
        assert cfg.validate_worker_count(value, "invalid") == value
    else:
        with pytest.raises(ValueError, match="invalid"):
            cfg.validate_worker_count(value, "invalid")
    if value == -2:
        assert cfg.validate_worker_count(value, "invalid", allow_negative=True) == -2
