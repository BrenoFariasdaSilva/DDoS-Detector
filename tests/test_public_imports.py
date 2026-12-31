"""Compare tracked export declarations with isolated runtime bindings and package imports."""

import ast
from pathlib import Path
import subprocess
import sys

import pytest

from Scripts.import_edges import module_names
from Scripts.source_inventory import tracked_paths

_ROOT = Path(__file__).resolve().parents[1]
_MODEL = "create from_stacking_config hpo_config predict_exact"
_EXPORTS = {
    "classifiers.gradient_boosting": _MODEL + " fit_exact gradient_prediction_rows predict_gradient_bounded",
    "classifiers.knn": _MODEL,
    "classifiers.random_forest": _MODEL,
    "utils.selection_evidence": (
        "SelectionConflict build matches membership publication publish read receipt "
        "recover_publication schema training_directory"
    ),
    "utils.ablation.matrices": "derive enrich metric_audit",
    "utils.stacking.run_metrics": (
        "AGGREGATED_METRICS EXPERIMENT_CONFIGURATION_COLUMNS RUN_METRICS_FILENAME build_run_metrics_header "
        "build_summary_rows calculate_metric_statistics discover_logical_cache_runs finite_number format_summary_value "
        "group_logical_cache_runs parse_logical_run_filename read_logical_cache_dataframe statistics_root "
        "strip_known_cache_suffix student_t_critical write_rows_atomically write_run_metrics_summary"
    ),
}


def _public(path: str, source: bytes) -> list[str] | None:
    """Accept a single top-level literal export list and flag other uses for explicit review."""
    tree = ast.parse(source, filename=path)
    uses = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "__all__"]
    if not uses:
        return None
    location = f"{path}:{uses[-1].lineno}:{uses[-1].col_offset}"
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and node.targets == uses
            and len(uses) == 1
            and isinstance(node.value, ast.List)
        ):
            names = []
            for item in node.value.elts:
                if (
                    not isinstance(item, ast.Constant)
                    or not isinstance(item.value, str)
                    or not item.value.isidentifier()
                    or item.value in names
                ):
                    raise ValueError(f"{path}:{item.lineno}:{item.col_offset}: invalid or duplicate export")
                names.append(item.value)
            if names:
                return names
    raise ValueError(f"{location}: unsupported export declaration")


@pytest.mark.parametrize(
    "source",
    [b"[]", b"['a','a']", b"['']", b"[None]", b"make()", b"['a']\n__all__.append('b')", b"['a']\n__all__=['b']"],
)
def test_invalid_exports(source: bytes) -> None:
    """Require precise diagnostics for malformed, duplicate or nonliteral declarations."""
    with pytest.raises(ValueError, match=r"facade.py:1|facade.py:2"):
        _public("facade.py", b"__all__=" + source)


def test_nested_exports() -> None:
    """Require review of conditional declarations and retain syntax error provenance."""
    with pytest.raises(ValueError, match="facade.py:2:4"):
        _public("facade.py", b"if enabled:\n    __all__=['a']")
    with pytest.raises(SyntaxError) as failure:
        _public("facade.py", b"__all__=[")
    assert failure.value.filename == "facade.py"


def test_public_surface() -> None:
    """Discover package boundaries and explicit declarations independently of the runtime probe."""
    modules = module_names(p for p in tracked_paths(_ROOT) if p.endswith(".py"))
    assert {name for name, path in modules.items() if path.endswith("/__init__.py")} == {
        "Dashboards",
        "Dashboards.research",
        "classifiers",
        "utils",
        "utils.ablation",
        "utils.ablation.cross_dataset",
        "utils.ablation.resources",
        "utils.ablation.snapshots",
        "utils.stacking",
    }
    found = {}
    for module, path in modules.items():
        names = _public(path, (_ROOT / path).read_bytes())
        if names is not None:
            found[module] = " ".join(names)
    assert found == _EXPORTS


@pytest.mark.parametrize("mode", ["forward", "reverse", "exports", "caught"])
def test_isolated_imports(tmp_path: Path, mode: str) -> None:
    """Use a clean process per order and check output, identity assertions and filesystem residue."""
    probe = Path(__file__).with_name("import_contract_probe.py").resolve()
    result = subprocess.run(
        [sys.executable, "-ISB", "-W", "error", str(probe), mode],
        cwd=tmp_path,
        env={},
        timeout=30,
        capture_output=True,
        text=True,
        check=False,
    )
    if mode == "caught":
        assert result.returncode != 0 and "('blocked import operations', ['os.mkdir'])" in result.stderr
        assert not result.stdout and not list(tmp_path.iterdir())
        return
    assert result.returncode == 0, result.stderr
    assert not result.stderr and not list(tmp_path.iterdir())
    expected = [f"{module} {names}" for module, names in _EXPORTS.items()] if mode == "exports" else []
    assert result.stdout.splitlines() == expected
