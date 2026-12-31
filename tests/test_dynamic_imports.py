"""Pin reviewed dynamic dependencies without importing classifiers or starting any loader."""

from pathlib import Path

import pytest

from Scripts.dynamic_imports import dynamic_imports, registrations
from Scripts.source_inventory import tracked_paths


def test_import_aliases() -> None:
    """Resolve imported loader aliases while preserving conditional, deferred and ambiguous calls."""
    code = b"""import importlib as lib
from builtins import __import__ as grab
from importlib import util as tools
try:
    lib.import_module(name='pkg.a')
except ImportError:
    grab("external")
async def defer():
    from importlib import import_module as load
    load(".local", "pkg")
    load(variable)
    tools.spec_from_file_location("file", path)
    load("pkg.b") if available else None
load("unrelated")
raise AssertionError
"""
    optional, fallback, relative, variable, file, guarded = dynamic_imports({"pkg/a.py": code})
    assert optional.targets == ("pkg.a",) and optional.context.guards == ("try except ImportError",)
    assert fallback.targets == ("external",) and fallback.context.guards == ("except ImportError",)
    assert relative.targets == variable.targets == file.targets == ()
    assert relative.context.functions == ("defer",)
    assert (variable.path, variable.line, variable.column) == ("pkg/a.py", 11, 4)
    assert file.loader == "importlib.util.spec_from_file_location"
    assert guarded.targets == ("pkg.b",) and guarded.context.guards == ("body of available",)


def _catalog(entries: bytes) -> dict[str, bytes]:
    """Supply a minimal catalog with two intentionally non-executable implementations."""
    return {
        "classifiers/catalog.py": (
            b"from importlib import import_module as load\nMODULES = " + entries + b"""\ndef module_for(name):
    return load(f"classifiers.{MODULES[name]}")
"""
        ),
        "classifiers/a.py": b"raise AssertionError",
        "classifiers/b.py": b"raise AssertionError",
    }


def test_catalog_changes() -> None:
    """Surface additions, removals, and dispatch drift without calling the implementation."""
    before = _catalog(b"{'A':'a'}")
    after = _catalog(b"{'B':'b','A':'a'}")
    assert next(dynamic_imports(before)).targets == ("classifiers.a",)
    assert next(dynamic_imports(after)).targets == ("classifiers.b", "classifiers.a")
    assert list(dynamic_imports(after)) == list(dynamic_imports(dict(reversed(after.items()))))
    after["classifiers/catalog.py"] = after["classifiers/catalog.py"].replace(b"MODULES[name]", b"name")
    with pytest.raises(ValueError, match="dispatch"):
        list(dynamic_imports(after))


@pytest.mark.parametrize(
    "entries", [b"{}", b"[]", b"{'A':name}", b"{'A':'z'}", b"{'A':'a','A':'b'}", b"{'A':'a','B':'a'}"]
)
def test_invalid_catalog(entries: bytes) -> None:
    """Reject empty, computed, malformed, stale or duplicate registrations with a source path."""
    with pytest.raises(ValueError, match="classifiers/catalog.py"):
        list(dynamic_imports(_catalog(entries)))


def test_tracked_loads() -> None:
    """Require review of changes to the ordered registry or unresolved file and variable loads."""
    root = Path(__file__).resolve().parents[1]
    files = {p: (root / p).read_bytes() for p in tracked_paths(root) if p.endswith(".py")}
    expected = {
        "Random Forest": "random_forest",
        "SVM": "svm",
        "XGBoost": "xgboost",
        "Logistic Regression": "logistic_regression",
        "KNN": "knn",
        "Nearest Centroid": "nearest_centroid",
        "Gradient Boosting": "gradient_boosting",
        "LightGBM": "lightgbm",
        "MLP (Neural Net)": "mlp",
        "FT-Transformer": "ft_transformer",
        "Tabular ResNet": "tabular_resnet",
        "ResNet18": "resnet18",
        "AutoEncoder": "autoencoder",
        "LSTM": "lstm",
        "Extra Trees": "extra_trees",
        "Decision Tree": "decision_tree",
    }
    catalog = registrations(files)
    assert list(catalog.items()) == [(name, f"classifiers.{module}") for name, module in expected.items()]
    rows = list(dynamic_imports(files))
    (dispatch,) = (r for r in rows if r.path == "classifiers/catalog.py")
    assert dispatch.targets == tuple(catalog.values()) and dispatch.context.functions == ("module_for",)
    (sample,) = (r for r in rows if r.path == "utils/ablation/resources/sampling.py")
    assert sample.targets == ("psutil",) and sample.context.guards == ("try except ModuleNotFoundError",)
    spec = "importlib.util.spec_from_file_location(name, path)"
    domain = "importlib.import_module(f'utils.stacking.{domain}')"
    telegram = "tests/test_telegram_producer_enablement.py"
    assert [(r.path, r.context.functions, r.expression) for r in rows if not r.targets] == [
        # Benchmark paths select files at runtime. A specification alone does not execute the file.
        (
            "Scripts/benchmark_resnet18_exact.py",
            ("load_baseline",),
            "importlib.util.spec_from_file_location('resnet18_original', path)",
        ),
        ("Scripts/benchmark_wgangp_exact.py", ("load_module",), spec),
        ("Scripts/benchmark_wgangp_training.py", ("load_module",), spec),
        # Demo dependency loop and parameterized test inputs require caller data.
        ("Scripts/demo_verify.py", ("main",), "importlib.import_module(module)"),
        ("tests/test_stacking_domain_boundaries.py", ("install_adapter",), domain),
        ("tests/test_stacking_iteration05.py", ("adapter",), domain),
        *[
            (telegram, (name,), "importlib.import_module(name)")
            for name in (
                "test_disabled_setup_is_side_effect_free",
                "test_setup_uses_effective_disabled_config",
                "test_enabled_setup_uses_verified_repository_provider",
                "test_complete_environment_with_verification_disabled_selects_environment_provider",
            )
        ],
        (
            "tests/test_wgangp_exact_benchmark.py",
            ("test_fingerprint_distinguishes_signed_zero_and_dtypes",),
            "importlib.util.spec_from_file_location('wgangp_exact_test', path)",
        ),
        # A trusted evaluator comes from the CLI. Do not resolve or import it here.
        ("utils/wgangp_budget_search.py", ("main",), "import_module(module)"),
    ]


@pytest.mark.parametrize("change", [b"MODULES['B']='missing'", b"MODULES.update({'B':'missing'})", b"del MODULES['A']"])
def test_direct_mutations(change: bytes) -> None:
    """Reject visible dictionary mutations that would invalidate the literal registry."""
    files = _catalog(b"{'A':'a'}")
    files["classifiers/catalog.py"] += change
    with pytest.raises(ValueError, match="unsupported MODULES mutation"):
        registrations(files)


def test_alias_scope_and_short_circuit() -> None:
    """Keep branch and late imports visible while preserving conditional evaluation."""
    code = b"""def caller():
    return ready and load('x')
try:
    from importlib import import_module as load
except ImportError:
    pass
available or load('y')
"""
    first, second = dynamic_imports({"a.py": code})
    assert first.targets == ("x",) and first.context.guards == ("if ready",)
    assert second.targets == ("y",) and second.context.guards == ("unless available",)
