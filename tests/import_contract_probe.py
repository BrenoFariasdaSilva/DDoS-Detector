"""Exercise reviewed import paths in a disposable isolated interpreter without running workloads."""

import os
from pathlib import Path
import sys
from types import ModuleType

_ATTEMPTS: list[str] = []


def _forbid(event: str, args: tuple[object, ...]) -> None:
    """Reject writes, network access, subprocesses and filesystem mutations during imports."""
    if event == "open":
        flags = args[2]
        if isinstance(flags, int) and flags & (os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_RDWR | os.O_APPEND):
            _ATTEMPTS.append(event)
            raise AssertionError(f"unexpected write to {args[0]}")
    if event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn", "os.posix_spawn")) or event in {
        "os.system",
        "os.fork",
        "os.chdir",
        "os.putenv",
        "os.remove",
        "os.rename",
        "os.mkdir",
        "os.rmdir",
        "os.chmod",
        "os.link",
        "os.symlink",
        "os.truncate",
        "os.utime",
        "os.unsetenv",
    }:
        _ATTEMPTS.append(event)
        raise AssertionError(f"unexpected import operation {event}")


def _packages() -> None:
    """Check every package before explicitly importing submodules into its namespace."""
    import Dashboards
    import classifiers
    import utils

    assert not any(public_names(p) for p in (Dashboards, classifiers, utils))
    import Dashboards.research
    import utils.ablation
    import utils.stacking

    assert not any(public_names(p) for p in (Dashboards.research, utils.ablation, utils.stacking))
    import utils.ablation.cross_dataset
    import utils.ablation.resources
    import utils.ablation.snapshots

    assert not any(
        public_names(p) for p in (utils.ablation.cross_dataset, utils.ablation.resources, utils.ablation.snapshots)
    )


def public_names(package: ModuleType) -> list[str]:
    """List package bindings visible through implicit star imports."""
    return [name for name in vars(package) if not name.startswith("_")]


def _pairs(reverse: bool) -> None:
    """Verify reciprocal imports in both directions and exercise the missing counter fallback."""
    from importlib.util import find_spec

    assert find_spec("psutil") is None
    if reverse:
        from utils import oom_policy
        from utils.ablation import readers

        assert oom_policy is sys.modules["utils.oom_policy"] and readers is sys.modules["utils.ablation.readers"]
        assert "utils.boot_policy" not in sys.modules
        assert "utils.ablation.streaming" not in sys.modules

    from utils import boot_policy
    from utils.ablation import streaming

    assert "utils.oom_policy" in sys.modules and "utils.ablation.readers" in sys.modules
    from utils import oom_policy
    from utils.ablation import readers
    from utils.ablation.resources import sampling

    assert boot_policy.RestartPolicy is oom_policy.RestartPolicy
    assert streaming.Artifact is readers.Artifact and streaming.Limits is readers.Limits
    assert sampling.psutil is None


def _stub(name: str, attributes: str = "") -> ModuleType:
    """Install inert dependencies whose exported objects cannot construct or train estimators."""
    module = ModuleType(name)
    sys.modules[name] = module
    parent, _, member = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], member, module)
    for attribute in attributes.split():
        setattr(module, attribute, object())
    return module


def _backends() -> None:
    """Provide only the third-party symbols needed to load real classifier bindings."""
    _stub("numpy", "ndarray")
    _stub("psutil")
    _stub("threadpoolctl", "threadpool_info threadpool_limits")
    _stub("joblib", "dump load")
    _stub("joblib.parallel", "get_active_backend LokyBackend ThreadingBackend SequentialBackend")
    _stub("sklearn")
    _stub("sklearn.neighbors", "KNeighborsClassifier")
    _stub("sklearn.dummy", "DummyClassifier")
    _stub("sklearn.ensemble", "RandomForestClassifier GradientBoostingClassifier")
    _stub("sklearn.ensemble._gb", "BaseGradientBoosting _update_terminal_regions")
    _stub("sklearn._loss")
    _stub("sklearn._loss.loss", "HalfMultinomialLoss")
    _stub("sklearn.tree", "DecisionTreeRegressor")


def _exports() -> tuple[ModuleType, ...]:
    """Import the six reviewed facades with inert third-party libraries."""
    _backends()
    from classifiers import gradient_boosting, knn, random_forest
    from utils import selection_evidence
    from utils.ablation import matrices
    from utils.stacking import run_metrics

    return gradient_boosting, knn, random_forest, selection_evidence, matrices, run_metrics


def _identities(facades: tuple[ModuleType, ...]) -> None:
    """Compare public aliases to their original objects and local declarations to their defining modules."""
    gradient, knn, forest, selection, matrices, metrics = facades
    sources = {
        gradient: {
            "fit_exact": ("classifiers._gradient_training", "fit_gradient_training"),
            "gradient_prediction_rows": ("classifiers._gradient_prediction", "gradient_prediction_rows"),
            "predict_gradient_bounded": ("classifiers._gradient_prediction", "predict_gradient_bounded"),
        },
        knn: {"predict_exact": ("classifiers._knn_prediction", "predict_knn")},
        forest: {"predict_exact": ("classifiers._random_forest_prediction", "predict_random_forest")},
        selection: {name: ("utils.selection_publication", name) for name in ("publication", "recover_publication")},
        matrices: {"metric_audit": ("utils.ablation.metric_recovery", "metric_audit")},
        metrics: {},
    }
    for name in (
        "RUN_METRICS_FILENAME",
        "discover_logical_cache_runs",
        "group_logical_cache_runs",
        "parse_logical_run_filename",
        "read_logical_cache_dataframe",
        "statistics_root",
        "strip_known_cache_suffix",
    ):
        sources[metrics][name] = ("utils.stacking.statistics_cache", name)
    for name in (
        "AGGREGATED_METRICS",
        "EXPERIMENT_CONFIGURATION_COLUMNS",
        "build_run_metrics_header",
        "build_summary_rows",
        "calculate_metric_statistics",
        "finite_number",
        "format_summary_value",
        "student_t_critical",
    ):
        sources[metrics][name] = ("utils.stacking.statistics_summary", name)
    for module, aliases in sources.items():
        public = vars(module)["__all__"]
        assert aliases.keys() <= set(public)
        for name in public:
            item = vars(module)[name]
            if name in aliases:
                origin, symbol = aliases[name]
                assert item is vars(sys.modules[origin])[symbol], (module.__name__, name)
            else:
                assert (item.__module__, item.__name__) == (module.__name__, name)


if __name__ == "__main__":
    assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and not sys.flags.optimize
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.addaudithook(_forbid)
    _packages()
    _stub("pandas")
    if sys.argv[1] == "caught":
        try:
            sys.audit("os.mkdir", "unused", 0o700, -1)
        except AssertionError:
            pass
    elif sys.argv[1] == "exports":
        facades = _exports()
        _identities(facades)
        for facade in facades:
            print(facade.__name__, *vars(facade)["__all__"])
    else:
        assert sys.argv[1] in ("forward", "reverse")
        _pairs(sys.argv[1] == "reverse")
    assert not {"torch", "tensorflow", "stacking", "setproctitle", "main", "telegram_bot"}.intersection(sys.modules)
    assert not _ATTEMPTS, ("blocked import operations", _ATTEMPTS)
