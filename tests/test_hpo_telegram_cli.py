"""HPO entry-point integration tests; all network delivery is mocked."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

# The production installer imports these dependencies before running this suite.
pytest.importorskip("colorama")
pytest.importorskip("telegram")

import hyperparameters_optimization as hpo  # noqa: E402


def test_shutdown_path_lookup_after_script_metadata_is_cleared(tmp_path, monkeypatch):
    """CPython can remove __main__.__file__ before running the completion callback."""
    fixture = tmp_path / "tiny.csv"
    fixture.touch()
    monkeypatch.delattr(hpo, "__file__")
    assert hpo.verify_filepath_exists(str(fixture))


def test_setup_respects_disabled_and_missing_env(monkeypatch):
    factory = Mock()
    verifier = Mock(return_value=False)
    monkeypatch.setattr(hpo, "TelegramBot", factory)
    monkeypatch.setattr(hpo, "verify_dot_env_file", verifier)
    monkeypatch.setattr(hpo, "TELEGRAM_BOT", object())
    hpo.setup_telegram_bot({"telegram": {"enabled": False}})
    assert hpo.TELEGRAM_BOT is None
    verifier.assert_not_called()
    hpo.setup_telegram_bot({})
    verifier.assert_called_once()
    factory.assert_not_called()


def test_setup_context_and_delivery(monkeypatch):
    monkeypatch.delenv("TELEGRAM_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_ID", raising=False)
    bot = SimpleNamespace(bot=object())
    factory = Mock(return_value=bot)
    sender = Mock()
    verifier = Mock()
    monkeypatch.setattr(hpo, "TelegramBot", factory)
    monkeypatch.setattr(hpo, "verify_dot_env_file", verifier)
    monkeypatch.setattr(hpo, "accept_telegram_message", sender)
    monkeypatch.setattr(hpo, "TELEGRAM_BOT", None)
    for key in ("RUNNING_CODE", "EXECUTION_ID", "TELEGRAM_DEVICE_INFO"):
        monkeypatch.setattr(hpo.telegram_module, key, None)
    monkeypatch.setattr(hpo.telegram_module, "get_local_ip", lambda: "127.0.0.1")
    config = {"telegram": {"verify_env": False}}
    hpo.setup_telegram_bot(config)
    verifier.assert_not_called()
    assert hpo.TELEGRAM_BOT is bot
    assert factory.call_args.kwargs["env_file"].endswith("/.env")
    assert hpo.telegram_module.RUNNING_CODE == "hyperparameters_optimization.py"
    assert hpo.telegram_module.EXECUTION_ID == config["runtime"]["execution_id"]
    hpo.notify_hpo("example")
    sender.assert_called_once_with(bot, "example")
    sender.side_effect = RuntimeError("offline")
    hpo.notify_hpo("still safe")
    factory.side_effect = RuntimeError("setup failure")
    hpo.setup_telegram_bot(config)
    assert hpo.TELEGRAM_BOT is None


@pytest.mark.parametrize("error", [RuntimeError("failure"), KeyboardInterrupt()])
def test_cli_failure_or_interrupt_once(monkeypatch, error):
    sender = Mock()
    monkeypatch.setattr(hpo, "notify_hpo", sender)
    monkeypatch.setattr(hpo, "logger", None)
    monkeypatch.setattr(hpo, "main", Mock(side_effect=error))
    with pytest.raises(type(error)):
        hpo.run_cli()
    sender.assert_called_once()
    assert ("interrupted" if isinstance(error, KeyboardInterrupt) else "failed") in sender.call_args.args[0]


def test_cli_success_and_system_exit_no_failure_notification(monkeypatch):
    sender = Mock()
    monkeypatch.setattr(hpo, "notify_hpo", sender)
    monkeypatch.setattr(hpo, "main", Mock())
    hpo.run_cli()
    monkeypatch.setattr(hpo, "main", Mock(side_effect=SystemExit(2)))
    with pytest.raises(SystemExit):
        hpo.run_cli()
    sender.assert_not_called()


def test_active_pipeline_emits_context_and_durable_completion(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 1], 100)
    csv = tmp_path / "balanced_dataset_ddos.csv"
    pd.DataFrame({"A": y, "B": np.arange(len(y)), "Category": y}).to_csv(csv, index=False)
    messages = []
    monkeypatch.setattr(hpo, "TELEGRAM_BOT", object())
    monkeypatch.setattr(hpo, "accept_telegram_message", lambda _, text: messages.append(text))
    monkeypatch.setattr(hpo, "HPO_RUNTIME_CONFIG", {"telegram": {"progress_pct": 10}})
    monkeypatch.setattr(hpo, "HPO_FEATURE_SETS", ["full"])
    monkeypatch.setattr(hpo, "ENABLED_MODELS", ["Decision Tree"])
    monkeypatch.setattr(hpo, "HPO_EXPLICIT_FEATURES", [])
    monkeypatch.setattr(hpo, "HPO_ARTIFACT_PATHS", {})
    monkeypatch.setattr(hpo, "N_JOBS", 1)
    monkeypatch.setattr(hpo, "SKIP_TRAIN_IF_MODEL_EXISTS", False)
    monkeypatch.setattr(hpo, "HYPERPARAMETER_OPTIMIZATION_SAMPLE_FRACTION", None)
    monkeypatch.setattr(hpo, "HPO_RESULTS_DIR", "results")
    monkeypatch.setattr(hpo, "RESULTS_FILENAME", "results.csv")
    monkeypatch.setattr(hpo, "MODEL_EXPORT_BASE", "models")
    monkeypatch.setattr(hpo, "CACHE_PREFIX", "Cache_")
    monkeypatch.setattr(hpo, "CURRENT_RUNTIME_PROCESS_NAME", "DDoSDetector-Hyperparameters-LATAM")
    monkeypatch.setattr(hpo, "RUN_FUNCTIONS", {"Play Sound": False})
    monkeypatch.setattr(
        hpo,
        "get_models_and_param_grids",
        lambda: {
            "Decision Tree": (DecisionTreeClassifier(random_state=42), {"max_depth": [1, 2]}),
        },
    )
    monkeypatch.setattr(
        hpo,
        "get_hardware_specifications",
        lambda: {
            "cpu_model": "fixture",
            "cores": 1,
            "ram_gb": 1,
            "os": "fixture",
        },
    )
    monkeypatch.setattr(
        hpo,
        "compute_metrics_from_predictions",
        lambda _, labels, pred, X, **kw: {
            "f1_score": f1_score(labels, pred, average="weighted"),
        },
    )
    monkeypatch.setattr(hpo, "iterate_dataset_directories", lambda: [("LATAM", str(tmp_path))])
    monkeypatch.setattr(hpo, "get_files_to_process", lambda *a, **kw: [str(csv)])
    hpo.run_optimization()
    assert messages[0].startswith("Starting Classifiers Hyperparameters Optimization")
    assert any("LATAM | balanced_dataset_ddos.csv | full | Decision Tree" in msg for msg in messages)
    assert any("Recovered 0/2" in msg for msg in messages)
    assert any("Saved 1/2" in msg for msg in messages)
    assert any("fitting and exporting" in msg for msg in messages)
    assert any("HPO complete" in msg and "Results saved" in msg for msg in messages)
    assert messages[-1].startswith("Finished Classifiers Hyperparameters Optimization")
    assert (tmp_path / "results" / "results.csv").is_file()
