"""Small representative producer-schema fixtures for dashboard validation only."""

import csv
import json
from pathlib import Path

from utils.stacking.cache_schema import CACHE_COLUMNS, CACHE_SCHEMA_VERSION


def create_fixtures(root: Path) -> None:
    """Create deterministic, explicitly synthetic observations outside production data."""
    cache_row: dict[str, str | int | float | bool] = {
        "experiment_id": "fixture",
        "experiment_run": 1,
        "experiment_mode": "original_only",
        "execution_mode": "separate_files",
        "data_source": "Original",
        "dataset": "Example/Converted/data.csv",
        "augmentation_ratio": 0,
        "feature_selection_enabled": False,
        "hyperparameters_enabled": False,
        "data_augmentation_enabled": False,
        "hyperparameter_mode": "Default Hyperparameters",
        "feature_set": "Full Features",
        "classifier_type": "Individual",
        "model_name": "RF",
        "model": "RandomForestClassifier",
        "n_features": 1,
        "n_samples_train": 80,
        "n_samples_test": 20,
        "accuracy": 0.92,
        "weighted_precision": 0.91,
        "weighted_recall": 0.92,
        "weighted_f1_score": 0.9,
        "per_class_f1_scores": '[{"class_label":"Benign","f1_score":0.91}]',
        "fpr": 0.08,
        "fnr": 0.08,
        "cv_method": "StratifiedKFold",
        "hyperparameters": '{"n_estimators": 100}',
        "features_list": '["feature"]',
        "cache_schema_version": CACHE_SCHEMA_VERSION,
    }
    csv_files: dict[str, list[list[str | int | float | bool]]] = {
        "Explainability/combined_files/Example/Run_1/Full/RF/data_RF_combined_importance.csv": [
            ["feature", "shap_importance", "permutation_importance_mean"],
            ["a", 0.5, 0.2],
            ["b", 0.3, 0.1],
        ],
        "Example/Converted/data.csv": [["feature", "label"], [1, "Benign"]],
        "Example/Dataset_Description/data_description.csv": [
            ["Dataset Name", "Number of Samples", "Class Distribution"],
            ["data", "1,000", "{Benign: 800 (80%), Attack: 200 (20%)}"],
        ],
        "Example/Feature_Analysis/Genetic_Algorithm/GA_Results.csv": [
            ["run_id", "best_f1_final", "features_list"],
            [1, 0.91, "[a,b]"],
        ],
        "Example/Classifiers_Hyperparameters/Cache_Hyperparameter_Trials_data.csv": [
            [
                "trial_hash",
                "model_name",
                "feature_set",
                "f1_score",
                "timestamp_full",
                "params",
            ],
            ["hash", "RF", "full", 0.9, "2026-01-01", '{"n_estimators": 100}'],
        ],
        "Example/Feature_Analysis/PCA/PCA_Results.csv": [
            ["n_components", "explained_variance", "test_f1_score"],
            [2, 0.9, 0.91],
        ],
        "Example/Feature_Analysis/RFE/RFE_Results.csv": [
            ["top_features", "rfe_ranking"],
            ['["a"]', '{"a":1,"b":2}'],
        ],
        "Example/Feature_Analysis/Extra_Trees/ranking.csv": [
            [
                "feature_name",
                "extra_trees_importance",
                "importance_rank",
                "selected",
                "best_features",
            ],
            ["a", 0.8, 1, True, '["a"]'],
            ["b", 0.2, 2, False, '["a"]'],
        ],
        "Example/Stacking/Cache_Results/Results_Run_1.csv": [
            list(CACHE_COLUMNS),
            [cache_row.get(column, "") for column in CACHE_COLUMNS],
        ],
        "Example/Data_Augmentation/data_augmentation_results.csv": [
            ["original_file", "generated_num_samples", "generated_time_s"],
            ["data.csv", 100, 2],
        ],
    }
    for name, rows in csv_files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)
    json_files = {
        "Example/Classifiers_Hyperparameters/Dashboard_Trials/example.trial_meta.json": {
            "schema_version": 1,
            "event_id": "example",
            "trial_hash": "hash",
            "evaluation_state": "completed",
            "expected_folds": 10,
            "valid_folds": 10,
        },
        "Example/Data_Augmentation/Checkpoints/model_metrics_history.json": {
            "steps": [1, 2],
            "loss_D": [2, 1],
            "loss_G": [3, 4],
            "gp": [1, 1],
            "D_real": [0, 0],
            "D_fake": [0, 0],
            "wasserstein": [0, 0],
        },
        "Example/Data_Augmentation/Samples/data.quality.json": {
            "classes": [{"class": "Benign", "generated_rows": 100, "accepted": True}]
        },
        "Example/Feature_Analysis/PCA/Models/model.variance.json": {
            "explained_variance_ratio": [0.6, 0.3],
            "feature_names": ["a", "b"],
            "component_coefficients": [[1, 0], [0, 1]],
            "n_components": 2,
        },
        "Example/Converted/data.csv.conversion_meta.json": {
            "schema_version": 1,
            "conversion_events": [{"format": "csv", "status": "success", "elapsed_time_s": 1}],
        },
    }
    for name, data in json_files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
