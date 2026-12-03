"""Producer-specific analytics capabilities and metric preferences."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    """Describe one experiment producer."""

    title: str
    description: str
    metrics: tuple[str, ...]
    dimensions: tuple[str, ...]


CLASSIFICATION_METRICS = (
    "test_f1_score",
    "cv_f1_score",
    "test_accuracy",
    "cv_accuracy",
    "test_precision",
    "test_recall",
    "test_fpr",
    "test_fnr",
    "training_time_s",
    "testing_time_s",
    "feature_extraction_time_s",
)

STACKING_METRICS = (
    "weighted_f1_score",
    "accuracy",
    "weighted_precision",
    "weighted_recall",
    "macro_f1_score",
    "fpr",
    "fnr",
    "elapsed_time_s",
    "training_time_s",
    "inference_time_s",
    "preprocessing_time_s",
    "hyperparameter_optimization_time_s",
    "n_features",
    "n_samples_train",
    "n_samples_test",
)

COMMON_DIMENSIONS = (
    "dataset",
    "model_name",
    "model",
    "run_index",
    "experiment_run",
    "feature_set",
    "hyperparameter_mode",
    "experiment_mode",
    "execution_mode",
)

PROFILES = {
    "descriptor": Profile(
        "Dataset Descriptor",
        "Dataset composition, preprocessing and feature statistics.",
        (
            "Number of Samples",
            "Number of Features",
            "Size (GB)",
            "Missing Values",
            "original_num_rows",
            "rows_after_preprocessing",
            "removed_rows_nan",
            "removed_rows_inf",
            "removed_zero_variance_features",
        ),
        ("Dataset Name", "dataset", "class", "feature"),
    ),
    "converter": Profile(
        "Dataset Converter",
        "Converted artifact inventory without loading raw dataset rows.",
        (),
        ("format", "dataset"),
    ),
    "ga": Profile(
        "Genetic Algorithm",
        "Feature selection, convergence and classification performance.",
        CLASSIFICATION_METRICS + ("elapsed_run_time", "hypervolume"),
        COMMON_DIMENSIONS + ("generation", "population_size"),
    ),
    "hpo": Profile(
        "Hyperparameter Optimization",
        "Persisted optimization results and trial-level metadata.",
        (
            "best_cv_f1_score",
            "accuracy",
            "precision",
            "recall",
            "roc_auc_score",
            "matthews_corrcoef",
            "cohen_kappa",
            "elapsed_time_s",
            "n_features",
        )
        + CLASSIFICATION_METRICS,
        COMMON_DIMENSIONS + ("classifier", "trial", "status"),
    ),
    "pca": Profile(
        "PCA",
        "Dimensionality, explained variance and evaluation metrics.",
        ("n_components", "explained_variance") + CLASSIFICATION_METRICS,
        COMMON_DIMENSIONS + ("n_components",),
    ),
    "rfe": Profile(
        "RFE",
        "Selected feature artifacts and recursive elimination results.",
        CLASSIFICATION_METRICS,
        COMMON_DIMENSIONS,
    ),
    "extra_trees": Profile(
        "Extra Trees",
        "Ranked features and feature-selection evaluation.",
        CLASSIFICATION_METRICS
        + (
            "extra_trees_importance",
            "importance_rank",
            "actual_selected_feature_count",
            "configured_selected_feature_count",
        ),
        COMMON_DIMENSIONS + ("feature_name", "selected"),
    ),
    "stacking": Profile(
        "Stacking",
        "Run-specific results, cached observations and matched reports.",
        STACKING_METRICS,
        COMMON_DIMENSIONS + ("augmentation_ratio", "data_source", "classifier_type"),
    ),
    "wgangp": Profile(
        "WGAN-GP",
        "Training histories, generation quality and augmentation costs.",
        (
            "epoch",
            "critic_loss",
            "generator_loss",
            "gp",
            "D_real",
            "D_fake",
            "wasserstein",
            "epoch_time_s",
            "training_time_s",
            "generated_time_s",
            "original_num_samples",
            "generated_num_samples",
            "generated_ratio",
        ),
        ("original_file", "generated_file", "epoch", "dataset"),
    ),
}

METRIC_NOTES = {
    "weighted_f1_score": "Support-weighted mean of class F1 scores.",
    "macro_f1_score": "Unweighted mean of class F1 scores.",
    "accuracy": "Proportion of correctly classified observations.",
    "fpr": "False-positive rate; consult the producer's averaging policy.",
    "fnr": "False-negative rate; consult the producer's averaging policy.",
    "test_f1_score": "Producer-reported held-out test F1 score.",
    "cv_f1_score": "Producer-reported cross-validation F1 score.",
    "elapsed_time_s": "Recorded elapsed execution time in seconds.",
    "explained_variance": "Variance measure reported by the PCA producer.",
    "critic_loss": "WGAN-GP training diagnostic, not classifier accuracy.",
    "generator_loss": "Generator training diagnostic, not classifier F1.",
    "wasserstein": "Producer-reported Wasserstein training diagnostic.",
}
