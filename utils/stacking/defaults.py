"""Stacking configuration defaults; each call builds fresh containers.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

from utils.oom_policy import STACKING_AUTO_RESTART_ON_OOM_DEFAULT


def get_default_stacking_config(*, HPO_DEFAULT_POLICY):
    """
    Return default stacking pipeline configuration section.

    :return: Dictionary containing default stacking configuration values
    """

    return {
        "results_dir": "Stacking",  # Output subdirectory name for stacking results
        "stacking_only": False,  # Keep the complete classifier pipeline unless isolated stacking is requested.
        "automl_only": False,  # Keep AutoML after the classifier grid unless isolated AutoML is requested.
        "results_filename": "Stacking_Classifiers_Results.csv",  # Separate files evaluation results CSV filename
        "cache_statistics": {"enabled": True},  # Derived reports at run completion.
        "cache_results_subdir": "Cache_Results",  # Cache results subdirectory inside the stacking results directory
        # Combined files evaluation results CSV filename
        "combined_files_results_filename": "Stacking_Classifiers_CombinedFiles_Results.csv",
        # Augmentation comparison CSV filename
        "augmentation_comparison_filename": "Data_Augmentation_Comparison_Results.csv",
        "data_augmentation_suffix": "_data_augmented",  # File suffix for augmented data files
        "augmentation_ratios": [0.25, 0.50, 0.75, 1.00],  # Ratios of augmented data to sample
        "skip_combinations": [],  # User-defined combination skip rules, empty by default.
        "only_combinations": [],  # User-defined combination allowlist rules, empty by default.
        # Automatically relaunch with an exact skip rule after confirmed persistent-worker OOM.
        "auto_restart_on_oom": STACKING_AUTO_RESTART_ON_OOM_DEFAULT,
        # Exact match, otherwise one validated transferable experiment per classifier.
        "hpo_artifact_policy": HPO_DEFAULT_POLICY,
        "hpo_experiment_ids": [],  # Optional exact experiment allowlist to resolve multiple compatible searches.
        "hyperparameters_filename": "Hyperparameter_Optimization_Results.csv",  # Hyperparameter results CSV filename
        "cache_prefix": "Cache_",  # Prefix for cached model files
        "model_export_base": "Feature_Analysis/Stacking/Models/",  # Base directory for model exports
        "results_csv_columns": [
            "experiment_id",
            "experiment_run",
            "experiment_mode",
            "execution_mode",
            "data_source",
            "dataset",
            "attack_types_combined",
            "augmentation_ratio",
            "feature_selection_enabled",
            "hyperparameters_enabled",
            "data_augmentation_enabled",
            "hyperparameter_mode",
            "feature_set",
            "classifier_type",
            "model_name",
            "model",
            "exported_model_filename",
            "n_features",
            "n_samples_train",
            "n_samples_test",
            "accuracy",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1_score",
            "macro_f1_score",
            "per_class_f1_scores",
            "fpr",
            "fnr",
            "elapsed_time_s",
            "preprocessing_time_s",
            "feature_selection_time_s",
            "hyperparameter_optimization_time_s",
            "training_time_s",
            "inference_time_s",
            "cv_method",
            "top_features",
            "rfe_ranking",
            "hyperparameters",
            "features_list",
            "Hardware",
        ],  # Column names for results CSV export
        "cache_results_csv_columns": [
            "experiment_id",
            "experiment_run",
            "experiment_mode",
            "execution_mode",
            "data_source",
            "dataset",
            "attack_types_combined",
            "augmentation_ratio",
            "feature_selection_enabled",
            "hyperparameters_enabled",
            "data_augmentation_enabled",
            "hyperparameter_mode",
            "feature_set",
            "classifier_type",
            "model_name",
            "model",
            "exported_model_filename",
            "n_features",
            "n_samples_train",
            "n_samples_test",
            "accuracy",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1_score",
            "macro_f1_score",
            "per_class_f1_scores",
            "fpr",
            "fnr",
            "elapsed_time_s",
            "preprocessing_time_s",
            "feature_selection_time_s",
            "hyperparameter_optimization_time_s",
            "training_time_s",
            "inference_time_s",
            "cv_method",
            "rfe_ranking",
            "hyperparameters",
            "features_list",
            "Hardware",
        ],  # Column names for temporary cache CSV export
        "top_n_features_heatmap": 15,  # Number of top features to show in heatmap
        # Default: combined files evaluation enabled; False = separate files evaluation
        "combined_files_evaluation": True,
        # Keep pending queue ordering unchanged unless runtime sorting is enabled
        "sort_pending_by_elapsed_time": False,
        "pending_sort": {
            "enabled": False,
            "criteria": [
                {"weighted_f1_score": "desc"},
                {"accuracy": "desc"},
                {"elapsed_time_s": "asc"},
            ],
            "cache_scope": "current_run",
            "missing_metrics": "last",
        },
        "model_recovery": False,  # Disable historical persisted-model recovery unless explicitly enabled.
        # Avoid persistent classifier binaries after complete evaluation unless a consumer needs them.
        "keep_trained_models": False,
        "knn_performance": {
            'native_threads': 0,
            'profile': False,
        },  # Exact inference candidates require explicit validation and opt-in.
        "random_forest_performance": {
            'prediction_workers': 'auto',
            'profile': False,
        },  # Bounded, resource-admitted exact inference by default.
        # Keep normal cache resume behavior unless read-only cache-driven rerun mode is requested
        "rerun_cached_experiments": 0,
        "max_cached_experiments": None,  # Leave cached-run creation unlimited unless rerun mode sets a cap.
        "experiment_runs": 1,  # Require one completed run per logical experiment by default
        "trust_legacy_cache": True,  # Reuse compatible historical results without claiming verified inputs.
        "methods": {
            "augmentation": True,  # Enable data augmentation combination by default
            "feature_selection": True,  # Enable feature selection combination by default
            "hyperparameter_optimization": True,  # Enable hyperparameter optimization combination by default
            "automl": True,  # Enable AutoML pipeline by default
            "stacking": True,  # Enable stacking classifier evaluation by default
        },  # Method toggles for stacking pipeline
        "dataset_file_format": "csv",  # File format for dataset files: arff, csv, parquet, txt
        "augmentation_file_format": "csv",  # File format for augmentation files: arff, csv, parquet, txt
        "match_filenames_to_process": [""],  # Filename patterns to match for processing
        "ignore_files": ["Stacking_Classifiers_Results.csv"],  # Files to ignore during processing
        "ignore_dirs": [
            "Classifiers",
            "Classifiers_Hyperparameters",
            "Dataset_Description",
            "Data_Separability",
            "Feature_Analysis",
        ],  # Directories to ignore during processing
        "feature_sets_config": {
            "use_full": True,  # Enable Full Features strategy (all dataset features)
            "use_pca": True,  # Enable PCA Components strategy (dimensionality reduction)
            "use_rfe": True,  # Enable RFE Features strategy (recursive feature elimination)
            "use_ga": True,  # Enable GA Features strategy (genetic algorithm selection)
            "use_extra_trees": True,  # Enable Extra Trees Features strategy (Extra-Trees-20 selection)
            # Optional explicit feature list; when non-empty, added as an additional "Explicit Features" set
            # alongside all enabled strategies. Use this carefully, as when analyzing multiple datasets, you must
            # put features common between the datasets.
            "explicit_features": [],
        },  # Configurable feature set strategies for evaluation
        "gradient_boosting_performance": {
            'profile_directory': None,
            'detailed_profile': False,
            'prediction_block_rows': 'auto',
            'training_workers': 'auto',
            'serialize_feature_workers_for_gb': True,
        },
        "memory_management": {
            "reuse_combined_preprocessing": True,  # Reuse execution-local combined populations in the sequential grid.
            # Spill full scaled source matrices to disk-backed memmaps after the full-feature baseline when later
            # feature modes remain.
            "spill_full_feature_arrays_after_full_eval": True,
            # Lossless disk-backed augmented forest threshold; negative disables.
            "disk_forest_min_train_nbytes": 1073741824,
            # Minimum combined train/test source matrix bytes before spilling is used.
            "spill_min_array_nbytes": 1073741824,
            # Optional directory for temporary spill files; null uses the dataset Stacking/Array_Cache directory.
            "spill_directory": None,
        },  # Memory lifecycle controls for large feature-selection grids
    }  # Return default stacking configuration


def get_default_models_config():
    """
    Return default model hyperparameters configuration section.

    :return: Dictionary containing default model configuration values
    """

    return {
        "random_forest": {"n_estimators": 100, "random_state": 42},  # Random Forest default parameters
        "svm": {"kernel": "rbf", "probability": True, "random_state": 42},  # SVM default parameters
        "xgboost": {"eval_metric": "mlogloss", "random_state": 42},  # XGBoost default parameters
        "logistic_regression": {"max_iter": 1000, "random_state": 42},  # Logistic Regression default parameters
        "knn": {"n_neighbors": 5},  # KNN default parameters
        "gradient_boosting": {"random_state": 42},  # Gradient Boosting default parameters
        "lightgbm": {
            'force_row_wise': True,
            'min_gain_to_split': 0.01,
            'random_state': 42,
            'verbosity': -1,
        },  # LightGBM default parameters
        "mlp": {"hidden_layer_sizes": (100,), "max_iter": 500, "random_state": 42},  # MLP Neural Net default parameters
        "ft_transformer": {
            'epochs': 20,
            'batch_size': 1024,
            'token_dim': 32,
            'n_blocks': 2,
            'n_heads': 4,
            'dropout': 0.1,
            'ffn_multiplier': 2.0,
            'learning_rate': 0.001,
            'weight_decay': 1e-05,
            'patience': 3,
            'validation_fraction': 0.1,
            'min_delta': 0.0001,
            'activation': 'gelu',
            'device': 'auto',
            'prediction_batch_size': 4096,
            'torch_threads': 1,
            'random_state': 42,
            'search_space': {
                'epochs': ('int', 5, 30),
                'batch_size': ('categorical', [256, 512, 1024, 2048]),
                'token_dim': ('categorical', [16, 32, 64]),
                'n_blocks': ('int', 1, 4),
                'n_heads': ('categorical', [2, 4, 8]),
                'dropout': ('float', 0.0, 0.3),
                'ffn_multiplier': ('categorical', [2.0, 4.0]),
                'learning_rate': ('float_log', 0.0001, 0.003),
                'weight_decay': ('float_log', 1e-06, 0.001),
                'patience': ('int', 2, 6),
            },
        },  # FT-Transformer defaults and bounded AutoML search controls
        "tabular_resnet": {
            'epochs': 20,
            'batch_size': 1024,
            'hidden_width': 128,
            'n_blocks': 3,
            'normalization': 'batch_norm',
            'activation': 'relu',
            'dropout': 0.1,
            'learning_rate': 0.001,
            'weight_decay': 1e-05,
            'patience': 3,
            'validation_fraction': 0.1,
            'min_delta': 0.0001,
            'device': 'auto',
            'prediction_batch_size': 4096,
            'data_loader_workers': 0,
            'torch_threads': 1,
            'random_state': 42,
            'search_space': {
                'epochs': ('int', 5, 30),
                'batch_size': ('categorical', [256, 512, 1024, 2048]),
                'hidden_width': ('categorical', [64, 128, 256]),
                'n_blocks': ('int', 1, 5),
                'normalization': ('categorical', ['batch_norm', 'layer_norm', 'none']),
                'activation': ('categorical', ['relu', 'gelu', 'silu']),
                'dropout': ('float', 0.0, 0.4),
                'learning_rate': ('float_log', 0.0001, 0.003),
                'weight_decay': ('float_log', 1e-06, 0.001),
                'patience': ('int', 2, 6),
            },
        },  # Tabular ResNet defaults and bounded AutoML search controls
        "resnet18": {
            'architecture_variant': 'resnet18_1d',
            'epochs': 20,
            'batch_size': 1024,
            'initial_channels': 32,
            'stage_widths': (32, 64, 128, 256),
            'kernel_size': 3,
            'normalization': 'batch_norm',
            'activation': 'relu',
            'dropout': 0.1,
            'learning_rate': 0.001,
            'weight_decay': 1e-05,
            'optimizer': 'adamw',
            'class_weight': 'none',
            'patience': 3,
            'validation_fraction': 0.1,
            'min_delta': 0.0001,
            'device': 'auto',
            'allow_device_fallback': True,
            'prediction_batch_size': 4096,
            'data_loader_workers': 0,
            'mixed_precision': False,
            'gradient_clip_norm': None,
            'torch_threads': 1,
            'random_state': 42,
            'search_space': {
                'epochs': ('int', 5, 20),
                'batch_size': ('categorical', [512, 1024, 2048]),
                'initial_channels': ('categorical', [16, 32, 64]),
                'stage_widths': ('categorical', [(16, 32, 64, 128), (32, 64, 128, 256)]),
                'kernel_size': ('categorical', [3, 5]),
                'normalization': ('categorical', ['batch_norm', 'group_norm', 'none']),
                'activation': ('categorical', ['relu', 'gelu', 'silu']),
                'dropout': ('float', 0.0, 0.3),
                'learning_rate': ('float_log', 0.0001, 0.003),
                'weight_decay': ('float_log', 1e-06, 0.001),
                'optimizer': ('categorical', ['adamw', 'adam']),
                'class_weight': ('categorical', ['none', 'balanced']),
                'patience': ('int', 2, 5),
            },
        },  # ResNet18 one-dimensional defaults and bounded AutoML search controls
        "autoencoder": {
            'training_strategy': 'joint',
            'epochs': 20,
            'batch_size': 1024,
            'encoder_hidden_dims': (128, 64),
            'decoder_hidden_dims': (),
            'latent_dim': None,
            'latent_ratio': 0.25,
            'classifier_hidden_dims': (64,),
            'activation': 'relu',
            'normalization': 'batch_norm',
            'dropout': 0.1,
            'denoising_noise': 0.0,
            'reconstruction_loss': 'mse',
            'reconstruction_loss_weight': 0.5,
            'classification_loss_weight': 1.0,
            'learning_rate': 0.001,
            'weight_decay': 1e-05,
            'patience': 3,
            'validation_fraction': 0.1,
            'min_delta': 0.0001,
            'device': 'auto',
            'allow_device_fallback': True,
            'prediction_batch_size': 4096,
            'data_loader_workers': 0,
            'torch_threads': 1,
            'random_state': 42,
            'search_space': {
                'epochs': ('int', 5, 20),
                'batch_size': ('categorical', [512, 1024, 2048]),
                'encoder_hidden_dims': ('categorical', [(128, 64), (256, 128)]),
                'latent_ratio': ('categorical', [0.125, 0.25, 0.5]),
                'classifier_hidden_dims': ('categorical', [(64,), (128,)]),
                'activation': ('categorical', ['relu', 'gelu', 'silu']),
                'normalization': ('categorical', ['batch_norm', 'layer_norm', 'none']),
                'dropout': ('float', 0.0, 0.3),
                'denoising_noise': ('float', 0.0, 0.1),
                'reconstruction_loss_weight': ('float', 0.1, 1.0),
                'learning_rate': ('float_log', 0.0001, 0.003),
                'weight_decay': ('float_log', 1e-06, 0.001),
                'patience': ('int', 2, 5),
            },
        },  # Autoencoder defaults and bounded AutoML search controls
        "lstm": {
            'sequence_length': 8,
            'sequence_stride': 1,
            'minimum_group_length': 8,
            'chronological_field': None,
            'group_fields': (),
            'label_strategy': 'final_timestep',
            'mixed_label_window_policy': 'keep',
            'incomplete_window_policy': 'drop',
            'trusted_sequence_input': False,
            'hidden_size': 128,
            'num_layers': 1,
            'bidirectional': False,
            'dropout': 0.1,
            'normalization': 'layer_norm',
            'classifier_hidden_dims': (64,),
            'activation': 'relu',
            'epochs': 20,
            'batch_size': 1024,
            'learning_rate': 0.001,
            'weight_decay': 1e-05,
            'optimizer': 'adamw',
            'class_weight': 'none',
            'patience': 3,
            'validation_fraction': 0.1,
            'min_delta': 0.0001,
            'device': 'auto',
            'allow_device_fallback': True,
            'prediction_batch_size': 4096,
            'data_loader_workers': 0,
            'mixed_precision': False,
            'gradient_clip_norm': None,
            'torch_threads': 1,
            'random_state': 42,
            'sequence_source_row_count': None,
            'discarded_prefix_rows': None,
            'mixed_label_windows': None,
            'skipped_groups': None,
            'search_space': {
                'epochs': ('int', 5, 20),
                'batch_size': ('categorical', [512, 1024, 2048]),
                'hidden_size': ('categorical', [64, 128, 256]),
                'num_layers': ('int', 1, 2),
                'dropout': ('float', 0.0, 0.3),
                'learning_rate': ('float_log', 0.0001, 0.003),
                'weight_decay': ('float_log', 1e-06, 0.001),
                'gradient_clip_norm': ('categorical', [None, 1.0, 5.0]),
                'class_weight': ('categorical', ['none', 'balanced']),
                'patience': ('int', 2, 5),
            },
        },  # LSTM defaults and bounded AutoML search controls for verified sequence tensors
        "stacking_meta": {"n_estimators": 50, "random_state": 42},  # Stacking meta-estimator default parameters
    }  # Return default models configuration


def get_default_explainability_config():
    """
    Return default explainability configuration section.

    :return: Dictionary containing default explainability configuration values
    """

    return {
        "enabled": True,  # Whether explainability pipeline is enabled
        "shap": True,  # Enable SHAP explanations
        "lime": True,  # Enable LIME explanations
        "permutation_importance": True,  # Enable permutation importance analysis
        "feature_importance": True,  # Enable feature importance extraction
        "pdp": False,  # Disable partial dependence plots by default
        "ice": False,  # Disable individual conditional expectation by default
        "surrogate": False,  # Disable surrogate model explanations by default
        "max_display_features": 20,  # Maximum features to display in explainability outputs
        "lime_num_samples": 1000,  # Number of perturbation samples for LIME
        "lime_num_features": 10,  # Number of features to show in LIME explanations
        "shap_max_samples": 100,  # Maximum samples for SHAP computation
        # Maximum samples for permutation importance computation to prevent OOM on large datasets
        "perm_max_samples": 5000,
        "background": False,  # Retain legacy setting while RAM-gated process dispatch is selected automatically
        "random_state": 42,  # Random state for reproducibility
        "output_subdir": "explainability",  # Subdirectory for explainability outputs
    }  # Return default explainability configuration


def get_default_config(
    *,
    DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES,
    get_default_explainability_config,
    get_default_models_config,
    get_default_stacking_config,
):
    """
    Return default configuration dictionary for stacking pipeline.

    All configurable parameters with their default values matching
    genetic_algorithm.py and wgangp.py configuration architecture.

    :return: Dictionary containing default configuration values
    """

    return {
        "execution": {
            "verbose": False,
            "play_sound": True,
            "skip_train_if_model_exists": False,
            "low_memory": False,
            "csv_file": None,
            "process_entire_dataset": False,
            "test_data_augmentation": True,
            "execution_mode": "both",
            "classification_mode": "both",
        },
        "dataset": {
            "remove_zero_variance": True,
            "test_size": 0.2,
            "random_state": 42,
            "datasets": {
                "CICDDoS2019-Dataset": [
                    "./Datasets/CICDDoS2019/01-12/",
                    "./Datasets/CICDDoS2019/03-11/",
                ],
            },
        },
        "extra_trees": {
            'selection': {'n_features_to_select': 20},
            'model': {
                'n_estimators': 200,
                'random_state': 42,
                'n_jobs': 1,
                'criterion': 'gini',
                'max_features': 'sqrt',
            },
            'export': {
                'results_dir': 'Feature_Analysis/Extra_Trees',
                'results_filename': 'Extra_Trees_Results.csv',
            },
        },  # Extra Trees feature-selection defaults used by stacking and extratrees.py
        "stacking": get_default_stacking_config(),  # Stacking pipeline configuration section
        "evaluation": {
            "n_jobs": 1,
            # Use one thread for feature extraction by default without changing classifier training parallelism
            "feature_extraction_n_jobs": 1,
            "feature_set_workers": {
                'full': 0,
                'ga': 0,
                'pca': 0,
                'rfe': 0,
                'extra_trees': 0,
            },  # Keep persistent feature-set multiprocessing disabled unless explicitly configured
            # Rate-limit recurring classifier progress per training task
            "training_progress_interval_minutes": DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES,
            "threads_limit": 2,
            "cv_folds": 10,
            "random_state": 42,
            "ram_threshold_gb": 128,
        },
        "models": get_default_models_config(),  # Model hyperparameters configuration section
        "automl": {
            "enabled": False,
            "n_trials": 50,
            "stacking_trials": 20,
            "timeout": 3600,
            "cv_folds": 5,
            "random_state": 42,
            "stacking_top_n": 5,
            "results_filename": "AutoML_Results.csv",
        },
        "tsne": {
            "perplexity": 30,
            "random_state": 42,
            "n_iter": 1000,
            "figsize": [12, 10],
            "dpi": 300,
            "alpha": 0.6,
            "marker_size": 50,
        },
        "paths": {
            "logs_dir": "./Logs",
            "datasets_dir": None,
            "output_dir": "Feature_Analysis",
        },
        "sound": {
            "enabled": True,
            "commands": {
                "Darwin": "afplay",
                "Linux": "aplay",
                "Windows": "start",
            },
            "file": "./.assets/Sounds/NotificationSound.wav",
        },
        "logging": {
            "enabled": True,
            "clean": True,
        },
        "memory_watcher": {
            "enabled": False,  # Keep watcher disabled for normal stacking runs by default
            "sample_interval_seconds": 2,  # Sample process and system memory every two seconds
            "system_memory_threshold_percent": 90,  # Emit threshold events at high system memory pressure
            "process_rss_threshold_gb": None,  # Leave process RSS threshold disabled unless configured
            "capture_process_tree": True,  # Record actual recursive child process rows
            "capture_gpu": False,  # Optional device-wide NVIDIA telemetry.
            "capture_tracemalloc": False,  # Keep Python allocation tracing disabled by default
            "tracemalloc_frame_depth": 25,  # Use bounded stack depth for optional tracemalloc snapshots
            "output_directory": "Logs/Memory_Watch",  # Store watcher runs under project logs
            "keep_watcher_after_target_exit_seconds": 5,  # Give sidecar time to write terminal records
        },
        "telegram": {
            "enabled": True,
            "verify_env": True,
        },
        "explainability": get_default_explainability_config(),  # Explainability configuration section
    }  # Return default configuration


def get_automl_search_spaces(config, *, CONFIG):
    """
    Return hyperparameter search space definitions for all AutoML candidate models.

    :param config: Configuration dictionary using global CONFIG when None.
    :return: Dictionary mapping model names to their search space configurations.
    """

    search_spaces = {  # Build existing model search spaces without changing their defaults
        "Random Forest": {  # Random Forest search space
            "n_estimators": ("int", 50, 500),  # Number of trees range
            "max_depth": ("int_or_none", 3, 50),  # Max depth range or None
            "min_samples_split": ("int", 2, 20),  # Min samples to split
            "min_samples_leaf": ("int", 1, 10),  # Min samples per leaf
            "max_features": ("categorical", ["sqrt", "log2", None]),  # Feature selection method
        },
        "XGBoost": {  # XGBoost search space
            "n_estimators": ("int", 50, 500),  # Number of boosting rounds
            "max_depth": ("int", 3, 15),  # Max tree depth
            "learning_rate": ("float_log", 0.01, 0.3),  # Learning rate (log scale)
            "subsample": ("float", 0.5, 1.0),  # Row subsampling ratio
            "colsample_bytree": ("float", 0.5, 1.0),  # Column subsampling ratio
            "min_child_weight": ("int", 1, 10),  # Min child weight
            "reg_alpha": ("float_log", 1e-8, 10.0),  # L1 regularization
            "reg_lambda": ("float_log", 1e-8, 10.0),  # L2 regularization
        },
        "LightGBM": {  # LightGBM search space
            "n_estimators": ("int", 50, 500),  # Number of boosting rounds
            "max_depth": ("int", 3, 15),  # Max tree depth
            "learning_rate": ("float_log", 0.01, 0.3),  # Learning rate (log scale)
            "num_leaves": ("int", 15, 127),  # Number of leaves
            "min_child_samples": ("int", 5, 100),  # Min samples in leaf
            "subsample": ("float", 0.5, 1.0),  # Row subsampling ratio
            "colsample_bytree": ("float", 0.5, 1.0),  # Column subsampling ratio
            "reg_alpha": ("float_log", 1e-8, 10.0),  # L1 regularization
            "reg_lambda": ("float_log", 1e-8, 10.0),  # L2 regularization
        },
        "Logistic Regression": {  # Logistic Regression search space
            "C": ("float_log", 0.001, 100.0),  # Regularization parameter
            "solver": ("categorical", ["lbfgs", "saga"]),  # Optimization algorithm
            "max_iter": ("int", 500, 5000),  # Max iterations
        },
        "SVM": {  # SVM search space
            "C": ("float_log", 0.01, 100.0),  # Regularization parameter
            "kernel": ("categorical", ["rbf", "linear", "poly"]),  # Kernel function
            "gamma": ("categorical", ["scale", "auto"]),  # Kernel coefficient
        },
        "Extra Trees": {  # Extra Trees search space
            "n_estimators": ("int", 50, 500),  # Number of trees
            "max_depth": ("int_or_none", 3, 50),  # Max depth or None
            "min_samples_split": ("int", 2, 20),  # Min samples to split
            "min_samples_leaf": ("int", 1, 10),  # Min samples per leaf
            "max_features": ("categorical", ["sqrt", "log2", None]),  # Feature selection method
        },
        "Gradient Boosting": {  # Gradient Boosting search space
            "n_estimators": ("int", 50, 300),  # Number of boosting rounds
            "max_depth": ("int", 3, 10),  # Max tree depth
            "learning_rate": ("float_log", 0.01, 0.3),  # Learning rate
            "subsample": ("float", 0.5, 1.0),  # Row subsampling ratio
            "min_samples_split": ("int", 2, 20),  # Min samples to split
            "min_samples_leaf": ("int", 1, 10),  # Min samples per leaf
        },
        "MLP (Neural Net)": {  # MLP Neural Network search space
            "hidden_layer_sizes_0": ("int", 32, 256),  # First hidden layer size
            "hidden_layer_sizes_1": ("int", 0, 128),  # Second hidden layer size (0 means single layer)
            "learning_rate_init": ("float_log", 0.0001, 0.01),  # Initial learning rate
            "alpha": ("float_log", 1e-6, 0.01),  # L2 penalty (regularization)
            "max_iter": ("int", 200, 1000),  # Max iterations
            "activation": ("categorical", ["relu", "tanh"]),  # Activation function
        },
        "Decision Tree": {  # Decision Tree search space
            "max_depth": ("int_or_none", 3, 50),  # Max depth or None
            "min_samples_split": ("int", 2, 20),  # Min samples to split
            "min_samples_leaf": ("int", 1, 10),  # Min samples per leaf
            "criterion": ("categorical", ["gini", "entropy"]),  # Split criterion
            "max_features": ("categorical", ["sqrt", "log2", None]),  # Feature selection method
        },
        "KNN": {  # K-Nearest Neighbors search space
            "n_neighbors": ("int", 3, 25),  # Number of neighbors
            "weights": ("categorical", ["uniform", "distance"]),  # Weight function
            "metric": ("categorical", ["euclidean", "manhattan", "minkowski"]),  # Distance metric
        },
    }  # Complete existing AutoML search spaces
    # Resolve runtime configuration without changing direct-call behavior
    active_config = config if config is not None else CONFIG
    # Read explicit classifier selection
    enabled_classifiers = (
        active_config.get("stacking", {}).get("enabled_classifiers", []) if isinstance(active_config, dict) else []
    )
    if "FT-Transformer" in enabled_classifiers:  # Add expensive FT-Transformer trials only after explicit selection
        # Reuse bounded configurable FT-Transformer ranges
        search_spaces["FT-Transformer"] = dict(
            active_config.get("models", {}).get("ft_transformer", {}).get("search_space", {})
        )
    if "Tabular ResNet" in enabled_classifiers:  # Add expensive Tabular ResNet trials only after explicit selection
        # Reuse bounded configurable Tabular ResNet ranges
        search_spaces["Tabular ResNet"] = dict(
            active_config.get("models", {}).get("tabular_resnet", {}).get("search_space", {})
        )
    if "ResNet18" in enabled_classifiers:  # Add expensive ResNet18 trials only after explicit selection
        # Reuse bounded configurable ResNet18 ranges
        search_spaces["ResNet18"] = dict(active_config.get("models", {}).get("resnet18", {}).get("search_space", {}))
    if "AutoEncoder" in enabled_classifiers:  # Add expensive Autoencoder trials only after explicit selection
        # Reuse bounded configurable Autoencoder ranges
        search_spaces["AutoEncoder"] = dict(
            active_config.get("models", {}).get("autoencoder", {}).get("search_space", {})
        )
    if "LSTM" in enabled_classifiers:  # Add expensive LSTM trials only after explicit selection
        # Reuse bounded configurable LSTM ranges
        search_spaces["LSTM"] = dict(active_config.get("models", {}).get("lstm", {}).get("search_space", {}))
    return search_spaces  # Return existing spaces plus explicitly enabled neural spaces
