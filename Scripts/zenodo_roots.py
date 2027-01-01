"""Reserve generated names only at the dataset discovery boundary. See docs/zenodo.md."""

# Keep the names displayed in offline help and the case-insensitive lookup in sync.
GENERATED_ROOTS = (
    "ablation",
    "Cache",
    "Cache_Results",
    "Classifiers",
    "Classifiers_Hyperparameters",
    "Converted",
    "Data_Augmentation",
    "Data_Separability",
    "Dataset_Description",
    "Explainability",
    "Feature_Analysis",
    "ga_progress",
    "Hyperparameter_Optimization",
    "Logs",
    "Output",
    "outputs",
    "Preprocessing_Summary",
    "Results",
    "Stacking",
    "__pycache__",
)
RESERVED_NAMES = frozenset(name.casefold() for name in GENERATED_ROOTS)
