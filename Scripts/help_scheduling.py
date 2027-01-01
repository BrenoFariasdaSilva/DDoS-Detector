"""Explain managed classifier scheduling without loading a model or running a trial."""

from classifiers.catalog import MODULES
from Scripts.help_arguments import Note

_SECTION = "hyperparameters_optimization.execution."
_SCALAR = "Last CLI occurrence wins over YAML and the built-in default. Invalid YAML settings still fail validation."
_MODELS = (
    "Use one assignment per enabled model per layer. Quote names with spaces. "
    "Names and catalog module names ignore case, whitespace, underscores, hyphens and parentheses. "
    "Additional aliases include rf, support_vector_machine, k_nearest_neighbors, neural_net, xgb, lgbm "
    "and extra_trees_classifier. Unknown, ambiguous, disabled or duplicate models fail validation."
)
_MERGE = "CLI overrides YAML by normalized model name. Other configured models retain their settings."


def scheduling_notes() -> tuple[Note, ...]:
    """Describe each scheduling action in declaration order, including inactive and retry behavior."""
    return (
        Note(
            ("--classifier-workers",),
            "Positive integer or -1 for the usable CPU budget",
            "1 in managed mode. Without scheduling settings the original sequential search remains active.",
            "Any scheduling count or model mapping selects managed search. CPU and memory can reduce concurrency. "
            "Managed runs require deterministic random states where supported and reject accelerator settings, "
            "ThunderSVM, conflicting native thread overrides and XGBoost gblinear.",
            _SECTION + "classifier_workers",
            _SCALAR,
        ),
        Note(
            ("--classifier-cpu-budget",),
            "Positive integer ceiling, -1 for all usable slots or -2 to leave one free when possible",
            "Use the effective n_jobs setting (built-in -2).",
            "The system caps the request at usable capacity. With one available slot, -2 still allows one. "
            "Fixed thread counts above a positive configured CPU budget fail validation.",
            _SECTION + "classifier_cpu_budget",
            _SCALAR,
        ),
        Note(
            ("--classifier-threads",),
            "Positive integer slot request or -1 for dynamic sharing",
            "Dynamic for multiple or automatic workers and parallel trials. Otherwise use available jobs.",
            "A model-specific request takes priority. Actual concurrency depends on model capabilities, "
            "available slots, the trial grid and memory. Each concurrent trial fits with one job.",
            _SECTION + "classifier_threads",
            _SCALAR,
        ),
        Note(
            ("--classifier-memory-budget-mb",),
            "Positive integer in MiB",
            "No explicit ceiling. The scheduler estimates available memory.",
            "Shared input counts against the ceiling. Reserve at least 128 MiB or 15 percent of available memory, "
            "whichever is greater. Low-memory mode halves remaining free headroom. Estimates cannot prevent every OOM.",
            _SECTION + "classifier_memory_budget_mb",
            _SCALAR,
        ),
        Note(
            ("--adaptive-trials",),
            "Boolean switch pair without a value. YAML accepts true or false.",
            "false",
            "Enable only with a per-model trial limit above one. An adaptive OOM retry runs serially. "
            "Disabling adaptive trials alone leaves the original search active.",
            _SECTION + "adaptive_trials",
            _SCALAR,
        ),
        Note(
            ("--trial-workers-by-model",),
            "MODEL=COUNT with a positive integer. YAML maps model names to integer counts.",
            "1 trial per model in managed mode",
            _MODELS
            + " Torch models require a single trial, one torch thread and zero data loader workers. "
            + "Catalog names (enable separately with --models): "
            + ", ".join(MODULES)
            + ". Use mlp for MLP (Neural Net).",
            _SECTION + "trial_workers_by_model",
            _MERGE,
        ),
        Note(
            ("--classifier-threads-by-model",),
            "MODEL=COUNT with a positive integer or -1. YAML maps model names to integer slot requests.",
            "Use classifier_threads and its fallback for models without a request.",
            _MODELS + " Example --classifier-threads-by-model=rf=2.",
            _SECTION + "classifier_threads_by_model",
            _MERGE + " Per-model settings override the global thread request.",
        ),
    )
