# Shared runtime helpers — iteration 01

This behavior-preserving extraction reduces duplicated support logic across the
experiment entry points. It does not change classifier implementations,
feature selection, data scaling, random seeds, hyperparameters, model/cache
formats, scheduler behavior, or configuration defaults. Existing script-level
helper names, signatures, and outer exception-reporting handlers remain
available as compatibility adapters.

| Shared module | Responsibilities |
| --- | --- |
| `utils/runtime_timing.py` | Numeric/time-like duration conversion, duration strings and São Paulo ETA suffixes |
| `utils/dataset_paths.py` | Legacy path checks, whitespace matching and repair, with caller-provided logging and source file |
| `utils/numeric_formatting.py` | Historical four-decimal truncation for report values |
| `utils/run_metadata.py` | Dataset name extraction and host metadata |
| `utils/figure_export.py` | Minimum figure size, save arguments and figure cleanup |

## Compatibility requirements

- Call existing public helpers in each script when caller-specific diagnostics,
  error notifications or mocked dependencies are required. New callers may use
  the focused utility APIs directly.
- Path verification is **not read-only**. The existing first-match rename
  behavior can modify filesystem names, including names with leading whitespace.
  A repaired path identical to the normalized candidate can result in `False`
  on the first verification and `True` on the next call. Both behaviors are
  intentional compatibility constraints for this iteration, not recommendations
  for new path-checking APIs. Review collision handling separately before
  changing it.
- HPO retains `log_hpo_exception` rather than gaining Telegram notifications
  on its historical local exception path. WGAN-GP retains its separate duration
  conversion functions because they log intermediate coercion failures.
- GA retains its distinct hardware reporting fallback when `psutil` is absent.
  The metadata utility does not introduce a mandatory `psutil` import for GA.
- The figure helper receives the caller's pyplot object to avoid selecting a
  plotting backend during module import. It retains the original close behavior
  on save attempts and the missing-path exception.
- The duration helper preserves numeric fallback, negative-duration normalization,
  truncation of fractional seconds and exception propagation for nonfinite
  durations. ETA formatting uses the caller's explicit timezone and clock.

## Validation

Run `python -m pytest -q tests/test_shared_runtime_helpers.py`, followed by
`python -m pytest -q tests`. Run Ruff against the new modules and tests; avoid
repository-wide auto-fixing while production experiments are active. Validate
on representative Linux and macOS environments before deployment. No real
datasets are required for the focused regression tests.

## Subsequent extraction candidates (not changed in this iteration)

`stacking.py` still owns the experiment coordinator. The following families
appear in multiple pipeline scripts but have meaningful differences requiring
separate contract tests and explicit migration decisions:

1. Configuration merge/load/default policies (`deep_merge_dicts`,
   `load_config_file`, `initialize_config`, `merge_configs`): preserve recursive
   semantics, validation, nested-object identity and per-script defaults.
2. Dataset loaders, feature-name sanitization and preprocessing: preserve
   schema, dtypes, column ordering, split/scaling behavior and error handling.
3. Reporting/table export and styling: preserve file names, ordering, renderer
   options, captions and error-handling policies; build on `utils/table_images.py`.
4. Logging, environment and Telegram lifecycle: preserve process ownership,
   duplicate-notification prevention, per-run state and HPO/WGAN-GP policy.
5. Stacking-specific orchestration, feature assembly, recovery and cache handling:
   add characterization tests for worker scheduling, resume artifacts, model
   ownership and state transitions before splitting into focused modules.

Do not combine a refactor with an experimental scientific or performance change.
