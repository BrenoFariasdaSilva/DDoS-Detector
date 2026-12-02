# Current-run pending metric scheduling

Ordinary stacking experiment runs can opt into ranking pending classifiers using
quality metrics in the active run's existing result cache. This is scheduling,
not model selection, training, recovery, or a cache validity override.

## Usage

Choose one option (the options are mutually exclusive):

| Option | Priority (stable lexicographic order) |
| --- | --- |
| `--sort-pending-by-f1` | Weighted F1 descending, elapsed seconds ascending |
| `--sort-pending-by-accuracy` | Accuracy descending, elapsed seconds ascending |
| `--sort-pending-by-metrics` | Weighted F1 descending, accuracy descending, elapsed seconds ascending |
| `--sort-pending-by-elapsed-time` | Existing elapsed-time policy, unchanged |
| `--no-sort-pending-by-metrics` | Disable metric ordering; retain other configured scheduling settings |

Replace an existing `--sort-pending-by-elapsed-time` flag, rather than adding a
second sort flag. All three metric options work with `--experiment-runs 5`.
They are incompatible with `--rerun-cached-experiments`, which selects a
separate execution mode. Defaults are unchanged. Without a sort CLI override,
configure the following in `config.yaml` (also present in `config.yaml.example`):

```yaml
stacking:
  pending_sort:
    enabled: false
    criteria:
      - weighted_f1_score: desc
      - accuracy: desc
      - elapsed_time_s: asc
    cache_scope: current_run
    missing_metrics: last
```

Set `enabled: true` to opt in persistently. The first criterion must be F1 or
accuracy, each metric may occur only once, and elapsed time must be last if
present. Only the specified directions and current-run scope are supported.
An explicit metric CLI flag replaces YAML criteria with its preset. An explicit
elapsed-time flag disables metric ordering. If both YAML policies are enabled,
metric ordering takes precedence. `--no-sort-pending-by-metrics` disables only
metric ordering; the YAML elapsed-time setting may still apply.

## Evidence and boundaries

An unfinished experiment does not have its own measured quality. The policy
uses comparable cached rows as advisory evidence. It accepts only explicitly
identified rows for the active run and dataset, execution mode, attack scope,
classifier, feature set, ordered feature names, and hyperparameter mode.
Legacy synthetic-test modes are excluded. Positive sample/feature counts are
required; non-LSTM candidates must match the held-out sample count (and training
count for an exact match). LSTM sequence counts differ from raw split counts,
so the LSTM policy does not equate those counts; its comparison is advisory.

In order of preference, evidence comes from the exact combination, another
augmentation ratio in the same supported training mode, or the other supported
training mode. Within the best available tier, a single actual row is selected
by the configured criteria. F1 and accuracy are never independently maximized
across rows. Nonfinite/out-of-range quality, missing primary scores, incompatible
rows and nonpositive elapsed durations cannot be used as valid evidence. Missing
secondary values sort last; tasks with no valid evidence follow ranked tasks.
Ties preserve the incoming order. No earlier-run scores or durations contribute
to metric ranking. The existing ETA display may still use historical durations.

The scheduler does not move tasks between runs, datasets, feature sets,
hyperparameter modes, augmentation ratios, or original/augmented phases. These
boundaries preserve memory reuse, artifact ownership and dependencies. Sequential
execution reorders only pending slots and keeps cache-hit slots and canonical IDs
intact. Persistent workers retain their independent feature-owned queues; their
relative start and completion times are not globally ordered. Ensemble tasks stay
last and their estimator order is kept canonical. Custom/explicit feature modes
without compact metadata retain their canonical positions.

Ranking uses the cache snapshot when each dataset plan is constructed within a
run. It does not continuously rerank after each result. On an empty current-run
cache, the pending classifier order remains canonical. Restarting a partially
completed run may provide new ranking evidence. Logs beginning with
`[PENDING METRIC SORT]` identify the run, group, evidence source and chosen order.

This feature does not change split seeds, estimators, parameters, training
algorithms, metric computation, cache identities or eligibility for recovery.
It never uses a held-out metric to select a subset of experiments or tune an
estimator. As with any scheduling change, wall-clock, resource contention and
nondeterministic backend effects may differ; no production-scale numerical
identity or speedup is asserted.

## Validation

The focused tests exercise config/CLI precedence, current-run isolation, evidence
compatibility, tie-breakers, cache-hit slots, canonical IDs, sequential and
persistent dispatch adapters, and outer run ordering. Full-runtime integration
requires the normal project environment. The installer runs the focused tests,
Python compilation, structural verification, lint, and full pytest suite before
advancing the local branch and pushing.
