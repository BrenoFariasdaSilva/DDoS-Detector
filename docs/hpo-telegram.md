# Telegram notifications for hyperparameter optimization

The active standalone HPO grid search (`hyperparameters_optimization.py` →
`utils/hpo_search.py`) now reports durable progress through the existing
`telegram_bot.py` outbound queue. The existing terminal logs and fold-level
progress remain unchanged. No new package or inbound listener is required.

## Configuration

Use the shared top-level section of the YAML selected by `--config`, including
custom dataset YAMLs such as `config.latam.yaml`:

```yaml
telegram:
  enabled: true
  verify_env: true
  progress_pct: 10
```

Omitted settings use these defaults. `enabled: false` disables all HPO Telegram
notifications, including fatal errors. `verify_env: true` checks the project-root
`.env` before setup; setting it to false skips that preliminary check, but the
existing Telegram bot still needs `.env` with `TELEGRAM_API_KEY` and `CHAT_ID`.
`progress_pct` accepts an integer from 0 to 100. Zero disables intermediate
milestones, not lifecycle notifications. Invalid types or ranges are rejected
at configuration validation. No CLI changes are required.

## Events and semantics

- Startup: timestamp, process title, requested feature strategies and classifier
  count; dataset and CSV transitions; feature representation and feature count.
- Search recovery: completed durable trials and pending trials per classifier,
  with dataset, CSV, feature strategy and classifier position in the schedule.
- Trial progress: a notification only when a new configured percentage block is
  crossed by a successfully written trial. On resume, recovered trials are
  included in the initial count and their old milestones are not replayed. A
  small grid may cross multiple blocks at once; one actual-count alert is sent.
- Finalization: fitting/exporting the winning model or reusing a verified
  existing export. Completing CV trials is not equivalent to completing HPO.
- Classifier completion: mean weighted CV F1 (not held-out test F1), number of
  trials, elapsed wall time and confirmation after the results CSV is written.
- Run completion, keyboard interruption or fatal error after bot setup. Fatal
  alerts contain the exception type and a pointer to the local log; tracebacks
  remain local and are not duplicated by nested exception handlers.

Each outbound message uses the existing host/OS/script prefix plus a short
execution ID. Only the search coordinator emits events, including when trial
workers run in parallel. Progress is based on durable trials rather than folds;
there can be a long gap while an expensive trial or final fit runs. No ETA is
invented. The shared outbound queue may wait on another sender or the Telegram
API; delivery is best-effort, and queued retries use existing transport rules.
The HPO observer catches ordinary notification failures, not `KeyboardInterrupt`.
Missing credentials or bot initialization failure leave training enabled.

No new runtime control commands, polling, cache formats, model parameters,
folds, feature representations, scoring, tie breaking or artifact identities
are introduced. An already running Python process does not acquire the new
integration until a subsequent launch. Abrupt termination (SIGKILL, OOM or host
loss) cannot guarantee a final notification. Earlier argument/configuration
errors, before bot setup, remain local diagnostics.

## Offline regression checks

```bash
python -m pytest -q tests/test_hpo_telegram_progress.py \
  tests/test_hpo_telegram_cli.py tests/test_hpo_feature_sets.py \
  tests/test_lstm_hpo.py tests/test_shared_classifiers.py \
  tests/test_process_name_cli_coverage.py
```

The entry-point tests use mocked delivery; they do not need Telegram credentials
or send live messages. They require the framework's normal Telegram dependencies.
