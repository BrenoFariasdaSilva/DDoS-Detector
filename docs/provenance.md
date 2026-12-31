# Experiment provenance

Scientific producers record local observations by default. The Make targets
`main`, `dataset_converter`, `dataset_descriptor`, `stacking`, `stacking-full`,
`extratrees`, `pca`, `rfe`, `genetic_algorithm`, `wgangp` and
`hyperparameters_optimization` forward the same controls through `ARGS`.
Help and inspection modes do not start a run. The supervisor records the
worker's attempt once, even when it restarts the worker after a failure.

| CLI | YAML | Default and scope |
| --- | --- | --- |
| `--enable-provenance` or `--disable-provenance` | `provenance.enabled` | Boolean, true even for old profiles. Mutually exclusive. |
| `--provenance-dir PATH` | `provenance.directory` | A dedicated local directory. A null value selects `~/.local/state/ddos-detector/provenance`. Relative paths use the launch directory. |
| `--provenance-policy compatibility` or `--provenance-policy strict` | `provenance.policy` | Compatibility by default. Applies to verification of existing records. |

Explicit CLI flags override the selected YAML profile, including explicit false.
Omitted options leave YAML in control. A profile can contain the following block.

```yaml
provenance:
  enabled: true
  directory: null
  policy: compatibility
```

## Inspect a store

These commands read existing evidence without starting an experiment, loading
models or contacting a service. Use the same profile or directory as the producer.

```bash
make provenance-verify
make provenance-verify ARGS='--config config.yaml --provenance-dir "review records" --provenance-policy strict'
```

The JSON summary counts attempts, records and outcomes. Compatibility reports
unknown when evidence is absent, partial, interrupted or unfinished. Strict
requires at least one attempt and every attempt must be completed or cached,
bound to its start, with an entry script digest, digested input and output,
consistent cache counts and no missing or truncated observations. An interrupted
attempt remains visible after a successful restart. Both policies reject corruption,
conflicts and unsupported schema versions. The verifier returns nonzero on
rejection. Make also reports a failing target for invalid configuration.

Verification checks **record integrity and coverage**. It cannot authenticate the
author, detect a complete malicious replacement, rehash external files by path,
or prove train/test independence. Those checks require independent evidence.
Keep manifests private until reviewed. The default directory is outside the
checkout. Use a POSIX filesystem supporting hard links, directory descriptors
and durable synchronization. Parent traversal and symlinks are rejected. On
unsupported non-POSIX systems the producer reports unavailability and continues
without capture. Verification there returns a failure.

## What the records mean

Schema 1 places `started.json` and `final.json` under
`<logical_id>/<attempt_id>/`. The logical ID hashes the producer and the
inherited boot or OOM execution identity, or a fresh identifier for an
independent invocation. Each attempt has a fresh random ID. Scientific cache
keys are separate. The start records UTC time, the entry script digest,
available Git execution revision and dirty state, Python, platform, CPU count,
selected dependency versions and a limited projection of scientific YAML and
CLI values. The effective projection resolves recognized producer overrides.
Unobserved defaults, dynamic hardware adjustments and unavailable package or
original training revisions must be treated as unknown.

Each file wraps a canonical JSON record and its SHA-256. Publication writes a
private temporary file, synchronizes it and links the finished inode once.
The final record binds the start digest. A normal entry-module return on
Python 3.12 signals completion. A local return event avoids editing scripts
whose source bytes determine recovery. If no monitoring slot is available,
the outcome stays unknown. An exceptional exit can leave an interrupted
record. A hard exit can leave only the start. Completion describes the
invocation and does not certify that every planned configuration ran.

| Observation | Interpretation |
| --- | --- |
| Input and output | SHA-256 of the file observed at the stated boundary. A declared input is the requested file, not proof of consumption. For some producers the observed output is a published digest receipt or metadata companion. |
| Stacking | File snapshots, ordered predictor digest, train/test index counts and ordered digests, observed seed, accepted cache hits and available result snapshots. Indices refer to the local frame. |
| HPO | Source, row, fold, experiment and parameter digests plus the trial budget, recovered count and refit decision. See [selection records](tuning.md#reuse-and-evidence). A validated replay of all studies can be cached. Partial replay records recovered trials and retains a completed outcome on success. |
| Generation and selection | When available, generator settings, ordered training positions, encoded input, quotas and publication digests. Stacking records the ratio, seed and selected positions by digest, including observations from feature workers. [Quality and source checks](augmentation.md) remain mandatory. |

Membership hashes use length-prefixed values in order. Rows, raw feature names,
arbitrary arguments, environment variables and paths are excluded. File hashing
uses at most 1 MiB per read. At most 4,096 observations are retained per
attempt, with omissions counted. There is no background crawl. Snapshot hashes
do not prove that an external file remained unchanged outside the observation.

## Historical results

Disabling capture needs no writable store. It skips optional hashes and manifest
publication. The verifier can still inspect previously saved evidence. A missing
manifest never forces ordinary training, partitions a cache or changes a result
schema. Existing checkpoint checks and generator receipts remain in force.
A current lookup cannot establish the revision that originally trained a model.
Use strict verification only for analyses that require matching evidence.

### Unset targets in historical recovery

The dataset configuration once represented an unset stacking target as an
explicit null and elsewhere omitted the field. Those spellings do not affect
the GA split, Extra Trees ranking or descriptor. During lookup these producers
try the exact current configuration first, then its equivalent unset spelling.
The alternate lookup never applies to a named target. Hybrid GA snapshots
still require the expected source, software, manifest checksums and array
identities. New writes use the requested spelling and leave older files intact.

### Reviewing cross-run source identities

The [recovery reader](../utils/oom_artifact.py) looks up an exact pair of
script basename and raw SHA-256 digest. An unknown pair retains its raw
digest. A reviewed pair resolves directly to the scientific identity that
owns the compatible results. A path in another directory with the same
basename and bytes has the same identity. This lookup never authorizes
execution or proves that a file came from a trusted location.

For every PR changing a mapped script or its identity calculation, including
a documentation edit, complete these steps before merging.

1. Compare the base and final committed bytes. Record the full revisions,
   basenames, raw digests and resolved scientific identities. Trace callers,
   imports and configuration. Check whether documentation is read at runtime.
   Compare numerical outputs, splits, random draw order, saved formats and
   ownership using trusted, isolated fixtures appropriate to the change.
2. Have an independent reviewer verify the exact diff and evidence. Stop if
   equivalence is uncertain. A matching syntax tree alone cannot authorize
   reuse. Preserve distinct identities for changes to fitting or sampling,
   including the historical PCA and RFE selector boundaries.
3. For a verified equivalent edit, add only the final basename and raw
   digest to `_SCIENTIFIC_SOURCE_COMPATIBILITY`. Map directly to the prior
   resolved identity. Retain earlier entries. Never chain aliases, substitute
   wildcards or normalize source text. Keep artifact checksums, live launch
   checks, GA semantic identities and reviewer package pins independent.
4. Review the [expected pairs](../tests/test_reviewed_source_identities.py)
   and historical assertions in [the compatibility tests](../tests/test_recovery_source_compatibility.py).
   Update only the affected current expectations. Preserve the historical
   fixture constants. Independently confirm the digest of the sorted JSON
   triples before changing the map expectation. Never refresh it automatically.
5. Compare checkpoint reads before and after the edit. Test a wrong basename,
   an unknown hash, changed code and corrupt output. Run
   `python -W error -m pytest -q tests/test_reviewed_source_identities.py tests/test_recovery_source_compatibility.py tests/test_legacy_recovery_identities.py tests/test_live_launch_guards.py`
   with local Git history and support for `--no-lazy-fetch`. Repeat review and
   verification if any input changes. Revert a faulty alias with the source
   change and retain the original artifacts.
