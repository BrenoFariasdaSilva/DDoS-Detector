# Local reviewer package

Version 1 freezes the CPU and analysis sources at
[9dc021ed](https://github.com/BrenoFariasdaSilva/DDoS-Detector/commit/9dc021ed9bd4051a94ea69a87b2664ea224146be).
The package builder itself is separate. Use it from a trusted, unmodified
checkout with the demo dependencies installed. Never run a verifier supplied
by an untrusted archive.

```sh
make reproduction-package
make reproduction-verify
make reproduction-verify ARGS='--reproduction-extract "~/review copy"'
```

For extraction use a new directory outside the checkout
without parent traversal. Use a private parent with no concurrent writers.
The first two commands write or read the same archive. Creation refuses an
existing file. A verification failure exits nonzero and requires manual
review. Never run code from an interrupted or failed extraction. Use a new
path for a retry. Follow [the bundled instructions](../Scripts/reviewer.md)
for locked offline installation, independent results-only replay, optional
tiny CPU training, expected counts and troubleshooting. Keep results and
environments outside the extracted tree.

## Controls

Explicit options override the selected YAML, then built-in values.
Pass `--config PATH` instead of the default `config.yaml`. Paths are local,
relative to the working directory or absolute, with home expansion.

| CLI | YAML | Default and constraint |
| --- | --- | --- |
| `--reproduction-archive` | `reproduction.archive` | `~/.local/state/ddos-detector/reviewer-v1.zip`, private ZIP outside checkout |
| `--reproduction-extract` | `reproduction.extract` | null, verify only. New directory outside checkout, separate from archive and provenance |
| `--enable-provenance`, `--disable-provenance` | `provenance.enabled` | true, boolean. Local attempts only |
| `--provenance-dir` | `provenance.directory` | null selects `~/.local/state/ddos-detector/provenance` |
| `--provenance-policy` | `provenance.policy` | compatibility or strict for provenance consumers. Package validation is always mandatory |

```yaml
reproduction:
  archive: ~/review copies/candidate.zip
  extract: ~/review copies/new
provenance:
  enabled: true
```

## Privacy and trust boundary

Only the [reviewed inventory](../Scripts/reviewer.sha256) and pinned instructions
are read as payload sources. The builder uses a fixed Makefile, clean YAML
and explicit source identity. It omits local options, account details,
filesystem metadata, timestamps, logs, screenshots, user exports, models,
hidden files and external references to data. The only permitted result is
a pinned synthetic CSV inside a deterministic stored ZIP. Source files
include modules needed to preserve analysis fingerprints even when a
particular trial does not import them. LICENSE and NOTICE retain attribution.
Third-party wheels are acquired separately.

The program checks source bytes and sensitive text indicators before creating
the final SHA256SUMS. It rejects unexpected content instead of modifying
scientific values. It reconstructs the canonical ZIP from trusted inputs
and compares every byte, including nested headers, payloads, permissions,
comments and trailers. This rejects even benign repacking. It never parses or
decompresses a supplied archive. Only after equality does it write trusted
bytes and check the exact resulting tree. The eight MiB input ceiling and
link checks also apply to supplied files. The ZIP digest identifies a byte
stream. It provides no signature. Keep the trusted checkout separate.

No upload is implemented. Manual review of licenses, source pins, privacy and
intended audience is required before any distribution. The indicator scan
alone cannot establish safety. To change scope, review a new source snapshot,
update the inventory and pins together and repeat both exercises. Never
automatically accept new checksums after a mismatch.

## Reviewing a new set of pins

Every PR touching a listed file, the bundled guide, inventory or package
builder requires independent pin review, including docstring-only edits.
Keep the source commit and the later commit recording approval distinct.

1. In a full trusted checkout, compare the proposed diff with the inventory
   on **both** sides of the change. Review additions, removals, renames and
   generated members. Review the exact bytes for privacy, licensing, scientific
   behavior and compatibility. A digest match alone cannot establish approval.
2. Commit the reviewed inputs first. Record the full commit ID. Compare each
   listed file with its blob at that revision. Have a separate reviewer confirm
   the paths, changes and SHA-256 values from the committed blobs. Stop on any
   unexpected difference. Never regenerate pins from the working tree.
3. In a separate commit on the same branch, update only reviewed entries in
   [the inventory](../Scripts/reviewer.sha256). Update `REVISION`, `INVENTORY`
   and, when applicable, `GUIDE` in [the builder](../utils/reviewer.py).
   `REVISION` identifies the committed input snapshot. `INVENTORY` hashes the
   exact inventory file and `GUIDE` hashes the bundled instructions. Update
   the source link above. Use a merge that retains the source commit in
   the history of main. A squash or rebase can discard that exact revision.
   For every builder change, independently verify its new SHA-256 digest
   and update its row in [the generated manifest](../Scripts/generated.sha256).
   Preserve the viewer pin unless separately reviewed. In
   [the evidence reader](../Scripts/generated_sources.py), set `_CURRENT_DIGEST`
   to the reviewed manifest digest and add its exact (viewer, builder) pair
   to `_STANDALONE`. Keep historical pairs and their constants unchanged.
4. Build twice in separate private locations using the commands above with
   distinct archive paths. Compare the complete ZIP bytes and independently
   confirm the reported digest, member list, nested results and `SOURCE.json`.
   Record the reviewed source ID, inventory digest and ZIP digest in
   [the current snapshot test](../tests/test_reviewer_pins.py). Preserve the
   earlier reference values and verify historical packages in their own
   trusted packaging checkout. Never add a fallback to the current verifier.
5. Run `python -W error -m pytest -q tests/test_reviewer_pins.py tests/test_reproduction.py tests/test_generated_sources.py`
   with local Git history and a Git version supporting `--no-lazy-fetch`.
   Missing objects block verification. Run `make check-docstrings` against
   the PR merge base and resolve any stale evidence. Repeat the offline exercises for
   affected packages. Record both commits, independent findings and validation
   in the PR. Require fresh independent review of the final diff. Repeat from
   the affected step after any further edit, including a rewritten source ID.

Keep packages private and remove temporary copies after verification.
On divergence, stop distribution and revert the source and pin changes together.
