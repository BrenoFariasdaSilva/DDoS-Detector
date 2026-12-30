# Local reviewer package

Version 1 freezes the CPU and analysis sources at
[ad9ff704](https://github.com/BrenoFariasdaSilva/DDoS-Detector/commit/ad9ff704795b574de0c3a6f0a929b93d90187d4a).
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
