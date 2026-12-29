# Ablation Studies in the Research Dashboard

Select **Ablation Studies** in the Dashboard menu. Start with **All datasets**
to see combined or relocated reports. For a local dataset, choose its scope
and then select a report. Use **Refresh result inventory** after publishing
a new snapshot. The page never starts an experiment or rebuilds a report.

The examples use the dashboard test fixture. The [light view](../dashboards/ablation-light.webp)
and [dark view](../dashboards/ablation-dark.webp) show the same observed values.
Use **Evidence and provenance** to inspect the snapshot and dataset digests.
Open **Source Files** for file-level checksums. The dashboard verifies file
contents against their manifest as it reads them. This integrity check does
not authenticate the publisher.

## Read a comparison

1. Select **Effects** and one metric. The chart displays the first eligible
   rows in table order. Hover to see the comparison and matching grade.
2. Narrow the selection using the available dimensions. A signed difference
   is the candidate value minus the reference. Check the metric direction.
   For grade B, some matching evidence is missing. Avoid causal conclusions.
3. Match the [chart and table on a narrow screen](../dashboards/ablation-mobile.webp)
   by source row. A source row can supply more than one metric.
4. Open [Publication exports](../dashboards/ablation-export.webp) to prepare
   the filtered CSV and LaTeX bundle. The table widget has separate display
   controls. They do not change the chart or the filtered publication bundle.
   Original files retain the complete published scope and may include paths.

## Check an unusual result

| Page state | What to check |
| --- | --- |
| [No reports](../dashboards/ablation-empty.webp) | Check the scope, report root and current pointer. |
| [Insufficient evidence](../dashboards/ablation-insufficient.webp) | Inspect Study Availability, Run Coverage and Missing Experiments. |
| [Potentially stale](../dashboards/ablation-stale.webp) | Check missing or newer source files. The automatic timestamp check covers at most 1,000 recorded files and cannot detect every change or addition. |
| [Partial report](../dashboards/ablation-partial.webp) | The selected table is verified. Check the warning for unavailable auxiliary evidence. |
| [Unavailable report](../dashboards/ablation-error.webp) | Check the pointer, manifest and file digests. For large tables, select a narrower export. |

## Explore a report

Use **Overview** for all published tables. **Dataset Analysis** and
**Component Contributions** focus on individual studies. **Cross-Dataset
Analysis** exposes the compatibility audit and directional comparisons.
**Statistical Evidence** includes eligible pooled estimates, rank comparisons,
heterogeneity and sensitivity. **Computational Efficiency** compares recorded
costs. Check **Experimental Coverage** and **Scientific Eligibility** before
interpreting missing comparisons. The menu only lists tables exported for the
selected report. Choose the combined report for shared designs.

Publish JSON for interactive scientific plots. CSV-only publications retain
table access. Filters depend on the recorded columns. Membership of a dataset,
source or paired run selects a complete estimate and preserves its denominator.
No filtering reruns a statistical test. Charts use up to 24 display rows.
The contribution map uses the first matching metric, grade and compatibility
group. A blank cell means the source estimate was unavailable.

## Browse a large table

The ordinary limits remain 32 MiB and 50,000 rows, with a 4 MiB manifest.
For oversized Effects, the page starts with Study Availability where possible.
Select Effects to verify the entire preferred file against its SHA-256 digest
and build a disposable SQLite index on temporary disk. Only one table is
indexed per session. The first read and full-text searches may take time.
The index rejects changed files. Refresh after a publication change.

- Use **Filter the full table** for exact matches or search across serialized
  records. Each menu lists up to 100 values. Search folds ASCII case.
- Each page contains up to 100 source rows and 8 MiB of serialized evidence.
  Charts and filtered downloads use that page. Source row numbers are one-based.
- Indexing accepts files up to 2 GiB, two million rows, 512 columns and
  1 MiB per record. Allow room for the index and temporary SQLite files.
  If a limit is reached, export fewer studies or metrics into a separate output.
- **Publication Exports** prepares verified originals within the ordinary
  byte limit. For larger files, use `make ablation-verify` with the same
  dataset and output options, then copy the indicated snapshot file locally.

## Inspect execution and storage

**Resource Consumption** uses the selected publication's execution history.
Choose the combined report if a dataset has no local history. Select an
execution to inspect stage, dataset and storage tables. CPU and RAM trends
require exported samples and show at most 500 points. Peaks can miss spikes.

**Snapshot History** compares generations, evidence counts and fingerprints
by settings section. **Storage and Retention** verifies discovered dependencies
across the results root and previews the current configuration. Verification
reads all snapshot files and can take time. The view supports up to 256 report
roots and 512 generations. Missing dependencies or invalid inventories can
prevent a reliable preview. Confirm reclaimable bytes with
`make ablation-cleanup-dry-run` using the publication's original scope.
The dashboard cannot delete, pin or change a generation.

See the [report layout](../architecture/README.md#locate-a-complete-report)
and [static figure guide](figures.md).

## Screen examples

These examples use controlled fixtures. Repeated rows exercise pagination
and do not represent additional experimental evidence.

| View | Examples |
| --- | --- |
| Navigation | [Earlier desktop](explore-previous.webp), [earlier mobile](explore-previous-mobile.webp), [overview](explore-overview.webp) |
| Comparisons | [Light](explore-contributions.webp), [dark](explore-contributions-dark.webp), [eligibility](explore-eligibility.webp), [mobile](explore-mobile-dark.webp) |
| Operations | [Resources](explore-resources.webp), [storage](explore-storage.webp), [history](explore-history.webp) |
| Large table | [Indexing](explore-indexing.webp), [ready](explore-indexed.webp), [search](explore-filtered.webp), [mobile](explore-mobile.webp) |
| Diagnostics | [Partial](explore-partial.webp), [empty](explore-empty.webp), [invalid](explore-error.webp) |
