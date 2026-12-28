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

When Effects exceeds the row or file limit, the page opens Study Availability
if exported. Choose a smaller study table or publish a narrower selection
such as `--studies augmentation --metrics accuracy` to a separate output parent.
See [desktop](../dashboards/ablation-large-after.webp) and
[mobile](../dashboards/ablation-large-mobile.webp) views. The
[previous view](../dashboards/ablation-large-before.webp) showed a generic error.

The dashboard uses the existing limits of 32 MiB per data file and 50,000
rows per table. The manifest has a separate 4 MiB limit. Open the
[report guide](../architecture/README.md#locate-a-complete-report) for
the snapshot layout and the [figure guide](figures.md) for static charts.
