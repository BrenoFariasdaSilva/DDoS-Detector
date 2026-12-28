# Reading ablation figures

Run `make ablation` to include PNG and SVG figures. Pass `ARGS="--no-plots"`
to omit them. Open the current snapshot described in the
[report guide](../architecture/README.md#locate-a-complete-report).
The manifest maps each panel to its table, metric, group and one-based rows.

The illustrations below use the fixed rendering fixtures in
[the figure tests](../../tests/test_ablation_figures.py). Their values exercise
layout and eligibility rules. They do not describe a dataset or experiment.

## Contributions

![Dense example with twelve negative changes](contribution.png)

Each row shows the candidate minus the reference. Circles denote nonnegative
values and diamonds denote negative values. Check the preferred direction on
the axis before interpreting the sign. The right column gives the estimate,
matching grade and pair count. Categorical previews show up to twelve rows
in table order. Refer to the full table for the remaining values.

## Sensitivity

![Equal changes across thirty augmentation settings](sensitivity.png)

The horizontal axis uses observed augmentation ratios. A flat sequence is a
useful rendering check. The panel draws no interpolated line across untested
conditions. Doses must share the same classifier, evidence grade, baseline
ratio and exact reference observations. Each study and metric uses the largest available eligible panel
by record count, with ties resolved by input order. Distinct Pareto cohorts
and optimization histories remain separate.

## Intervals

![Example of a six-source interval spanning zero](interval.png)

Here the point represents the mean across independent sources. The horizontal
segment shows the bootstrap interval, and the count refers to sources.
The interval can include zero even when the point estimate is positive.
No interval is drawn without an eligible statistical result.
