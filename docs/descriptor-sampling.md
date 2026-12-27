# Reading descriptor t-SNE results

Use the current run's `Dataset_Description/TSNE_sampling_summary.csv` and its
`metadata` paths. Individual files use `Data_Separability` beside the CSV.
Pooled binary and multiclass records live under `Data_Separability/groups`
at the first input root. Configured output subdirectories override these defaults.
A successful process can include unavailable or skipped projections.

## Scientific contract

Set `dataset_descriptor.tsne_variability_percent` to a number greater than 0 and
at most 100. The default is 95. The command line takes precedence, for example
`make dataset_descriptor ARGS="--dataset-tsne --tsne-variability-percent 97.5"`.
Both 2D and 3D titles show the requested per-class variance agreement.
The target describes the sample before projection. It makes no claim about
variance explained by t-SNE. The sampling JSON and summary record the target
separately from measured agreement. Changing it requires rechecking the sample
and regenerating the plots. A target of 100 requires zero measured error.

For each observed class, compute the vector of feature population variances
(ddof 0) divided componentwise by the complete cleaned population's feature
variances (use divisor 1 for zero). Compare the corresponding selected-row
vector with the **same** divisors. Divide the sum of absolute component
differences by the sum of the reference vector. Every class must have
error ≤ (100 − target percentage) / 100, which defaults to 0.05. An exact match has zero error, including an all-constant class
or a singleton census. A nonzero difference with zero reference cannot pass.
Agreement is one minus this error. This check cannot certify joint distributions,
mean agreement, class prevalence, classifier performance or embedding quality.

The descriptor removes unusable rows before measuring moments. The optional
`--tsne-drop-empty-columns` retry applies to zero-row inputs with fully missing
predictors. Pooling intersects eligible fields and verifies labels before
mapping. Binary and multiclass are separate populations of labels. Multiclass
requires at least three observed categories. Both 2D and 3D use the same
accepted observations and sample scaling. Large projections can share the
existing approximate neighbor graph. Fitting still uses t-SNE.

[UGR'16](https://nesg.ugr.es/nesg-ugr16/) reports anomalies even during
calibration. Neither a blacklist match nor the absence of a known attack label
establishes a binary target. The UGR-16 pooled binary path stays unavailable
even with a benign allowlist. Record categories as observed in other modes.
A reviewed, exhaustive category mapping with evidence for every category would
be needed to change this. [CAIDA 2007](https://www.caida.org/catalog/datasets/ddos-20070804_dataset/)
describes a filtered trace. Its description cannot label individual converted
records. Require an aligned target column. No pseudo-labels are derived.

## Search and trade-offs

1. Within each tier, scan fixed reduction blocks for counts and stable running
   moments. Replay once for seeded uniform pools, feature extremes and joint tails.
   Compare ordered feature and label digests. The original proportional pools
   draw up to three times the rounded-up tier quota. For underrepresented groups
   reserve a separate pool up to an equal share of the tier (rounded up to a
   multiple of three, capped by population), plus bounded extremes. This keeps
   the original random sequence intact and permits small-class censuses.
2. Try Hamilton largest remainders, resolving ties in first-seen order. Probe
   geometric, interpolated and feature-period sizes as applicable. Stop at
   the first passing tested allocation, preferring proportional representation.
   `minimum_sample_bound` and `quota_infeasible` describe **only this path**.
3. If it fails, try the requested size raised to minimum coverage, then the
   tier cap. Reserve one row per constant class and two per varying class.
   Freeze deficient classes at their floors and reapportion remaining seats
   proportionally. At most nine rounds per size prioritize the largest measured
   relative errors, raising floors toward doubled coverage or a small census.
   Where possible try the next multiple of one plus peak squared deviation
   divided by class variance for the limiting feature. For a sparse binary flag
   this estimates the period needed to represent one occurrence. Before
   transferring more than sqrt(current size)/2 seats, probe smaller
   floors at one extra row, 1.5 times the quota rounded down and twice
   the quota, stopping at the first measured pass below the proposal.
   These class-only tests appear in `floor_probes`. Before displacing
   passing classes, grow the total to fund the proposed floor
   at population prevalence when feasible. Otherwise grow to the tier
   cap if the increase exceeds sqrt(current size)/2, the upper bound on
   a binomial count standard deviation. This is a distortion heuristic,
   independent of the variance acceptance test. Stop when
   no floor can grow, a pool is insufficient, or a candidate passes.
4. Start from squared-radius strata, try targeted and random variance-reducing
   swaps (256 steps at most, stop after 12 stalls), then up to two additional
   seeded draws within disjoint strata on fallback. Recompute actual moments
   in source order. Compare class alternatives by error then standardized
   mean displacement (`mean_shift`, Euclidean norm when measured). For failed
   global candidates minimize worst error, then total variation of class
   shares (half the sum of absolute deviations), then rows, retaining the
   first exact tie. No monotonicity or global optimality is assumed.

The method deliberately selects on moments. Radius strata reduce dependence
on input order but do not remove selection bias. Swaps can alter correlations
and tail frequencies. Inspect signed share deviations and feature errors.
A constrained plot shows sampled counts. Use population counts for prevalence.
A failed search only describes tested candidates. Never treat `best_size`
as an accepted count on a skip.

The configured tier ceiling is the smaller of 2,000,000 rows and the byte
allowance (default 24,576 MiB) divided by `8192 + 192 * predictor_count`,
rounded down. This estimate includes fixed graph and width-dependent array
workspace. Start at up to 150,000 rows, then double toward the ceiling.
Each expansion rebuilds pools and rechecks moments. Live workspace is also
limited to a quarter of available host memory including visible cgroup v2
headroom. The working set discounts inactive file cache after subtracting
dirty and writeback pages when those counters are available. An unaffordable tier is deferred to keep replay deterministic.
These estimates and pressure checks do not impose a hard process RSS cap.
Allow for imports, native libraries, concurrent jobs and plotting memory.

## Audit and replay

`adaptive-v2` stores the seed, tier attempts, best candidate, class counts,
shares and limiting features in sampling JSON. Decode `positions_zlib_base64`
using Base64 then zlib into little-endian signed 64-bit integers. These are
zero-based ordinals in the ordered cleaned stream (sorted resolved paths for
groups). Equal-valued records at different positions remain distinct. Verify
the uncompressed SHA-256, source identity, ordered positions and plot hashes.
File reordering can change selection. Completed JSON commits a pair of views.
Ignore interrupted staging and older files. Each verified projection updates the CSV before the next begins. The CSV distinguishes generated
from reused results. The original generating record remains unchanged on reuse.
Explicit retry can retain compatible historical proportional checkpoints
under their own stricter verification and original identity.

Run `MPLBACKEND=Agg python -m Scripts.descriptor_benchmark rare` in the project
environment. Repeat in fresh processes for balanced, limiting, tails and
impossible. Seed 42, initial 128, cap 320, 300 iterations, one job, 256 MiB
workspace. The benchmark includes streaming statistics and both renders when
accepted. Peak process RSS includes imports. Compare by copying the benchmark
script into a separate export of revision 9b3a330a with the same dependencies.
The single-spike fixture cannot reproduce one in 1,000 with at most 320 rows.
The benchmark is synthetic and cannot predict production success.
