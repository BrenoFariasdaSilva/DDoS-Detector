"""WGAN-GP sample quotas and generation count planning.

Entry-point adapters retain public signatures and resolve live dependencies at
call time. This module does not import the entry point or own its state.
"""


def calculate_generated_count_from_ratio(original_count, ratio, *, _runtime):
    """
    Calculate the synthetic sample count requested by a ratio.

    :param original_count: Source dataset row count.
    :param ratio: Requested generated-to-original ratio.
    :return: Deterministic synthetic sample count.
    """

    original_count_int = max(0, int(original_count))  # Normalize the source row count to a non-negative integer
    ratio_float = _runtime.safe_float(ratio, 0.0)  # Normalize the requested ratio to a float

    if original_count_int == 0:  # Return zero when no source rows exist
        return 0  # Preserve the empty-source invariant

    if not 0.0 <= ratio_float <= 1.0:  # Preserve percentage-mode semantics.
        raise ValueError("Percentage generation ratios must be within [0.0, 1.0]")  # Refuse unsupported ratios.
    return int(
        _runtime.math.floor(original_count_int * ratio_float)
    )  # Allocate the requested share without inventing samples for zero ratios.


def distribute_generated_counts_by_ratio(
    class_distribution, total_preprocessed, target_n, small_class_threshold, small_class_min_samples, *, _runtime
):
    """
    Allocate deterministic per-class synthetic counts that sum to the target.

    :param class_distribution: Dictionary mapping class labels to source counts.
    :param total_preprocessed: Total number of preprocessed source rows.
    :param target_n: Requested total number of synthetic rows.
    :param small_class_threshold: Source-count threshold for small-class minimums.
    :param small_class_min_samples: Minimum synthetic rows for small classes when feasible.
    :return: Dictionary mapping class labels to synthetic counts.
    """

    target_n_int = max(0, int(target_n))  # Normalize target count to a non-negative integer
    total_preprocessed_int = max(1, int(total_preprocessed))  # Normalize denominator for proportional allocation
    class_items = [
        (label, max(0, int(count))) for label, count in class_distribution.items()
    ]  # Normalize class counts for deterministic allocation

    if target_n_int == 0 or not class_items:  # Return zero allocation when no samples can be produced
        return {label: 0 for label, _count in class_items}  # Preserve labels while assigning zero synthetic rows

    base_counts = {label: 0 for label, _count in class_items}  # Initialize exact per-class allocation
    small_labels = [
        label for label, count in class_items if count < small_class_threshold
    ]  # Identify classes eligible for a small-class floor
    minimum_total = len(small_labels) * max(0, int(small_class_min_samples))  # Compute total floor demand

    if (
        small_labels and 0 < minimum_total <= target_n_int
    ):  # Apply small-class floors only when the requested target can support them
        for label in small_labels:  # Iterate over eligible small classes
            base_counts[label] = max(0, int(small_class_min_samples))  # Assign the configured small-class floor

    remaining = target_n_int - sum(base_counts.values())  # Compute remaining rows after feasible floors

    if remaining <= 0:  # Return floor allocation when it exactly consumes the target
        return base_counts  # Preserve exact target total after feasible floors

    raw_targets = {
        label: (count / total_preprocessed_int) * target_n_int for label, count in class_items
    }  # Compute proportional target shares
    residual_weights = {
        label: max(0.0, raw_targets[label] - base_counts[label]) for label, _count in class_items
    }  # Compute allocation weights after floors
    residual_weight_total = sum(residual_weights.values())  # Sum residual weights for proportional allocation

    if residual_weight_total <= 0.0:  # Fallback when floors exceed proportional raw shares
        residual_weights = {
            label: float(count) for label, count in class_items
        }  # Use source class counts as fallback weights
        residual_weight_total = sum(residual_weights.values())  # Recompute fallback weight total

    if residual_weight_total <= 0.0:  # Handle degenerate all-zero class counts
        first_label = class_items[0][0]  # Select the first stable class label
        base_counts[first_label] += remaining  # Assign all remaining rows deterministically
        return base_counts  # Return exact allocation for degenerate input

    fractional_parts = []  # Initialize fractional remainder storage
    allocated_remaining = 0  # Track rows allocated by integer floors

    for label, _count in class_items:  # Allocate integer floors for each class
        raw_remaining = (residual_weights[label] / residual_weight_total) * remaining  # Compute raw residual allocation
        floor_remaining = int(_runtime.math.floor(raw_remaining))  # Round residual allocation down deterministically
        base_counts[label] += floor_remaining  # Add integer residual allocation to class total
        allocated_remaining += floor_remaining  # Accumulate allocated residual rows
        fractional_parts.append(
            (raw_remaining - floor_remaining, str(label), label)
        )  # Store fractional part with stable tie-breaker

    rows_left = remaining - allocated_remaining  # Compute rows left after floor allocation
    fractional_parts.sort(
        key=lambda item: (-item[0], item[1])
    )  # Sort by largest remainder and stable label representation

    for index in range(rows_left):  # Distribute remaining rows by largest fractional remainder
        label = fractional_parts[index % len(fractional_parts)][2]  # Select class label for the remaining row
        base_counts[label] += 1  # Add one deterministic remainder row to the selected class

    return base_counts  # Return exact per-class synthetic row allocation


def compute_expected_samples_for_percentage(percent, args, config=None, *, _runtime):
    """
    Compute the expected number of generated samples when n_samples is given as a percentage.

    This reproduces the same small-class logic used during generation to ensure
    consistency between verification and generation steps.

    :param percent: Percentage value in decimal form (e.g., 1.0 for 100%)
    :param args: Runtime arguments (may include checkpoint, csv_path, label_col, feature_cols)
    :param config: Optional configuration dictionary
    :return: Expected total number of samples or None if undeterminable
    """

    try:
        if config is None:  # Use global config if not provided
            config = _runtime.CONFIG or _runtime.get_default_config()  # Load default configuration if necessary

        class_dist = None  # Initialize class distribution container

        if getattr(args, "checkpoint", None):  # If checkpoint path exists in args
            try:
                ck = _runtime.torch.load(args.checkpoint, map_location="cpu", weights_only=False)  # Load checkpoint
                class_dist = ck.get("class_distribution", None)  # Extract class distribution
            except Exception:
                class_dist = None  # Fallback if checkpoint loading fails

        if class_dist is None and getattr(args, "csv_path", None):  # If no checkpoint distribution available
            try:
                ds = _runtime.CSVFlowDataset(
                    args.csv_path,  # CSV dataset path
                    label_col=getattr(
                        args,
                        "label_col",
                        config.get("wgangp", {}).get("label_col", "Label"),
                    ),  # Resolve label column
                    feature_cols=getattr(args, "feature_cols", None),  # Optional feature columns
                )
                unique, counts = _runtime.np.unique(ds.labels, return_counts=True)  # Compute label counts
                class_dist = dict(zip([int(u) for u in unique.tolist()], counts.tolist()))  # Build distribution dict
            except Exception:
                class_dist = None  # Fallback if dataset loading fails

        if class_dist is None:  # If still undetermined
            return None  # Cannot compute expected value safely

        if (
            getattr(args, "label", None) is not None
        ):  # Respect an explicitly requested class during expected-count planning.
            requested_label = int(args.label)  # Normalize selected class identity.
            if requested_label not in class_dist:  # Reject a missing selected class.
                return None  # Avoid accepting an unrelated output as complete.
            return _runtime.calculate_generated_count_from_ratio(
                int(class_dist[requested_label]), percent
            )  # Use only the selected preprocessed class.
        return sum(
            _runtime.calculate_generated_count_from_ratio(int(count), percent) for count in class_dist.values()
        )  # Match the production per-class allocation exactly.

    except Exception as e:
        print(str(e))
        _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)
        raise


def resolve_expected_sample_count(args, config, *, _runtime):
    """
    Resolve the expected number of generated samples from configuration and args.

    :param args: Parsed arguments namespace with n_samples attribute.
    :param config: Configuration dictionary with generation settings.
    :return: Expected sample count as integer, or None if undeterminable.
    """

    try:  # Safely resolve requested n_samples
        requested = _runtime.safe_float(
            (
                getattr(args, "n_samples", None)
                if getattr(args, "n_samples", None) is not None
                else config.get("generation", {}).get("n_samples", 1.0)
            ),
            config.get("generation", {}).get("n_samples", 1.0),
        )  # Resolve requested n_samples safely
    except Exception:  # Fallback on resolution failure
        requested = config.get("generation", {}).get("n_samples", 1.0)  # Fallback
    expected_n: _runtime.Optional[int] = None  # Initialize expected sample count
    if requested <= 1.0:  # Percentage mode
        expected_n = _runtime.compute_expected_samples_for_percentage(requested, args, config)  # Compute expected
    else:  # Absolute mode
        try:  # Attempt integer conversion
            expected_n = int(requested)  # Absolute mode
        except Exception:  # Fallback if conversion fails
            expected_n = None  # Fallback if conversion fails
    return expected_n  # Return resolved expected sample count


def compute_generation_counts_and_labels(args, config, class_distribution, label_encoder, n_classes, *, _runtime):
    """
    Compute per-class counts and build the label array for generation.

    :param args: Parsed arguments namespace with n_samples and label.
    :param config: Configuration dictionary with generation thresholds.
    :param class_distribution: Dictionary mapping label indices to counts.
    :param label_encoder: Fitted LabelEncoder for inverse transforms.
    :param n_classes: Number of label classes for uniform sampling.
    :return: Tuple of (n_per_class, labels, n).
    """

    small_class_threshold = int(
        config.get("generation", {}).get("small_class_threshold", 100)
    )  # noqa: F841 - preserve legacy configuration coercion
    small_class_min_samples = int(
        config.get("generation", {}).get("small_class_min_samples", 10)
    )  # noqa: F841 - preserve legacy configuration coercion
    n_per_class = None  # Initialize per-class count dictionary
    args._last_selected_original_preprocessed_num_samples = (
        None  # Reset the percentage denominator before choosing the generation classes.
    )
    if args.n_samples <= 1.0:  # Percentage mode: generate percentage of original dataset size (1.0 == 100%)
        if class_distribution is None:  # If class distribution not available
            raise RuntimeError(
                "Percentage-based generation requires class_distribution in checkpoint or --csv_path to calculate it."
            )  # Raise error when class distribution missing

        total_preprocessed = int(
            sum(class_distribution.values())
        )  # Define the actual usable source population after GAN preprocessing.
        args._last_original_preprocessed_num_samples = (
            total_preprocessed  # Persist the correct source denominator for generated_ratio and output metadata.
        )
        if args.label is not None:  # Keep percentage generation class-specific when one class is selected.
            if args.label not in class_distribution:  # Verify the requested encoded class exists.
                raise ValueError(
                    f"Label {args.label} not found in training data class distribution"
                )  # Refuse missing conditioning labels.
            selected_counts = {
                args.label: class_distribution[args.label]
            }  # Restrict the source denominator to the chosen class.
        else:  # Generate the requested ratio independently for every available class.
            selected_counts = class_distribution  # Preserve the generator checkpoint's class distribution.
        args._last_selected_original_preprocessed_num_samples = int(
            sum(selected_counts.values())
        )  # Preserve the selected usable population as the notification denominator.
        n_per_class = {
            label: _runtime.calculate_generated_count_from_ratio(int(count), args.n_samples)
            for label, count in selected_counts.items()
        }  # Apply the requested ratio to each preprocessed class independently.
        target_n = sum(n_per_class.values())  # Resolve exact total after deterministic per-class rounding.
        print(
            f"{_runtime.BackgroundColors.CYAN}Generating {args.n_samples*100:.1f}% per original preprocessed class"
            f" ({target_n} of {sum(int(count) for count in selected_counts.values())} usable source"
            f" rows){_runtime.Style.RESET_ALL}"
        )  # Report per-class rather than raw-file ratio semantics.

        labels = []  # List to build label array
        for label, count in n_per_class.items():  # For each class
            labels.extend([label] * count)  # Repeat label by count
        labels = _runtime.np.array(labels, dtype=_runtime.np.int64)  # Convert to numpy int64 array
        n = len(labels)  # Total number of samples equals target_n

        print(
            f"{_runtime.BackgroundColors.GREEN}Total samples to generate:"
            f" {_runtime.BackgroundColors.CYAN}{n}{_runtime.Style.RESET_ALL}"
        )  # Print total sample count
        for label, count in n_per_class.items():  # Print per-class breakdown
            class_name = label_encoder.inverse_transform([label])[0]  # Get human-readable class name
            print(
                f"{_runtime.BackgroundColors.GREEN}  - Class '{class_name}':"
                f" {_runtime.BackgroundColors.CYAN}{count}{_runtime.BackgroundColors.GREEN}"
                f" samples{_runtime.Style.RESET_ALL}"
            )  # Print per-class count
    else:  # Absolute count mode: generate exact number of samples
        n = int(args.n_samples)  # Convert to integer
        print(f"{_runtime.BackgroundColors.CYAN}Generating {n} samples (absolute count){_runtime.Style.RESET_ALL}")
        if args.label is not None:  # If a specific label is requested
            labels = _runtime.np.array([args.label] * n, dtype=_runtime.np.int64)  # Create array of repeated label
        else:  # No specific label, sample uniformly across all classes
            labels = _runtime.np.random.randint(
                0, n_classes, size=(n,), dtype=_runtime.np.int64
            )  # Sample labels uniformly
    return (n_per_class, labels, n)  # Return per-class counts, label array, and total count
