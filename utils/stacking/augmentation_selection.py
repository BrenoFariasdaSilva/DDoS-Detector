"""Synthetic label encoding and deterministic class quota calculation.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""


def encode_known_synthetic_labels(labels, class_labels, *, np, pd):
    """Encode synthetic labels in original-training class order and mark classes absent from training.

    :param labels: Raw synthetic label values aligned with candidate rows.
    :param class_labels: Original-training LabelEncoder classes in encoded order.
    :return: Encoded synthetic labels, with -1 for labels absent from the original training classes.
    """

    class_positions = pd.Index(np.asarray(class_labels))  # Map each original-training class to its encoded position.

    # Use exact label identity and -1 for unusable synthetic classes.
    return np.asarray(class_positions.get_indexer(np.asarray(labels)), dtype=np.int64)


def allocate_synthetic_class_quotas(original_counts, available_counts, ratio, *, Fraction, math):
    """Allocate class-proportional synthetic quotas with exact largest-remainder rounding.

    :param original_counts: Original training rows per encoded class.
    :param available_counts: Usable synthetic rows per encoded class.
    :param ratio: Requested synthetic-to-original-training ratio.
    :return: Per-class synthetic quotas and the common ratio actually applied to every class.
    """

    effective_ratio = Fraction(float(ratio))  # Represent the requested ratio exactly.
    # Limit the common ratio by every class's synthetic supply.
    for class_index, original_count in original_counts.items():
        if int(original_count) > 0:  # Ignore classes without original training rows.
            # Keep every class quota within its available synthetic rows.
            effective_ratio = min(
                effective_ratio, Fraction(int(available_counts.get(class_index, 0)), int(original_count))
            )

    # Exact proportional synthetic targets per class.
    ideal = {class_index: effective_ratio * int(count) for class_index, count in original_counts.items()}
    # Whole synthetic rows guaranteed to every class.
    quotas = {class_index: int(math.floor(value)) for class_index, value in ideal.items()}
    # Rows still needed to reach the rounded total target.
    remaining = int(round(effective_ratio * sum(int(count) for count in original_counts.values()))) - sum(
        quotas.values()
    )
    # Rank largest fractional remainders with class-order tie breaking.
    order = sorted(ideal, key=lambda class_index: (-(ideal[class_index] - quotas[class_index]), class_index))

    for class_index in order[: max(0, remaining)]:  # Assign each remaining row to one largest-remainder class.
        quotas[class_index] += 1  # Round this class quota upward.

    return quotas, effective_ratio  # Return exact quotas and the applied common ratio.
