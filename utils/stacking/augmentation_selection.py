"""Synthetic label encoding and deterministic class quota calculation.

Runtime collaborators are passed by the entry point to retain its policies and test seams.
"""

from fractions import Fraction as Rational
from heapq import heappop, heappush

NESTED_SELECTION = "nested_v1"

ALLOCATION_POLICIES = (
    "proportional",
    "uniform",
    "minority_only",
    "inverse_frequency",
    "sqrt_inverse_frequency",
    "target_count",
    "validation_difficulty",
    "synthetic_quality",
    "difficulty_quality",
)


class CandidateLabels:
    """Represent repeated string targets by immutable classes and mapped integer codes."""

    def __init__(self, values, codes):
        """Bind one exact string dictionary to the ordered row codes."""
        self.values = values
        self.codes = codes

    def __len__(self):
        """Count candidates without expanding their labels."""
        return len(self.codes)

    def __getitem__(self, positions):
        """Decode only the requested labels."""
        return self.values[self.codes[positions]]


def compact_labels(labels, *, np, pd, chunk=100000):
    """Dictionary-encode only low-cardinality, non-null string arrays without coercion."""
    if not labels.dtype.hasobject or not len(labels):
        return labels
    # Bound discovery even for an accidentally unique identifier column.
    classes = pd.Index(pd.unique(labels[:chunk]))
    if len(classes) > 65536:
        return labels
    codes = np.empty(len(labels), dtype=np.uint16)
    for start in range(0, len(labels), chunk):
        block = labels[start : start + chunk]
        if pd.api.types.infer_dtype(block, skipna=False) != "string" or pd.isna(block).any():
            return labels
        unseen = pd.Index(pd.unique(block)).difference(classes, sort=False)
        if len(classes) + len(unseen) > 65536:
            return labels
        if len(unseen):
            classes = classes.append(unseen)
        positions = classes.get_indexer(block)
        if (positions < 0).any():
            return labels
        codes[start : start + len(block)] = positions
    return CandidateLabels(classes.to_numpy(copy=False), codes)


def encode_known_synthetic_labels(labels, class_labels, *, np, pd):
    """Encode synthetic labels in original-training class order and mark classes absent from training.

    :param labels: Raw synthetic label values aligned with candidate rows.
    :param class_labels: Original-training LabelEncoder classes in encoded order.
    :return: Encoded synthetic labels, with -1 for labels absent from the original training classes.
    """

    class_positions = pd.Index(np.asarray(class_labels))  # Map each original-training class to its encoded position.

    if isinstance(labels, CandidateLabels):
        return np.asarray(class_positions.get_indexer(labels.values), dtype=np.int64)[labels.codes]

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


def _bounded_apportionment(weights: dict[int, Rational], caps: dict[int, int], budget: int) -> dict[int, int]:
    """Allocate highest averages with deterministic ties and a bulk exact initial allocation."""
    remaining = min(budget, sum(caps.values()))
    quotas = dict.fromkeys(weights, 0)
    active = {key: weight for key, weight in weights.items() if caps[key] and weight > 0}
    if not active or not remaining:
        return quotas

    # Saturate capped classes at the continuous solution before assigning any discrete remainders.
    while active:
        scale = remaining / sum(active.values(), start=Rational(0))
        saturated = [key for key, weight in active.items() if weight * scale >= caps[key]]
        if not saturated:
            break
        for key in saturated:
            quotas[key] = caps[key]
            remaining -= caps[key]
            del active[key]

    queue: list[tuple[Rational, int]] = []
    for key, weight in active.items():
        quotas[key] = int(weight * scale)
        remaining -= quotas[key]
        heappush(queue, (-weight / (quotas[key] + 1), key))
    while queue and remaining:
        _, key = heappop(queue)
        quotas[key] += 1
        remaining -= 1
        if quotas[key] < caps[key]:
            heappush(queue, (-weights[key] / (quotas[key] + 1), key))
    return quotas


def _class_scores(options: dict, field: str, classes: dict[int, str]) -> dict[int, Rational]:
    scores = options.get(field)
    if not isinstance(scores, dict):
        raise ValueError(f"augmentation_allocation.{field} must map original class labels to scores")
    normalized = {str(label): score for label, score in scores.items()}
    parsed = {}
    for key, label in classes.items():
        try:
            score = Rational(str(normalized[label]))
        except (KeyError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"augmentation_allocation.{field} needs a finite score for class {label!r}") from exc
        if not 0 <= score <= 1:
            raise ValueError(f"augmentation_allocation.{field} scores must be between zero and one")
        parsed[key] = score
    return parsed


def _quota_limit(options: dict, field: str, default: int, minimum: int = 0) -> int:
    value = options.get(field, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"augmentation_allocation.{field} must be an integer greater than or equal to {minimum}")
    return value


def allocate_policy_quotas(
    original_counts: dict[int, int],
    available_counts: dict[int, int],
    ratio: float,
    options: dict,
    class_labels=None,
) -> tuple[dict[int, int], dict[int, int]]:
    """Return requested and supply-constrained class quotas in the original encoded class order."""
    policy = options.get("policy", "proportional")
    if policy not in ALLOCATION_POLICIES:
        raise ValueError(f"Unknown augmentation allocation policy: {policy!r}")
    counts = {key: count for key, count in sorted(original_counts.items()) if count > 0}
    if not counts:
        raise ValueError("Training augmentation requires at least one real training observation")
    budget = round(Rational(str(ratio)) * sum(counts.values()))
    smallest, largest = min(counts.values()), max(counts.values())
    maximum = _quota_limit(options, "max_per_class", budget)
    minimum = _quota_limit(options, "min_per_class", 0)
    target = _quota_limit(options, "target_count", largest, minimum=1) if policy == "target_count" else largest
    if "max_per_class" in options and minimum > maximum:
        raise ValueError("augmentation_allocation.min_per_class cannot exceed max_per_class")
    try:
        cap_ratio = Rational(str(options.get("max_synthetic_to_real", 1)))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("augmentation_allocation.max_synthetic_to_real must be a finite positive number") from exc
    if cap_ratio <= 0:
        raise ValueError("augmentation_allocation.max_synthetic_to_real must be positive")

    classes = {key: str(class_labels[key]) if class_labels is not None else str(key) for key in counts}
    difficulty = (
        _class_scores(options, "validation_f1", classes)
        if policy in ("validation_difficulty", "difficulty_quality")
        else {}
    )
    quality = (
        _class_scores(options, "synthetic_quality", classes)
        if policy in ("synthetic_quality", "difficulty_quality")
        else {}
    )
    weights = {}
    caps = {}
    for key, count in counts.items():
        weight = Rational(1)
        cap = min(maximum, int(cap_ratio * count))
        if policy == "proportional":
            weight = Rational(count)
        elif policy == "inverse_frequency":
            weight = Rational(1, count)
        elif policy == "sqrt_inverse_frequency":
            weight = Rational(str(1 / count**0.5))
        elif policy == "minority_only" and count > smallest:
            cap = 0
        elif policy == "target_count":
            cap = min(cap, max(0, target - count))
            weight = Rational(max(0, target - count))
        if difficulty:
            weight *= max(Rational(1, 100), 1 - difficulty[key]) / count
        if quality:
            weight *= quality[key]
        weights[key] = weight
        caps[key] = cap if weight else 0

    def apportion(capacities):
        guaranteed = _bounded_apportionment(
            weights, {key: min(minimum, cap) for key, cap in capacities.items()}, budget
        )
        remainder = _bounded_apportionment(
            weights,
            {key: cap - guaranteed[key] for key, cap in capacities.items()},
            budget - sum(guaranteed.values()),
        )
        return {key: guaranteed[key] + remainder[key] for key in counts}

    requested = apportion(caps)
    actual = apportion({key: min(cap, available_counts.get(key, 0)) for key, cap in caps.items()})
    return requested, actual
