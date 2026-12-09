"""Optional differentiable generator losses in the fitted flow encoding."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

MMD_BATCH_LIMIT = 128


@dataclass(frozen=True)
class ClassConsistencyReference:
    """Immutable fitted linear head and standardized encoded-feature coordinates."""

    coefficients: torch.Tensor
    intercept: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    class_position: int


def fit_class_consistency_references(
    features: torch.Tensor, class_indexes: dict[int, np.ndarray], seed: int, device: torch.device
) -> dict[int, ClassConsistencyReference]:
    """Fit on bounded distinct real encoded observations with balanced class weights."""
    rng = np.random.default_rng(seed + 157)
    supported = {label: rows for label, rows in sorted(class_indexes.items()) if len(rows) >= 8}
    if len(supported) < 2:
        return {}
    indexes = [rng.choice(rows, size=min(512, len(rows)), replace=False) for rows in supported.values()]
    selected = features[np.concatenate(indexes)].numpy()
    labels = np.repeat(np.array(list(supported)), [len(rows) for rows in indexes])
    model = LogisticRegression(class_weight="balanced", random_state=seed, max_iter=1000)
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(selected)
        model.fit(scaler.transform(selected), labels)

    def frozen(values) -> torch.Tensor:
        return torch.as_tensor(values, device=device, dtype=torch.float32)

    coefficients = frozen(model.coef_)
    intercept = frozen(model.intercept_)
    if len(supported) == 2:
        coefficients = torch.cat((torch.zeros_like(coefficients), coefficients))
        intercept = torch.cat((torch.zeros_like(intercept), intercept))
    center, scale = frozen(scaler.mean_), frozen(scaler.scale_)
    return {
        int(label): ClassConsistencyReference(coefficients, intercept, center, scale, position)
        for position, label in enumerate(model.classes_)
    }


def class_consistency_loss(fake: torch.Tensor, reference: ClassConsistencyReference) -> torch.Tensor:
    """Differentiate through generated encoded inputs while the fitted head is frozen."""
    logits = torch.nn.functional.linear(
        (fake.float() - reference.center) / reference.scale, reference.coefficients, reference.intercept
    )
    return -torch.log_softmax(logits, dim=1)[:, reference.class_position].mean()


@dataclass(frozen=True)
class MMDReference:
    """Fixed class reservoir and RBF kernel statistics in standardized coordinates."""

    values: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    bandwidth: torch.Tensor
    within: torch.Tensor
    capped_spread: torch.Tensor


def _bounded_spread(values: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    distances = torch.pdist(values)
    return (distances / radius).clamp_max(1).mean()


def _mean_rbf(distances: torch.Tensor, bandwidth: torch.Tensor) -> torch.Tensor:
    squared = distances.square()
    kernels = [torch.exp(squared / (-2 * bandwidth * factor)).mean() for factor in (0.5, 1.0, 2.0)]
    return torch.stack(kernels).mean()


@torch.no_grad()
def fit_mmd_reference(real: torch.Tensor) -> MMDReference:
    """Fit a bounded reference with a median-distance kernel and a scale floor for near-constant features."""
    values = real.float()
    center = values.mean(dim=0)
    scale = values.std(dim=0, unbiased=False).clamp_min(0.25)
    normalized = (values - center) / scale
    distances = torch.cdist(normalized, normalized, compute_mode="donot_use_mm_for_euclid_dist")
    pairs = torch.triu_indices(len(values), len(values), offset=1, device=values.device)
    bandwidth = distances[pairs[0], pairs[1]].square().median().clamp_min(0.25)
    capped_spread = (distances[pairs[0], pairs[1]] / bandwidth.sqrt()).clamp_max(1).mean()
    return MMDReference(normalized, center, scale, bandwidth, _mean_rbf(distances, bandwidth), capped_spread)


def fit_class_mmd_references(
    features: torch.Tensor, class_indexes: dict[int, np.ndarray], seed: int, device: torch.device
) -> dict[int, MMDReference]:
    """Build fixed class inputs from distinct real rows without altering the sampler or global RNG."""
    rng = np.random.default_rng(seed + 439)
    result = {}
    for class_id, indices in sorted(class_indexes.items()):
        if len(indices) >= 8:
            chosen = rng.choice(indices, size=min(MMD_BATCH_LIMIT, len(indices)), replace=False)
            real = features[torch.as_tensor(chosen, dtype=torch.long)].to(device)
            result[class_id] = fit_mmd_reference(real)
    return result


def multivariate_mmd_loss(fake: torch.Tensor, reference: MMDReference) -> torch.Tensor:
    """Evaluate the biased, nonnegative MMD-squared estimate against the fixed real reservoir."""
    normalized = (fake.float() - reference.center) / reference.scale
    fake_distances = torch.cdist(normalized, normalized, compute_mode="donot_use_mm_for_euclid_dist")
    cross_distances = torch.cdist(normalized, reference.values, compute_mode="donot_use_mm_for_euclid_dist")
    within = _mean_rbf(fake_distances, reference.bandwidth)
    between = _mean_rbf(cross_distances, reference.bandwidth)
    return (within + reference.within - 2 * between).clamp_min(0)


def collapsed_spread_loss(fake: torch.Tensor, reference: MMDReference) -> torch.Tensor:
    """Penalize insufficient typical real-class separation, capping each pair's influence."""
    values = (fake.float() - reference.center) / reference.scale
    return (reference.capped_spread - _bounded_spread(values, reference.bandwidth.sqrt())).clamp_min(0).square()
