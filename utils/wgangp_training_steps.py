"""WGAN-GP batch-level training operations.

Entry-point adapters retain public signatures and resolve live dependencies at
call time. This module does not import the entry point or own its state.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from utils.wgangp_training_objectives import (
    MMD_BATCH_LIMIT,
    class_consistency_loss,
    collapsed_spread_loss,
    multivariate_mmd_loss,
)


@dataclass
class FidelityStepDiagnostics:
    """Count contributions on each update and retain losses at the normal log interval."""

    sample_losses: bool
    classes: dict[str, int] = field(default_factory=dict)
    rows: dict[str, int] = field(default_factory=dict)
    losses: dict[str, Any] = field(default_factory=dict)
    dedicated_rows: int = 0

    def observe(self, name, rows, loss):
        """Count one class and optionally retain its detached loss."""
        self.classes[name] = self.classes.get(name, 0) + 1
        self.rows[name] = self.rows.get(name, 0) + rows
        if self.sample_losses:
            detached = loss.detach()
            self.losses[name] = self.losses[name] + detached if name in self.losses else detached

    def normalize(self, names, denominator):
        """Use the class-averaging denominator of the differentiated objective."""
        for name in names:
            if name in self.losses:
                self.losses[name] = self.losses[name] / denominator


class FidelityEpochDiagnostics:
    """Aggregate fixed counters and sampled losses without per-update device reads."""

    def __init__(self, args, config, n_classes, *, _runtime):
        self._runtime = _runtime
        self._dedicated_size = _runtime.resolve_fidelity_batch_size(config)
        self._lambda_gp = args.lambda_gp
        self._critic_steps = args.critic_steps
        balanced = _runtime.resolve_training_class_sampler_policy(config) == "balanced_batch"
        self._max_minibatch_rows = -(-args.batch_size // n_classes) if balanced else args.batch_size
        self._specs = fidelity_objective_specs(args, config, _runtime=_runtime)
        weight, _, references = self._specs["moment"]
        if not getattr(args, "_mixed_numeric_feature_count", 0):
            self._specs["moment"] = (weight, 8, {})
        self._specs["categorical"] = (weight, 1, references if getattr(args, "_mixed_categorical_groups", []) else {})
        self._batches = self._loss_samples = self._adversarial_rows = self._dedicated_rows_max = 0
        self._active: Counter[str] = Counter()
        self._class_contributions: Counter[str] = Counter()
        self._generated_rows: Counter[str] = Counter()
        self._loss_counts: Counter[str] = Counter()
        self._loss_sums: dict[str, float] = {}

    def record(self, diagnostics, adversarial_rows, G, D, scalars):
        """Count one completed generator update and its critic updates."""
        self._batches += 1
        self._adversarial_rows += adversarial_rows
        self._dedicated_rows_max = max(self._dedicated_rows_max, diagnostics.dedicated_rows)
        self._active.update(diagnostics.classes.keys())
        self._class_contributions.update(diagnostics.classes)
        self._generated_rows.update(diagnostics.rows)
        if not diagnostics.sample_losses:
            return
        torch = self._runtime.torch
        for name, model in (("generator", G), ("critic", D)):
            norms = [
                torch.linalg.vector_norm(p.grad.detach(), dtype=torch.float64)
                for p in model.parameters()
                if p.grad is not None
            ]
            if norms:
                diagnostics.losses[f"{name}_gradient_norm"] = torch.stack(norms).norm()
        values = torch.stack(list(diagnostics.losses.values())).cpu().tolist()
        sampled = dict(zip(diagnostics.losses, values))
        loss_D, loss_G, gp, d_real, d_fake = scalars
        sampled.update(critic=loss_D, generator_total=loss_G, gradient_penalty=gp, wasserstein=d_real - d_fake)
        sampled["weighted_gradient_penalty"] = self._lambda_gp * gp
        self._loss_samples += 1
        for name, value in sampled.items():
            self._loss_counts[name] += 1
            self._loss_sums[name] = self._loss_sums.get(name, 0.0) + value

    def report(self, epoch, step, opt_G, opt_D):
        """Build a JSON-compatible record without changing the legacy metric arrays."""
        means = {name: value / self._loss_samples for name, value in self._loss_sums.items()}
        objectives = {}
        for name, (weight, minimum, references) in self._specs.items():
            eligible = len(references) if weight else 0
            active_steps = self._active[name]
            fallback = bool(
                not self._dedicated_size
                and weight
                and (
                    (name == "moment" and not self._runtime.V61_REFERENCE_MOMENTS)
                    or (name == "correlation" and not self._runtime.V6_REFERENCE_CORRELATIONS)
                )
            )
            if not weight:
                status = "disabled"
            elif active_steps:
                status = "active"
            elif not eligible and not fallback:
                status = "unavailable_reference"
            elif not self._dedicated_size and self._max_minibatch_rows < minimum:
                status = "insufficient_generated_rows"
            else:
                status = "inactive"
            mean = means.pop(name, None)
            objectives[name] = {
                "status": status,
                "reference_policy": "minibatch_fallback" if fallback else "fixed_reference" if eligible else None,
                "weight": weight,
                "eligible_reference_classes": eligible,
                "minimum_generated_rows": minimum,
                "active_steps": active_steps,
                "activation_frequency": active_steps / self._batches,
                "class_contributions": self._class_contributions[name],
                "generated_rows_in_contributions": self._generated_rows[name],
                "sampled_active_steps": self._loss_counts[name],
                "mean_sampled_unweighted_loss": mean,
                "mean_sampled_weighted_loss": weight * mean if mean is not None else None,
            }
        return {
            "schema_version": 1,
            "epoch": epoch + 1,
            "end_step": step,
            "mean_adversarial_batch_rows": self._adversarial_rows / self._batches,
            "dedicated_rows_per_class": self._dedicated_size,
            "max_dedicated_rows_per_update": self._dedicated_rows_max,
            "optimizer_updates": {"generator": self._batches, "critic": self._batches * self._critic_steps},
            "learning_rates": {
                "generator": [float(group["lr"]) for group in opt_G.param_groups],
                "critic": [float(group["lr"]) for group in opt_D.param_groups],
            },
            "nonfinite_events": 0,  # A nonfinite update fails before it can be recorded as completed.
            "loss_samples": self._loss_samples,
            "mean_sampled_losses": means,
            "objectives": objectives,
        }


def execute_discriminator_training_steps(
    G, D, opt_D, scaler, real_x, labels, device, args, config, n_classes, epoch, step, *, _runtime
):
    """
    Execute multiple discriminator training steps with gradient penalty.

    :param G: Generator model for producing fake samples.
    :param D: Discriminator model to train.
    :param opt_D: Discriminator optimizer.
    :param scaler: AMP gradient scaler (may be None).
    :param real_x: Tensor of real features on device.
    :param labels: Tensor of integer labels on device.
    :param device: Torch device for tensor allocation.
    :param args: Parsed arguments namespace with critic_steps, batch_size, latent_dim, lambda_gp.
    :param config: Configuration dictionary for gradient penalty computation.
    :param n_classes: Number of label classes for conditional generation.
    :param epoch: Current zero-based epoch index.
    :param step: Current zero-based global training step.
    :return: Tuple of (loss_D, gp, d_real_score, d_fake_score) as tensors.
    """

    loss_D = _runtime.torch.tensor(0.0, device=device)  # Initialize discriminator loss
    gp = _runtime.torch.tensor(0.0, device=device)  # Initialize gradient penalty
    d_real_score = _runtime.torch.tensor(0.0, device=device)  # Initialize real score tracker
    d_fake_score = _runtime.torch.tensor(0.0, device=device)  # Initialize fake score tracker
    # Real input and label tensors do not change during the five critic updates.
    # The previous critic's post-step validation already guarantees finite D parameters
    # and optimizer state before the following critic; avoid rescanning them beforehand.
    first_component = "discriminator[1]"
    _runtime.require_finite_tensor_group(
        [("real_samples", real_x), ("labels", labels)], args, epoch + 1, step + 1, first_component
    )
    _runtime.require_finite_model_state(D, "parameters", args, epoch + 1, step + 1, first_component)
    scan_optimizer = _runtime.should_scan_optimizer_state(config, step)
    if scan_optimizer:
        _runtime.require_finite_optimizer_state(opt_D, "discriminator_optimizer[1]", args, epoch + 1, step + 1)
    for critic_step in range(args.critic_steps):  # Train discriminator multiple steps
        component = f"discriminator[{critic_step + 1}]"  # Name current critic update for diagnostics
        with (
            _runtime.torch.no_grad(),
            _runtime.autocast(device.type, enabled=bool(getattr(args, "use_amp", False))),
        ):  # Avoid building generator gradient graphs during critic-only updates.
            z = _runtime.torch.randn(
                args.batch_size, args.latent_dim, device=device
            )  # Sample noise for discriminator step
            fake_x = G(z, labels).detach()  # Generate fake samples and detach for discriminator
        forward_checks = [
            ("generated_samples", fake_x)
        ]  # No optimizer update is allowed before validating all forward intermediates.
        with _runtime.autocast(
            device.type, enabled=False
        ):  # Keep complete critic objective and backward graph in full precision
            if config.get("training", {}).get("coalesce_critic_forwards", False):
                d_real, d_fake = D(real_x.float(), labels, fake_x.float())
            else:
                d_real = D(real_x.float(), labels)
                d_fake = D(fake_x.float(), labels)
            forward_checks.extend([("real_scores", d_real), ("fake_scores", d_fake)])
            gp = _runtime.gradient_penalty(
                D,
                real_x.float(),
                fake_x.float(),
                labels,
                device,
                config,
                args,
                epoch + 1,
                step + 1,
                component,
                finite_checks=forward_checks,
            )  # Compute complete gradient penalty in full precision
            loss_D = (
                d_fake.float().mean() - d_real.float().mean() + args.lambda_gp * gp
            )  # Calculate full-precision WGAN-GP discriminator loss
        forward_checks.append(("loss", loss_D))
        _runtime.require_finite_tensor_group(
            forward_checks, args, epoch + 1, step + 1, component
        )  # One synchronization before backward; all prior checks retained.
        del forward_checks  # Release temporary tensor references before backward.
        opt_D.zero_grad(set_to_none=True)  # Reset discriminator gradients to None for reduced memory overhead
        loss_D.backward()  # Backpropagate complete full-precision critic objective
        _runtime.require_finite_model_state(
            D, "gradients", args, epoch + 1, step + 1, component, gradients=True
        )  # Reject invalid discriminator gradients before optimizer execution
        opt_D.step()  # Update discriminator parameters with unscaled full-precision gradients
        _runtime.require_finite_model_state(
            D, "parameters", args, epoch + 1, step + 1, component
        )  # Reject invalid discriminator parameters immediately after update
        if scan_optimizer:
            _runtime.require_finite_optimizer_state(
                opt_D, f"discriminator_optimizer[{critic_step + 1}]", args, epoch + 1, step + 1
            )
        if not _runtime.experiment_enabled("critic_metrics") or critic_step + 1 == args.critic_steps:
            d_real_score = d_real.mean()  # Store average real score
            d_fake_score = d_fake.mean()  # Store average fake score
    return loss_D, gp, d_real_score, d_fake_score  # Return discriminator training results


def class_conditional_moment_loss(real_x, fake_x, labels, *, _runtime, diagnostics=None):
    """Differentiable per-class moment matching on mixed numerical/one-hot feature representations.

    Compute separate moments for each class to avoid rewarding an incorrect class mixture.
    Small batches are skipped rather than comparing unreliable moments.
    """
    objective = fake_x.new_zeros((), dtype=_runtime.torch.float32)
    groups = 0
    real = real_x.detach().float()
    fake = fake_x.float()
    for class_id in _runtime.torch.unique(labels):
        selected = labels == class_id
        count = int(selected.sum())
        if count < 8:
            continue
        reference = real[selected]
        synthesized = fake[selected]
        reference_mean = reference.mean(dim=0)
        reference_std = _runtime.torch.sqrt(reference.var(dim=0, unbiased=False) + 1e-6)
        synthetic_mean = synthesized.mean(dim=0)
        synthetic_std = _runtime.torch.sqrt(synthesized.var(dim=0, unbiased=False) + 1e-6)
        # Avoid exploding gradients for genuinely rare binary features and constant real columns.
        scale = reference_std.clamp(min=0.5).detach()
        class_loss = ((synthetic_mean - reference_mean) / scale).square().mean() + (
            (synthetic_std - reference_std) / scale
        ).square().mean()
        if diagnostics is not None:
            diagnostics.observe("moment", count, class_loss)
        objective = objective + class_loss
        groups += 1
    if diagnostics is not None:
        diagnostics.normalize(("moment",), groups)
    return objective / groups if groups else objective


def class_conditional_correlation_loss(real_x, fake_x, labels, *, _runtime, diagnostics=None):
    """Match off-diagonal feature correlations within each sufficiently sampled class.

    Excludes constant real features; the independent moment loss handles variance collapse.
    Uses detached real reference statistics to keep the critic's real batch out of gradients.
    """
    objective = fake_x.new_zeros((), dtype=_runtime.torch.float32)
    groups = 0
    real, fake = real_x.detach().float(), fake_x.float()
    for class_id in _runtime.torch.unique(labels):
        selected = labels == class_id
        count = int(selected.sum())
        if count < 16:
            continue
        reference = real[selected]
        synthesized = fake[selected]
        reference_std = reference.std(dim=0, unbiased=False)
        features = reference_std > 0.05
        if int(features.sum()) < 2:
            continue
        reference = reference[:, features]
        synthesized = synthesized[:, features]
        r_centered = reference - reference.mean(0, keepdim=True)
        f_centered = synthesized - synthesized.mean(0, keepdim=True)
        r_normalized = r_centered / (r_centered.square().mean(0, keepdim=True) + 1e-4).sqrt()
        f_normalized = f_centered / (f_centered.square().mean(0, keepdim=True) + 1e-4).sqrt()
        r_corr = r_normalized.T @ r_normalized / len(reference)
        f_corr = f_normalized.T @ f_normalized / len(synthesized)
        upper = _runtime.torch.triu_indices(r_corr.size(0), r_corr.size(1), offset=1, device=r_corr.device)
        class_loss = (f_corr[upper[0], upper[1]] - r_corr[upper[0], upper[1]]).square().mean()
        if diagnostics is not None:
            diagnostics.observe("correlation", count, class_loss)
        objective = objective + class_loss
        groups += 1
    if diagnostics is not None:
        diagnostics.normalize(("correlation",), groups)
    return objective / groups if groups else objective


def fidelity_objective_specs(args, config, *, _runtime):
    """Resolve enabled weights, generated-row minima and distinct real-reference support."""
    training = (config or {}).get("training", {})
    numeric_count = getattr(args, "_mixed_numeric_feature_count", 0)
    categorical = getattr(args, "_mixed_categorical_groups", [])
    quantile_minimum = 16 if _runtime.resolve_training_class_sampler_policy(config or {}) == "balanced_batch" else 32
    specs = {
        "moment": (
            0.10,
            8 if numeric_count else 1,
            _runtime.V61_REFERENCE_MOMENTS if numeric_count or categorical else {},
        ),
        "correlation": (2.0, 16, _runtime.V6_REFERENCE_CORRELATIONS),
        "quantile": (0.15, quantile_minimum, _runtime.V64_REFERENCE_NUMERIC_QUANTILES if numeric_count else {}),
    }
    result = {}
    for objective, (default_weight, minimum, references) in specs.items():
        key = f"{objective}_fidelity_weight"
        weight = float(training.get(key, default_weight))
        if not _runtime.np.isfinite(weight) or weight < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        result[objective] = (weight, minimum, references)
    optional = _runtime.resolve_optional_generator_weights(config or {})
    if "mmd_fidelity_weight" in optional:
        result["mmd"] = (optional["mmd_fidelity_weight"], 8, _runtime.MMD_REFERENCES)
    if "diversity_fidelity_weight" in optional:
        result["diversity"] = (optional["diversity_fidelity_weight"], 8, _runtime.MMD_REFERENCES)
    if "classification_fidelity_weight" in optional:
        result["classification"] = (
            optional["classification_fidelity_weight"],
            8,
            _runtime.CLASS_CONSISTENCY_REFERENCES,
        )
    return result


def report_fidelity_eligibility(args, config, n_classes, balanced_minimum, *, _runtime):
    """Explain unavailable or structurally inactive objectives before updating the models."""
    dedicated_size = _runtime.resolve_fidelity_batch_size(config)
    balanced = _runtime.resolve_training_class_sampler_policy(config) == "balanced_batch"
    available_max = -(-args.batch_size // n_classes) if balanced else args.batch_size
    for objective, (weight, minimum, references) in fidelity_objective_specs(args, config, _runtime=_runtime).items():
        if not weight:
            status = "disabled"
        elif not references:
            status = "unavailable_reference"
            if not dedicated_size and objective in {"moment", "correlation"}:
                status += " (historical minibatch fallback, when applicable)"
        elif dedicated_size:
            if dedicated_size < minimum:
                raise ValueError(
                    f"training.fidelity_batch_size={dedicated_size} cannot activate {objective}; "
                    f"use at least {minimum} dedicated generated rows per class"
                )
            status = "dedicated_rotation"
        elif available_max < minimum:
            status = "insufficient_generated_rows (use --fidelity-batch-size 32 for dedicated batches)"
        elif balanced and balanced_minimum >= minimum:
            status = "guaranteed_minibatch_support"
        else:
            status = "variable_minibatch_support"
        print(
            f"[TRAINING] Fidelity {objective}: {status} | eligible_classes={len(references)}/{n_classes} | "
            f"generated_minimum={minimum} | adversarial_batch={args.batch_size} | dedicated_rows={dedicated_size}"
        )


def dedicated_fidelity_loss(G, device, args, config, step, reference_cache, *, _runtime, diagnostics=None):
    """Evaluate each applicable objective on one deterministically rotated real-reference class per update."""
    rows = _runtime.resolve_fidelity_batch_size(config)
    specs = fidelity_objective_specs(args, config, _runtime=_runtime)
    selected = {}
    for objective, (weight, minimum, references) in specs.items():
        if weight and references:
            if rows < minimum:
                raise ValueError(f"Dedicated {objective} fidelity requires at least {minimum} generated rows")
            classes = sorted(references)
            selected[objective] = classes[step % len(classes)]
    if not selected:
        return _runtime.torch.zeros((), dtype=_runtime.torch.float32, device=device)

    classes = sorted(set(selected.values()))
    labels = _runtime.torch.tensor(classes, device=device, dtype=_runtime.torch.long).repeat_interleave(rows)
    if diagnostics is not None:
        diagnostics.dedicated_rows = len(labels)
    indexes = _runtime.torch.arange(len(labels), device=device).reshape(len(classes), rows)
    class_rows = dict(zip(classes, indexes))
    noise = _runtime.torch.randn(len(labels), args.latent_dim, device=device)
    # Class-homogeneous estimates should use the running statistics used at inference.
    # Retain training-mode categorical gradients and leave adversarial BatchNorm statistics untouched.
    batch_norm = [module for module in G.modules() if isinstance(module, _runtime.torch.nn.BatchNorm1d)]
    training_modes = [module.training for module in batch_norm]
    try:
        for module in batch_norm:
            module.eval()
        with _runtime.autocast(device.type, enabled=bool(getattr(args, "use_amp", False))):
            fake_x, log_probability_features = G(noise, labels, return_log_probabilities=True)
    finally:
        for module, training in zip(batch_norm, training_modes):
            module.train(training)

    loss = fake_x.new_zeros((), dtype=_runtime.torch.float32)
    for objective, class_id in selected.items():
        weight, minimum, references = specs[objective]
        targets = {class_id: references[class_id]}
        if objective == "moment":
            value = _runtime.class_reference_moment_loss(
                fake_x,
                labels,
                targets,
                log_probability_features,
                getattr(args, "_mixed_categorical_groups", []),
                class_rows=class_rows,
                reference_cache=reference_cache,
                diagnostics=diagnostics,
            )
        elif objective == "correlation":
            value = _runtime.class_reference_correlation_loss(
                fake_x, labels, targets, class_rows=class_rows, reference_cache=reference_cache, diagnostics=diagnostics
            )
        elif objective == "quantile":
            value = _runtime.class_reference_numeric_quantile_loss(
                fake_x,
                labels,
                targets,
                getattr(args, "_mixed_numeric_feature_count", 0),
                minimum_class_rows=minimum,
                class_rows=class_rows,
                reference_cache=reference_cache,
                diagnostics=diagnostics,
            )
        else:
            bounded_rows = class_rows[class_id][:MMD_BATCH_LIMIT]
            objective_losses: dict[str, Callable[..., Any]] = {
                "mmd": multivariate_mmd_loss,
                "diversity": collapsed_spread_loss,
                "classification": class_consistency_loss,
            }
            value = objective_losses[objective](fake_x[bounded_rows], targets[class_id])
            if diagnostics is not None:
                diagnostics.observe(objective, len(bounded_rows), value)
        loss = loss + weight * value
    return loss


def minibatch_generator_loss(
    g_loss,
    fake_x,
    log_probability_features,
    gen_labels,
    real_labels,
    real_x,
    args,
    config,
    reference_cache,
    host_labels,
    *,
    _runtime,
    diagnostics=None,
):
    """Retain historical conditional regularization for checkpoints with minibatch objectives."""
    class_rows = (
        (
            _runtime.prepare_fidelity_class_rows(gen_labels, host_labels)
            if host_labels is not None and real_labels is not None
            else _runtime.prepare_fidelity_class_rows(gen_labels)
        )
        if _runtime.V61_REFERENCE_MOMENTS
        or _runtime.V6_REFERENCE_CORRELATIONS
        or _runtime.V64_REFERENCE_NUMERIC_QUANTILES
        else None
    )
    moment_weight = float((config or {}).get("training", {}).get("moment_fidelity_weight", 0.10))
    if not _runtime.np.isfinite(moment_weight) or moment_weight < 0:
        raise ValueError("moment_fidelity_weight must be finite and nonnegative")
    if moment_weight and real_x is not None:
        if real_labels is None or real_x.shape != fake_x.shape:
            raise ValueError("Moment matching requires aligned real features and labels")
        if _runtime.V61_REFERENCE_MOMENTS:
            g_loss = g_loss + moment_weight * _runtime.class_reference_moment_loss(
                fake_x,
                gen_labels,
                _runtime.V61_REFERENCE_MOMENTS,
                log_probability_features,
                getattr(args, "_mixed_categorical_groups", []),
                class_rows=class_rows,
                reference_cache=reference_cache,
                diagnostics=diagnostics,
            )  # Match category probabilities without imposing one-hot minibatch variance.
        else:
            g_loss = g_loss + moment_weight * _runtime.class_conditional_moment_loss(
                real_x, fake_x, gen_labels, diagnostics=diagnostics
            )
    corr_weight = float((config or {}).get("training", {}).get("correlation_fidelity_weight", 2.0))
    if not _runtime.np.isfinite(corr_weight) or corr_weight < 0:
        raise ValueError("correlation_fidelity_weight must be finite and nonnegative")
    if corr_weight and real_x is not None:
        if real_labels is None or real_x.shape != fake_x.shape:
            raise ValueError("Correlation matching requires aligned real features and labels")
        stable_targets = _runtime.V6_REFERENCE_CORRELATIONS
        if stable_targets:
            g_loss = g_loss + corr_weight * _runtime.class_reference_correlation_loss(
                fake_x,
                gen_labels,
                stable_targets,
                class_rows=class_rows,
                reference_cache=reference_cache,
                diagnostics=diagnostics,
            )
        else:
            g_loss = g_loss + corr_weight * _runtime.class_conditional_correlation_loss(
                real_x, fake_x, gen_labels, diagnostics=diagnostics
            )
    quantile_weight = float((config or {}).get("training", {}).get("quantile_fidelity_weight", 0.15))
    if not _runtime.np.isfinite(quantile_weight) or quantile_weight < 0:
        raise ValueError("quantile_fidelity_weight must be finite and nonnegative")
    if quantile_weight and _runtime.V64_REFERENCE_NUMERIC_QUANTILES:
        numeric_feature_count = int(getattr(args, "_mixed_numeric_feature_count", 0))
        quantile_minimum = (
            16 if _runtime.resolve_training_class_sampler_policy(config or {}) == "balanced_batch" else 32
        )
        g_loss = g_loss + quantile_weight * _runtime.class_reference_numeric_quantile_loss(
            fake_x,
            gen_labels,
            _runtime.V64_REFERENCE_NUMERIC_QUANTILES,
            numeric_feature_count,
            minimum_class_rows=quantile_minimum,
            class_rows=class_rows,
            reference_cache=reference_cache,
            diagnostics=diagnostics,
        )  # Preserve the old 32-row requirement for legacy training.
    return g_loss


def execute_generator_training_step(
    G,
    D,
    opt_G,
    scaler,
    device,
    args,
    n_classes,
    epoch,
    step,
    real_labels=None,
    real_x=None,
    config=None,
    reference_cache=None,
    host_labels=None,
    *,
    _runtime,
    diagnostics=None,
):
    """
    Execute a single generator training step.

    :param G: Generator model to train.
    :param D: Discriminator model for scoring fake samples.
    :param opt_G: Generator optimizer.
    :param scaler: AMP gradient scaler (may be None).
    :param device: Torch device for tensor allocation.
    :param args: Parsed arguments namespace with batch_size and latent_dim.
    :param n_classes: Number of label classes for conditional generation.
    :param epoch: Current zero-based epoch index.
    :param step: Current zero-based global training step.
    :param real_labels: Real batch labels used to align conditional objectives.
    :param real_x: Encoded real batch for fallback distribution targets.
    :param config: Active training weights with default fallbacks.
    :return: Generator loss tensor.
    """

    _runtime.require_finite_model_state(
        G, "parameters", args, epoch + 1, step + 1, "generator"
    )  # Reject invalid generator parameters before backward execution
    if _runtime.should_scan_optimizer_state(config, step):
        _runtime.require_finite_optimizer_state(opt_G, "generator_optimizer", args, epoch + 1, step + 1)
    with _runtime.autocast(
        device.type, enabled=bool(getattr(args, "use_amp", False))
    ):  # Enable resolved BF16 AMP for generator training
        z = _runtime.torch.randn(args.batch_size, args.latent_dim, device=device)  # Sample noise for generator step
        gen_labels = (
            real_labels
            if real_labels is not None
            else _runtime.torch.randint(0, n_classes, (args.batch_size,), device=device)
        )  # Align conditioning with real critic classes
        fake_x, log_probability_features = G(
            z, gen_labels, return_log_probabilities=True
        )  # Share one forward pass between hard adversarial samples and categorical frequency expectations.
    with _runtime.autocast(device.type, enabled=False):  # Keep critic scoring in FP32 during generator training
        fake_scores = D(fake_x.float(), gen_labels)  # Preserve differentiability through the precision conversion
    _runtime.require_finite_tensor_group(
        [("generated_samples", fake_x), ("fake_scores", fake_scores)], args, epoch + 1, step + 1, "generator"
    )  # Validate before fidelity/backward in one synchronization.
    g_loss = -fake_scores.float().mean()  # Calculate generator loss with full-precision reduction
    if diagnostics is not None and diagnostics.sample_losses:
        diagnostics.losses["generator_adversarial"] = g_loss.detach()
    if _runtime.resolve_fidelity_batch_size(config or {}):
        g_loss = g_loss + dedicated_fidelity_loss(
            G, device, args, config, step, reference_cache, _runtime=_runtime, diagnostics=diagnostics
        )
    else:
        _runtime.resolve_optional_generator_weights(config or {})  # Require a dedicated batch for optional objectives.
        g_loss = minibatch_generator_loss(
            g_loss,
            fake_x,
            log_probability_features,
            gen_labels,
            real_labels,
            real_x,
            args,
            config,
            reference_cache,
            host_labels,
            _runtime=_runtime,
            diagnostics=diagnostics,
        )
    _runtime.require_finite_tensor(
        g_loss, "loss", args, epoch + 1, step + 1, "generator"
    )  # Reject invalid generator loss before backward execution
    opt_G.zero_grad(set_to_none=True)  # Reset generator gradients to None for reduced memory overhead
    if scaler is not None:  # If using mixed precision
        scaler.scale(g_loss).backward(inputs=tuple(G.parameters()))  # Backpropagate only into generator leaves
        scaler.unscale_(opt_G)  # Unscale generator gradients before finite validation
        _runtime.require_finite_model_state(
            G, "gradients", args, epoch + 1, step + 1, "generator", gradients=True
        )  # Reject invalid generator gradients before optimizer execution
        scaler.step(opt_G)  # Update generator parameters with scaled gradients
        scaler.update()  # Update scaler for next iteration
    else:  # Standard precision
        g_loss.backward(
            inputs=tuple(G.parameters())
        )  # Propagate through the critic without accumulating its unused parameter gradients
        _runtime.require_finite_model_state(
            G, "gradients", args, epoch + 1, step + 1, "generator", gradients=True
        )  # Reject invalid generator gradients before optimizer execution
        opt_G.step()  # Update generator parameters
    _runtime.require_finite_model_state(
        G, "parameters", args, epoch + 1, step + 1, "generator"
    )  # Reject invalid generator parameters immediately after update
    if _runtime.should_scan_optimizer_state(config, step):
        _runtime.require_finite_optimizer_state(opt_G, "generator_optimizer", args, epoch + 1, step + 1)
    return g_loss  # Return generator loss tensor


def record_training_step_metrics(
    step, args, metrics_history, loss_D, g_loss, gp, d_real_score, d_fake_score, *, _runtime
):
    """
    Extract scalar metrics at log intervals and append to metrics history.

    :param step: Current global step counter.
    :param args: Parsed arguments namespace with log_interval setting.
    :param metrics_history: Dictionary of tracked training metrics to append to in-place.
    :param loss_D: Discriminator loss tensor.
    :param g_loss: Generator loss tensor.
    :param gp: Gradient penalty tensor.
    :param d_real_score: Average real score tensor.
    :param d_fake_score: Average fake score tensor.
    :return: Tuple of cached scalar values (cached_loss_D, cached_g_loss, cached_gp, cached_d_real, cached_d_fake).
    """

    values = (loss_D, g_loss, gp, d_real_score, d_fake_score)
    if all(value.device == loss_D.device and value.dtype == loss_D.dtype and value.ndim == 0 for value in values):
        scalars = _runtime.torch.stack([value.detach() for value in values]).cpu().tolist()
    else:
        scalars = [value.item() for value in values]  # Preserve mixed-dtype scalar conversion.
    cached_loss_D, cached_g_loss, cached_gp, cached_d_real, cached_d_fake = scalars
    wasserstein_dist = cached_d_real - cached_d_fake  # Compute Wasserstein distance from cached values

    metrics_history["steps"].append(step)  # Record step number
    metrics_history["loss_D"].append(cached_loss_D)  # Record discriminator loss
    metrics_history["loss_G"].append(cached_g_loss)  # Record generator loss
    metrics_history["gp"].append(cached_gp)  # Record gradient penalty
    metrics_history["D_real"].append(cached_d_real)  # Record real score
    metrics_history["D_fake"].append(cached_d_fake)  # Record fake score
    metrics_history["wasserstein"].append(wasserstein_dist)  # Record Wasserstein distance

    return cached_loss_D, cached_g_loss, cached_gp, cached_d_real, cached_d_fake  # Return cached scalar values


def format_training_progress_timing(
    args, completed_work, units_per_epoch, session_elapsed, min_eta_work=1, *, _runtime
):
    """Use one session-relative ETA for both batch and epoch progress reporting."""
    total_work = int(args.epochs) * units_per_epoch
    recovered_epochs = int(getattr(args, "_training_session_start_epoch", 0))
    recovered_work = recovered_epochs * units_per_epoch
    completed_work = min(total_work, max(recovered_work, completed_work))
    session_done = completed_work - recovered_work
    session_total = total_work - recovered_work
    remaining = total_work - completed_work
    session_pct = 100.0 * session_done / session_total if session_total else 100.0
    unit = "epochs" if units_per_epoch == 1 else "batches"
    cumulative = _runtime.recorded_training_elapsed(args, session_elapsed)
    total_label = (
        "unknown (checkpoint timing unavailable)"
        if cumulative is None
        else _runtime.calculate_execution_time(cumulative)
    )
    if remaining == 0:
        eta = 0.0
    elif session_done >= min_eta_work and session_elapsed > 0:
        eta = _runtime.estimate_remaining_training_seconds(session_elapsed, session_done, remaining)
    else:
        eta = None
    eta_label = "estimating" if eta is None else _runtime.calculate_execution_time(eta)
    finish_suffix = (
        " | Estimated Finish Time: estimating" if eta is None else _runtime.format_estimated_finish_time_suffix(eta)
    )
    return (
        f" | Resumed at epoch: {recovered_epochs}/{args.epochs}"
        f" | Session progress: {session_pct:.1f}% ({session_done}/{session_total} {unit})"
        f" | Session elapsed: {_runtime.calculate_execution_time(session_elapsed)}"
        f" | Recorded total training elapsed: {total_label}"
        f" | ETA: {eta_label}{finish_suffix}"
    )


def run_batch_training_loop(
    G,
    D,
    opt_G,
    opt_D,
    scaler,
    device,
    args,
    config,
    n_classes,
    pbar,
    step,
    metrics_history,
    total_steps,
    epoch,
    training_start_time,
    file_progress_prefix,
    *,
    _runtime,
):
    """
    Execute one full epoch of batch training steps for generator and discriminator.

    :param G: generator model
    :param D: discriminator model
    :param opt_G: generator optimizer
    :param opt_D: discriminator optimizer
    :param scaler: AMP gradient scaler (may be None)
    :param device: torch device for tensor allocation
    :param args: parsed arguments namespace with training hyperparameters
    :param config: configuration dictionary for gradient penalty computation
    :param n_classes: number of label classes for conditional generation
    :param pbar: tqdm progress bar wrapping the dataloader
    :param step: current global step counter
    :param metrics_history: metrics dictionary to append to in-place
    :param total_steps: number of batches per epoch for display
    :param epoch: current epoch index (zero-based)
    :param training_start_time: monotonic timestamp marking start of training loop
    :param file_progress_prefix: colored prefix string for progress display
    :return: Updated global step counter
    """

    _cached_loss_D = 0.0  # Cached discriminator loss scalar for progress display without CUDA sync
    _cached_g_loss = 0.0  # Cached generator loss scalar for progress display without CUDA sync
    _cached_gp = 0.0  # Cached gradient penalty scalar for progress display without CUDA sync
    _cached_d_real = 0.0  # Cached real score scalar for progress display without CUDA sync
    _cached_d_fake = 0.0  # Cached fake score scalar for progress display without CUDA sync

    progress_interval = int(config.get("training", {}).get("progress_description_interval", 25))
    if progress_interval < 1:
        raise ValueError("training.progress_description_interval must be >= 1")
    collect_diagnostics = config.get("training", {}).get("fidelity_diagnostics", True)
    if not isinstance(collect_diagnostics, bool):
        raise ValueError("training.fidelity_diagnostics must be a boolean")
    epoch_diagnostics = (
        FidelityEpochDiagnostics(args, config, n_classes, _runtime=_runtime) if collect_diagnostics else None
    )
    start_step = step
    reference_cache = None  # Local to this epoch; never serialized or reused across source files.
    for batch_idx, batch in enumerate(pbar):  # Enumerate batches to obtain current batch index
        log_this_step = step % args.log_interval == 0
        diagnostics = FidelityStepDiagnostics(log_this_step) if epoch_diagnostics is not None else None
        host_labels = None
        if _runtime.experiment_enabled("host_labels") and len(batch) == 3:
            real_x_batch, labels_batch, host_labels = batch
        else:
            real_x_batch, labels_batch = batch
            if _runtime.experiment_enabled("host_labels") and labels_batch.device.type == "cpu":
                host_labels = labels_batch
        real_x = real_x_batch.to(
            device, non_blocking=True
        )  # Move real features to device with non_blocking when pinned
        labels = labels_batch.to(
            device, dtype=_runtime.torch.long, non_blocking=True
        )  # Move labels to device with non_blocking when pinned

        loss_D, gp, d_real_score, d_fake_score = _runtime.execute_discriminator_training_steps(
            G, D, opt_D, scaler, real_x, labels, device, args, config, n_classes, epoch, step
        )  # Execute discriminator training steps with gradient penalty
        if reference_cache is None:
            reference_cache = _runtime.prepare_fidelity_reference_cache(
                real_x.shape[1],
                device,
                getattr(args, "_mixed_categorical_groups", []),
                _runtime.V61_REFERENCE_MOMENTS,
                _runtime.V6_REFERENCE_CORRELATIONS,
            )
        g_loss = _runtime.execute_generator_training_step(
            G,
            D,
            opt_G,
            scaler,
            device,
            args,
            n_classes,
            epoch,
            step,
            real_labels=labels,
            real_x=real_x,
            config=config,
            reference_cache=reference_cache,
            diagnostics=diagnostics,
            **({"host_labels": host_labels} if host_labels is not None else {}),
        )  # Match class labels and moments to the actual real batch

        if log_this_step:  # Extract scalar metrics only at log interval to avoid per-batch CUDA synchronization
            _cached_loss_D, _cached_g_loss, _cached_gp, _cached_d_real, _cached_d_fake = (
                _runtime.record_training_step_metrics(
                    step, args, metrics_history, loss_D, g_loss, gp, d_real_score, d_fake_score
                )
            )  # Record metrics and cache scalar values
        if epoch_diagnostics is not None and diagnostics is not None:
            epoch_diagnostics.record(
                diagnostics,
                real_x.shape[0],
                G,
                D,
                (_cached_loss_D, _cached_g_loss, _cached_gp, _cached_d_real, _cached_d_fake),
            )

        if batch_idx == 0 or (batch_idx + 1) % progress_interval == 0 or batch_idx + 1 == total_steps:
            completed_global_steps = (epoch * total_steps) + (
                batch_idx + 1
            )  # Count completed training batches across all epochs
            elapsed_seconds = max(0.0, _runtime.training_elapsed_clock() - training_start_time)
            timing_suffix = _runtime.format_training_progress_timing(
                args,
                completed_global_steps,
                total_steps,
                elapsed_seconds,
                min_eta_work=min(
                    25, total_steps
                ),  # Avoid a misleading extrapolation from the first CUDA warm-up batch.
            )
            pbar.set_description(  # Update tqdm description using cached scalars to avoid CUDA synchronization
                (
                    f"{getattr(args, 'file_progress_prefix', '')} "  # File progress prefix (may include colored index)
                    # Current filename
                    f"{_runtime.BackgroundColors.CYAN}{
                        (_runtime.Path(getattr(args, 'csv_path', '')).name if getattr(args, 'csv_path', None) else '')
                    }{_runtime.Style.RESET_ALL} | "
                )
                # Current epoch and total epochs
                + f"{_runtime.BackgroundColors.CYAN}Epoch {epoch+1}/{args.epochs}{_runtime.Style.RESET_ALL} | "
                # Current batch index and total batches per epoch
                + f"{_runtime.BackgroundColors.YELLOW}step {batch_idx+1}/{total_steps}{_runtime.Style.RESET_ALL} | "
                # Discriminator loss from cached value
                + f"{_runtime.BackgroundColors.RED}loss_D: {_cached_loss_D:.4f}{_runtime.Style.RESET_ALL} | "
                # Generator loss from cached value
                + f"{_runtime.BackgroundColors.GREEN}loss_G: {_cached_g_loss:.4f}{_runtime.Style.RESET_ALL} | "
                + f"gp: {_cached_gp:.4f} | "  # Gradient penalty from cached value
                + f"D(real): {_cached_d_real:.4f} | "  # Average critic score on real from cached value
                # Append cached CPU/RAM/GPU telemetry before the unchanged finish timestamp.
                + f"D(fake): {_cached_d_fake:.4f}{_runtime.get_cached_training_resource_suffix()}{timing_suffix}",
                refresh=False,  # tqdm advances the observed batch count after the loop body.
            )

        step += 1  # Increment global step counter

    if epoch_diagnostics is not None and step > start_step:
        report = epoch_diagnostics.report(epoch, step, opt_G, opt_D)
        metrics_history.setdefault("fidelity_epochs", []).append(report)
        status = " | ".join(
            f"{name}: {item['status']} ({item['active_steps']}/{step - start_step})"
            for name, item in report["objectives"].items()
        )
        print(f"[TRAINING] Fidelity objective activation for epoch {epoch + 1} | {status}")
    return step  # Return updated step counter
