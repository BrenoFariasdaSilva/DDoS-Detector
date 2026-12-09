"""Differentiation, resource bounds and scientific identities for optional generator objectives."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import wgangp as wg
from utils.wgangp_training_objectives import (
    MMD_BATCH_LIMIT,
    class_consistency_loss,
    collapsed_spread_loss,
    fit_class_consistency_references,
    fit_class_mmd_references,
    fit_mmd_reference,
    multivariate_mmd_loss,
)
from utils.wgangp_training_steps import FidelityStepDiagnostics, dedicated_fidelity_loss


def test_mmd_detects_relationship_changes_with_unchanged_marginals():
    values = torch.linspace(-1, 1, 32)
    real = torch.stack((values, values), dim=1)
    mismatch = torch.stack((values, -values), dim=1).requires_grad_()
    torch.testing.assert_close(real.sort(dim=0).values, mismatch.sort(dim=0).values)
    reference = fit_mmd_reference(real)
    assert multivariate_mmd_loss(real, reference).item() == 0
    loss = multivariate_mmd_loss(mismatch, reference)
    assert loss.item() > 0.05
    loss.backward()
    gradient = mismatch.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.norm() > 0
    assert not reference.values.requires_grad


def test_mmd_reference_is_bounded_and_excludes_unsupported_small_classes(monkeypatch):
    device = torch.device("cpu")
    values = torch.arange(512, dtype=torch.float32)
    real = torch.stack((values, values.square()), dim=1)
    class_rows = {0: np.arange(3), 1: np.arange(3, 512)}
    initial_rng = torch.get_rng_state()
    refs = fit_class_mmd_references(real, class_rows, 17, device)
    assert set(refs) == {1}
    assert refs[1].values.shape == (MMD_BATCH_LIMIT, 2)
    assert torch.unique(refs[1].values[:, 0]).numel() == MMD_BATCH_LIMIT
    assert torch.equal(initial_rng, torch.get_rng_state())
    monkeypatch.setattr(wg, "MMD_REFERENCES", refs)
    torch.manual_seed(17)
    generator = wg.Generator(3, 2, 2, hidden_dims=[8], n_resblocks=0)
    args = SimpleNamespace(latent_dim=3, _mixed_numeric_feature_count=2)
    config = {
        "training": {
            "fidelity_batch_size": 256,
            "mmd_fidelity_weight": 0.5,
            "moment_fidelity_weight": 0,
            "correlation_fidelity_weight": 0,
            "quantile_fidelity_weight": 0,
        }
    }
    diagnostics = FidelityStepDiagnostics(sample_losses=True)
    loss = dedicated_fidelity_loss(generator, device, args, config, 0, None, _runtime=wg, diagnostics=diagnostics)
    loss.backward()
    assert loss.item() > 0
    assert diagnostics.rows == {"mmd": MMD_BATCH_LIMIT}
    grad = generator.embed.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum(dim=1).nonzero().flatten().tolist() == [1]


def test_mmd_provenance_checkpoint_namespace_and_cli(monkeypatch, tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("x,Label\n1,A\n2,B\n", encoding="utf-8")
    config = wg.get_default_config()
    config["wgangp"]["csv_path"] = str(source)
    monkeypatch.setattr(wg, "CONFIG", config)
    monkeypatch.setattr(sys, "argv", ["wgangp.py", "--fidelity-batch-size", "32", "--mmd-fidelity-weight", "0.2"])
    options = wg.args_to_config_overrides(wg.parse_args())
    config["training"].update(options["training"])
    assert wg.resolve_optional_generator_weights(config) == {"mmd_fidelity_weight": 0.2}
    args = wg.ConfigNamespace(config)
    checkpoint = wg.build_wgangp_provenance(args)
    variant = wg.resolve_flow_checkpoint_directory(tmp_path, source.stem, config=config)
    assert variant != wg.resolve_flow_checkpoint_directory(tmp_path, source.stem, fidelity_batch_size=32)
    config["training"]["mmd_fidelity_weight"] = 0.3
    assert wg.resolve_flow_checkpoint_directory(tmp_path, source.stem, config=config) != variant
    assert wg.build_wgangp_provenance(args)["sha256"] != checkpoint["sha256"]
    output = tmp_path / "population.csv"
    output.touch()
    output.with_suffix(".provenance.json").write_text(json.dumps(checkpoint), encoding="utf-8")
    args.out_file = str(output)
    with pytest.raises(ValueError, match="separate --out_file"):
        wg.require_compatible_fidelity_output(args, config)
    wg.restore_generation_training_settings(args, config, {"provenance": checkpoint})
    wg.require_compatible_fidelity_output(args, config)
    assert wg.build_wgangp_provenance(args) == checkpoint

    config["training"]["fidelity_batch_size"] = 0
    with pytest.raises(ValueError, match="require --fidelity-batch-size"):
        wg.resolve_optional_generator_weights(config)


def test_diversity_penalizes_collapsed_spread_without_rewarding_outliers():
    real = torch.linspace(-1, 1, 32).reshape(-1, 1)
    reference = fit_mmd_reference(real)
    assert collapsed_spread_loss(real, reference).item() < 1e-12
    assert collapsed_spread_loss(real * 100, reference).item() == 0
    collapsed = (real * 0.01).requires_grad_()
    loss = collapsed_spread_loss(collapsed, reference)
    assert loss.item() > 0
    loss.backward()
    gradient = collapsed.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert gradient.norm() > 0


def test_classification_weight_uses_a_frozen_real_reference_and_reaches_generator(monkeypatch):
    device = torch.device("cpu")
    features = torch.cat((torch.linspace(-3, -2, 16), torch.linspace(2, 3, 16))).reshape(-1, 1)
    references = fit_class_consistency_references(features, {0: np.arange(16), 1: np.arange(16, 32)}, 42, device)
    assert set(references) == {0, 1}
    assert class_consistency_loss(features[:16], references[0]) < class_consistency_loss(features[16:], references[0])
    monkeypatch.setattr(wg, "CLASS_CONSISTENCY_REFERENCES", references)
    generator = wg.Generator(3, 1, 2, hidden_dims=[8], n_resblocks=0)
    args = SimpleNamespace(latent_dim=3, _mixed_numeric_feature_count=1)
    config = {
        "training": {
            "fidelity_batch_size": 32,
            "classification_fidelity_weight": 0.5,
            "moment_fidelity_weight": 0,
            "correlation_fidelity_weight": 0,
            "quantile_fidelity_weight": 0,
        }
    }
    diagnostics = FidelityStepDiagnostics(sample_losses=True)
    loss = dedicated_fidelity_loss(generator, device, args, config, 0, None, _runtime=wg, diagnostics=diagnostics)
    loss.backward()
    gradient = generator.embed.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert diagnostics.rows == {"classification": 32}
    for reference in references.values():
        assert not reference.coefficients.requires_grad and reference.coefficients.grad is None
