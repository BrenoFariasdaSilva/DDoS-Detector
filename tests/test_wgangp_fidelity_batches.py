"""Regression tests for dedicated differentiable WGAN-GP fidelity batches."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from tqdm import tqdm

import wgangp as wg
from Dashboards.research.wgangp import wgangp_analyses
from utils.wgangp_training_steps import FidelityStepDiagnostics, dedicated_fidelity_loss, report_fidelity_eligibility


def configure_references(monkeypatch, n_classes, device, *, rare=False):
    """Fit reference targets on distinct, bounded class-conditioned observations."""
    rows = [torch.arange(3 if rare and class_id == 0 else 40, dtype=torch.float32) for class_id in range(n_classes)]
    data = torch.cat([torch.stack((x / 8, (x / 8).square() + i), dim=1) for i, x in enumerate(rows)])
    labels = np.repeat(np.arange(n_classes), [len(x) for x in rows])
    for field, targets in (
        ("V61_REFERENCE_MOMENTS", wg.build_class_reference_moments(data, labels)),
        ("V6_REFERENCE_CORRELATIONS", wg.build_class_reference_correlations(data, labels)),
        ("V64_REFERENCE_NUMERIC_QUANTILES", wg.build_class_reference_numeric_quantiles(data, labels, 2)),
    ):
        monkeypatch.setattr(
            wg, field, {i: tuple(torch.as_tensor(x, device=device) for x in t) for i, t in targets.items()}
        )


@pytest.mark.parametrize(("n_classes", "adversarial_batch"), [(1, 2), (2, 64), (4, 64), (8, 64), (13, 64), (13, 256)])
@pytest.mark.parametrize("sampler", ["balanced_batch", "weighted_random"])
def test_dedicated_fidelity_activates_every_applicable_objective(monkeypatch, n_classes, adversarial_batch, sampler):
    device = torch.device("cpu")
    configure_references(monkeypatch, n_classes, device)
    torch.manual_seed(17)
    args = SimpleNamespace(latent_dim=3, batch_size=adversarial_batch, _mixed_numeric_feature_count=2)
    generator = wg.Generator(3, 2, n_classes, hidden_dims=[8], n_resblocks=0)
    cache = wg.prepare_fidelity_reference_cache(2, device, [], wg.V61_REFERENCE_MOMENTS, wg.V6_REFERENCE_CORRELATIONS)

    for objective in ("moment", "correlation", "quantile"):
        training = {
            f"{name}_fidelity_weight": float(name == objective) for name in ("moment", "correlation", "quantile")
        }
        config = {"training": dict(training, fidelity_batch_size=32, class_sampler_policy=sampler)}
        report_fidelity_eligibility(args, config, n_classes, adversarial_batch // n_classes, _runtime=wg)
        step = n_classes + 1
        generator.zero_grad(set_to_none=True)
        loss = dedicated_fidelity_loss(generator, device, args, config, step, cache, _runtime=wg)
        assert torch.isfinite(loss) and loss.item() > 0
        loss.backward()
        embedding_grad = generator.embed.weight.grad
        assert embedding_grad is not None
        assert torch.isfinite(embedding_grad).all()
        assert embedding_grad.abs().sum(dim=1).nonzero().flatten().tolist() == [step % n_classes]
        batch_norm = generator.pre[1]
        assert isinstance(batch_norm, torch.nn.BatchNorm1d)
        assert batch_norm.training
        assert batch_norm.num_batches_tracked is not None
        assert batch_norm.num_batches_tracked.item() == 0


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_generator_step_with_dedicated_fidelity(monkeypatch, device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device(device_name)
    configure_references(monkeypatch, 13, device)
    torch.manual_seed(17)
    generator = wg.Generator(3, 2, 13, hidden_dims=[8], n_resblocks=0).to(device)
    critic = wg.Discriminator(2, 13, hidden_dims=[8]).to(device)
    optimizer = torch.optim.Adam(generator.parameters(), lr=0.01)
    real_x = torch.zeros((64, 2), device=device)
    labels = torch.arange(13, device=device).repeat(5)[:64]
    args = SimpleNamespace(latent_dim=3, batch_size=64, _mixed_numeric_feature_count=2, use_amp=False)
    config = {"training": {"fidelity_batch_size": 32}}
    before = generator.embed.weight.detach().clone()
    loss = wg.execute_generator_training_step(
        generator, critic, optimizer, None, device, args, 13, 0, 0, real_labels=labels, real_x=real_x, config=config
    )
    assert torch.isfinite(loss)
    assert not torch.equal(before, generator.embed.weight)
    batch_norm = generator.pre[1]
    assert isinstance(batch_norm, torch.nn.BatchNorm1d)
    assert batch_norm.num_batches_tracked is not None
    assert batch_norm.num_batches_tracked.item() == 1
    assert all(parameter.grad is None for parameter in critic.parameters())


def test_rare_classes_keep_only_valid_reference_objectives(monkeypatch, capsys):
    device = torch.device("cpu")
    configure_references(monkeypatch, 2, device, rare=True)
    assert set(wg.V61_REFERENCE_MOMENTS) == {0, 1}
    assert set(wg.V6_REFERENCE_CORRELATIONS) == set(wg.V64_REFERENCE_NUMERIC_QUANTILES) == {1}
    args = SimpleNamespace(latent_dim=3, batch_size=2, _mixed_numeric_feature_count=2)
    generator = wg.Generator(3, 2, 2, hidden_dims=[8], n_resblocks=0)
    config = {"training": {"fidelity_batch_size": 32}}
    report_fidelity_eligibility(args, config, 2, 1, _runtime=wg)
    output = capsys.readouterr().out
    assert "moment: dedicated_rotation | eligible_classes=2/2" in output
    assert "correlation: dedicated_rotation | eligible_classes=1/2" in output

    torch.manual_seed(17)
    resumed_rng = torch.random.get_rng_state()
    loss = dedicated_fidelity_loss(generator, device, args, config, 0, None, _runtime=wg)
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(resumed_rng)
    resumed = dedicated_fidelity_loss(generator, device, args, config, 0, None, _runtime=wg)
    torch.testing.assert_close(loss, resumed, rtol=0, atol=0)
    assert torch.equal(after, torch.random.get_rng_state())
    loss.backward()
    gradient = generator.embed.weight.grad
    assert gradient is not None
    assert gradient.abs().sum(dim=1).nonzero().flatten().tolist() == [0, 1]


def test_reports_structural_legacy_inactivity_and_rejects_undersized_dedicated_batches(monkeypatch, capsys):
    configure_references(monkeypatch, 13, torch.device("cpu"))
    args = SimpleNamespace(latent_dim=3, batch_size=64, _mixed_numeric_feature_count=2)
    report_fidelity_eligibility(args, {}, 13, 4, _runtime=wg)
    assert capsys.readouterr().out.count("insufficient_generated_rows") == 3
    config: dict[str, dict[str, Any]] = {"training": {"fidelity_batch_size": 8}}
    with pytest.raises(ValueError, match="at least 16 dedicated generated rows"):
        report_fidelity_eligibility(args, config, 13, 4, _runtime=wg)
    config["training"].update(fidelity_batch_size=16, class_sampler_policy="weighted_random")
    with pytest.raises(ValueError, match="at least 32 dedicated generated rows"):
        report_fidelity_eligibility(args, config, 13, 4, _runtime=wg)


def test_dedicated_checkpoint_identity_and_inference_settings(monkeypatch, tmp_path):
    source = tmp_path / "flows.csv"
    source.write_text("x,Label\n1,A\n2,B\n", encoding="utf-8")
    config = wg.get_default_config()
    config["wgangp"]["csv_path"] = str(source)
    monkeypatch.setattr(wg, "CONFIG", config)
    args = wg.ConfigNamespace(config)
    historical = wg.build_wgangp_provenance(args)
    config["training"]["fidelity_batch_size"] = 32
    dedicated = wg.build_wgangp_provenance(args)
    assert "fidelity_batch_size" not in historical["identity"]["settings"]
    assert dedicated["identity"]["settings"]["fidelity_batch_size"] == 32
    assert historical["sha256"] != dedicated["sha256"]
    old_dir = wg.resolve_flow_checkpoint_directory(tmp_path, source.stem)
    new_dir = wg.resolve_flow_checkpoint_directory(tmp_path, source.stem, fidelity_batch_size=32)
    assert old_dir != new_dir
    assert new_dir != wg.resolve_flow_checkpoint_directory(tmp_path, source.stem, fidelity_batch_size=64)

    config["training"]["fidelity_batch_size"] = 0
    wg.restore_generation_training_settings(args, config, {"provenance": dedicated})
    assert wg.build_wgangp_provenance(args) == dedicated
    wg.restore_generation_training_settings(args, config, {"provenance": historical})
    assert wg.build_wgangp_provenance(args) == historical


def test_dedicated_artifact_paths_preserve_historical_output(monkeypatch, tmp_path):
    source = tmp_path / "flows.csv"
    monkeypatch.setattr(sys, "argv", ["wgangp.py", "--mode", "both", "--fidelity-batch-size", "32"])
    overrides = wg.args_to_config_overrides(wg.parse_args())
    assert overrides["training"]["fidelity_batch_size"] == 32
    legacy = wg.get_default_config()
    active = wg.get_default_config()
    active["training"].update(overrides["training"])
    first = wg.ConfigNamespace(legacy)
    second = wg.ConfigNamespace(active)
    historical_root = wg.setup_single_file_output_path(first, legacy, source, "gen", "_data_augmented")
    assert historical_root == wg.setup_single_file_output_path(second, active, source, "both", "_data_augmented")
    assert first.out_file != second.out_file
    Path(first.out_file).write_text("historical samples", encoding="utf-8")
    with pytest.raises(ValueError, match="separate --out_file"):
        wg.require_compatible_fidelity_output(first, active)
    setattr(first, "_default_generation_output", False)  # Explicit reference to the same historical destination.
    with pytest.raises(ValueError, match="separate --out_file"):
        wg.require_compatible_fidelity_output(first, active)
    wg.require_compatible_fidelity_output(second, active)
    assert Path(first.out_file).read_text(encoding="utf-8") == "historical samples"
    assert wg.resolve_plot_save_directory(str(historical_root), legacy) != wg.resolve_plot_save_directory(
        str(historical_root), active
    )


def test_epoch_diagnostics_preserve_training_state_and_existing_history(monkeypatch):
    device = torch.device("cpu")
    configure_references(monkeypatch, 2, device, rare=True)
    batches = [(torch.tensor([[0.5, -0.5], [0.3, 0.9]]), torch.tensor([0, 1]))] * 2
    traces = []
    for enabled in (False, True):
        torch.manual_seed(17)
        config = wg.get_default_config()
        config["training"].update(batch_size=2, fidelity_batch_size=32, fidelity_diagnostics=enabled, log_interval=2)
        args = wg.ConfigNamespace(config)
        setattr(args, "_mixed_numeric_feature_count", 2)
        args.latent_dim = 3
        args.critic_steps = 1
        generator = wg.Generator(3, 2, 2, hidden_dims=[8], n_resblocks=0)
        critic = wg.Discriminator(2, 2, hidden_dims=[8])
        opt_G = torch.optim.Adam(generator.parameters(), lr=0.02)
        opt_D = torch.optim.Adam(critic.parameters(), lr=0.01)
        history: dict[str, Any] = {
            key: [] for key in ("steps", "loss_D", "loss_G", "gp", "D_real", "D_fake", "wasserstein")
        }
        with tqdm(batches, disable=True) as progress:
            end_step = wg.run_batch_training_loop(
                generator,
                critic,
                opt_G,
                opt_D,
                None,
                device,
                args,
                config,
                2,
                progress,
                0,
                history,
                len(batches),
                0,
                wg.training_elapsed_clock(),
                "",
            )
        assert end_step == 2
        traces.append((history, generator.state_dict(), critic.state_dict(), torch.get_rng_state()))

    historical, baseline_G, baseline_D, baseline_rng = traces[0]
    observed, observed_G, observed_D, observed_rng = traces[1]
    assert {key: observed[key] for key in historical} == historical
    torch.testing.assert_close(observed_G, baseline_G, rtol=0, atol=0)
    torch.testing.assert_close(observed_D, baseline_D, rtol=0, atol=0)
    assert torch.equal(observed_rng, baseline_rng)

    record = observed["fidelity_epochs"][0]
    assert record["optimizer_updates"] == {"generator": 2, "critic": 2}
    assert record["learning_rates"] == {"generator": [0.02], "critic": [0.01]}
    assert record["nonfinite_events"] == 0
    assert record["mean_adversarial_batch_rows"] == 2
    assert record["max_dedicated_rows_per_update"] == 64
    assert record["loss_samples"] == 1
    objective_records = record["objectives"]
    for name in ("moment", "correlation", "quantile"):
        summary = objective_records[name]
        assert summary["activation_frequency"] == 1
        assert summary["class_contributions"] == 2
        assert summary["generated_rows_in_contributions"] == 64
        assert summary["sampled_active_steps"] == 1
        assert summary["mean_sampled_unweighted_loss"] > 0
        assert summary["mean_sampled_weighted_loss"] == summary["weight"] * summary["mean_sampled_unweighted_loss"]
    assert objective_records["categorical"]["status"] == "unavailable_reference"
    assert objective_records["categorical"]["mean_sampled_unweighted_loss"] is None
    losses = record["mean_sampled_losses"]
    assert losses["generator_adversarial"] + sum(
        row["mean_sampled_weighted_loss"] or 0 for row in objective_records.values()
    ) == pytest.approx(losses["generator_total"])
    assert losses["generator_gradient_norm"] > 0
    assert losses["critic_gradient_norm"] > 0

    restored = json.loads(json.dumps(observed, allow_nan=False))
    dashboard = wgangp_analyses(pd.DataFrame(), {"metrics_history": restored})
    assert len([item for item in dashboard if item.title.startswith("Training steps")]) == 6
    activation = next(item.frame for item in dashboard if item.title == "Fidelity objective activation")
    assert activation.set_index("objective")["activation_frequency"].to_dict() == {
        "moment": 1,
        "correlation": 1,
        "quantile": 1,
        "categorical": 0,
    }


def test_valid_zero_categorical_loss_still_counts_as_active():
    labels = torch.tensor([0])
    batch = torch.tensor([[1.0, 0.0]])
    diagnostics = FidelityStepDiagnostics(sample_losses=True)
    loss = wg.class_reference_moment_loss(
        batch,
        labels,
        {0: (batch[0], torch.zeros(2))},
        batch.log(),
        [(0, 2)],
        diagnostics=diagnostics,
    )
    assert loss.item() == diagnostics.losses["categorical"].item() == 0
    assert diagnostics.classes == {"categorical": 1}
