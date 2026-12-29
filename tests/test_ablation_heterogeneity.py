"""Check independent-source estimates against metafor 5.2-1 reference results."""

import pytest
import yaml

from utils.ablation.configuration import resolve
from utils.ablation.cross_dataset.heterogeneity import estimate

EFFECTS = [0.15, -0.05, 0.35, 0.22, 0.04, 0.08]
VARIANCES = [0.002, 0.003, 0.007, 0.001, 0.005, 0.004]


@pytest.mark.parametrize(
    "method,tau,center,se,interval",
    [
        ("reml", 0.0142465091731209, 0.128924181530585, 0.0557637786660183, [-0.0144211749947251, 0.272269538055896]),
        (
            "paule_mandel",
            0.0152572033236989,
            0.129004434079913,
            0.0558620894568944,
            [-0.0145936383786709, 0.272602506538496],
        ),
    ],
)
def test_reference(method, tau, center, se, interval):
    """Compare rma.uni(yi, vi, test='adhoc') and confint(type='QP') to absolute 1e-9."""
    policy = resolve(["--meta-estimator", method]).config["cross_dataset"]["meta_analysis"]
    result = estimate(EFFECTS, VARIANCES, policy)
    assert result["q"] == pytest.approx(27.5688420019627, abs=1e-10)
    assert result["i_squared_percent"] == pytest.approx(81.86358353519513)
    assert result["tau_squared"] == pytest.approx(tau, abs=1e-9)
    assert result["tau_squared_interval"] == pytest.approx([0.00345554292506858, 0.11525699898273262], abs=1e-9)
    assert result["estimate"] == pytest.approx(center, abs=1e-9)
    assert result["standard_error"] == pytest.approx(se, abs=1e-9)
    assert result["interval"] == pytest.approx(interval, abs=1e-9)
    assert result["prediction_interval"][0] < interval[0] < interval[1] < result["prediction_interval"][1]
    assert estimate(EFFECTS, VARIANCES, dict(policy, prediction_interval=False))["prediction_interval"] is None


@pytest.mark.parametrize("method", ["reml", "paule_mandel"])
def test_degenerate(method):
    """A zero Q leaves I squared undefined. Never substitute an invalid weight."""
    policy = resolve(["--meta-estimator", method]).config["cross_dataset"]["meta_analysis"]
    result = estimate([0.5] * 6, VARIANCES, policy)
    assert result["tau_squared"] == result["q"] == 0 and result["i_squared_percent"] is None
    assert result["prediction_interval"] is result["tau_squared_interval"] is None
    assert estimate(EFFECTS[:4], VARIANCES[:4], policy)["status"] == "insufficient_independent_sources"
    for invalid in (0, float("nan"), float("inf"), -1, 1e-39):
        assert estimate(EFFECTS, [invalid] * 6, policy)["status"] == "unsupported_numeric_range"


@pytest.mark.parametrize(
    "override",
    [
        dict(method="seed_sd"),
        dict(method="run_variance"),
        dict(variance=0),
        dict(variance=True),
        dict(verified=False),
        dict(sample_size=1),
        dict(evidence=" "),
    ],
)
def test_reject_unsupported_variance(override, tmp_path, monkeypatch):
    """Unverified values and repeated-seed dispersion cannot be used for pooling."""
    monkeypatch.chdir(tmp_path)
    declaration = dict(
        variance=0.01, verified=True, method="paired_bootstrap", evidence="study", sample_size=30, source_unit="A"
    )
    declaration.update(override)
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(dict(ablation=dict(cross_dataset=dict(sampling_variances={"a" * 64: declaration}))))
    )
    with pytest.raises(ValueError, match="variance"):
        resolve([])


def test_mandatory_source_gate():
    """Reject accidental relaxation through the CLI."""
    with pytest.raises(ValueError, match="safeguard"):
        resolve(["--meta-minimum-independent-sources", "4"])
