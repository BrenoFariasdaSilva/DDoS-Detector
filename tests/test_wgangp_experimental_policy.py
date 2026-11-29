import pytest
from utils.wgangp_experimental import enabled, experiments, require_production_path


def test_policy_is_scoped_and_fails_closed():
    require_production_path()
    with pytest.raises(ValueError):
        with experiments(['unknown']):
            pass
    with pytest.raises(RuntimeError):
        with experiments(['critic_metrics']):
            assert enabled('critic_metrics')
            with experiments([]):
                require_production_path()
            require_production_path()
    assert not enabled('critic_metrics')
    require_production_path()
