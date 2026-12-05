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


def test_generation_wrapper_refuses_before_creating_output_lock(tmp_path):
    from types import SimpleNamespace
    from utils.wgangp_generation_resume import locked_generation

    @locked_generation
    def publish(args):
        raise AssertionError('should not call the production publisher')

    with experiments(['critic_metrics']), pytest.raises(RuntimeError):
        publish(SimpleNamespace(out_file=str(tmp_path / 'new' / 'out.csv')))
    assert not (tmp_path / 'new').exists()
