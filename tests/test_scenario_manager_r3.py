"""
test_scenario_manager_r3.py — one test group per R3 item (dead code D-*, optimizations O-*) of the ScenarioManager
refactor. Each test was written first and fails on the pre-R3 HEAD. No Redis, no HELICS, no process.

Run: pytest tests/test_scenario_manager_r3.py -v
"""
import logging
from unittest.mock import MagicMock

import pytest

from sm_harness import make_manager, scenario, sm_module


# ---- D-3 / D-4 / D-1: dead manager API is gone (graph: callers_of == 0, 2026-12-02) --------------------------

class TestDeadApiRemoved:
    @pytest.mark.parametrize('name', [
        'stop_federation', 'debug_cleanup', 'stop_all_brokers',  # D-3: __exit__/_emergency_cleanup replace them
        'get_running_processes',                                 # D-4: metrics['process_counts'] replaces it
        '_setup_multi_computer_scenario',                        # D-1: deployment + host: replaces multi_computer
    ])
    def test_manager_method_removed(self, name):
        assert not hasattr(sm_module.ScenarioManager, name)

    def test_broker_supervisor_stop_all_brokers_removed(self):
        from core.orchestration.brokers import BrokerSupervisor
        assert not hasattr(BrokerSupervisor, 'stop_all_brokers')


# ---- D-6 / §18: a failed run exits non-zero; main logs instead of printing -----------------------------------

def run_manager(monkeypatch, **overrides):
    """A manager whose start_scenario runs for real, with every collaborator stubbed out."""
    m = make_manager(scenario({'f1': {'a': {}}}))
    for stub in ('_emergency_cleanup', '_monitor_processes', '_collect_remote_results'):
        monkeypatch.setattr(m, stub, MagicMock())
    monkeypatch.setattr(m, '_setup_scenario', overrides.get('setup', MagicMock()))
    m.metrics['process_counts']['federates_failed'] = overrides.get('failed', 0)
    return m


class TestStartScenarioVerdict:
    def test_success_is_returned(self, monkeypatch):
        assert run_manager(monkeypatch).start_scenario() is True

    def test_setup_exception_is_returned_as_failure_after_cleanup(self, monkeypatch):
        m = run_manager(monkeypatch, setup=MagicMock(side_effect=RuntimeError('boom')))
        assert m.start_scenario() is False
        m._emergency_cleanup.assert_called_once_with(success=False)

    def test_failed_federates_are_a_failure(self, monkeypatch):
        m = run_manager(monkeypatch, failed=1)
        m.metrics['process_counts']['federates_started'] = 1
        assert m.start_scenario() is False


class FakeManager:
    """Stands in for ScenarioManager inside main()."""
    ok = True

    def __init__(self, scenario_name):
        self.logger = logging.getLogger('r3.fake_manager')

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def start_scenario(self):
        return self.ok

    def get_running_processes(self):  # only HEAD's main() calls it (D-4 removes the call)
        return {'brokers': [], 'federates': []}

    def get_execution_metrics(self):
        return {'total_duration': 1.5, 'phase_durations': {'setup_duration': 0.5}}


class TestMainExitCode:
    def test_failed_run_exits_1(self, monkeypatch):
        monkeypatch.setattr(sm_module, 'ScenarioManager', type('F', (FakeManager,), {'ok': False}))
        with pytest.raises(SystemExit) as e:
            sm_module.main('x')
        assert e.value.code == 1

    def test_successful_run_returns_normally(self, monkeypatch):
        monkeypatch.setattr(sm_module, 'ScenarioManager', FakeManager)
        sm_module.main('x')

    def test_constructor_error_is_logged_and_still_printed(self, monkeypatch, caplog, capsys):
        def boom(name):
            raise ValueError('bad yaml')
        monkeypatch.setattr(sm_module, 'ScenarioManager', boom)
        with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as e:
            sm_module.main('x')
        assert e.value.code == 1
        assert 'bad yaml' in caplog.text
        assert 'bad yaml' in capsys.readouterr().out  # kept on stdout (user decision; R2 F-08 test asserts it)

    def test_summary_goes_to_the_logger(self, monkeypatch, caplog, capsys):
        monkeypatch.setattr(sm_module, 'ScenarioManager', FakeManager)
        with caplog.at_level(logging.INFO):
            sm_module.main('x')
        assert 'Federation completed in 1.500 seconds' in caplog.text
        assert 'Federation completed' not in capsys.readouterr().out


# ---- D-1: the legacy multi_computer config is gone (deployment + federate `host:` replace it) ----------------

class TestMultiComputerRemoved:
    def test_config_fields_gone(self):
        from utils import config_dataclasses as cd
        assert not hasattr(cd, 'MultiComputerConfig')
        assert 'multi_computer' not in cd.ScenarioConfig.model_fields
        assert 'multi_computer_config' not in cd.ScenarioConfig.model_fields

    def test_hierarchy_broker_still_built_for_several_federations(self):
        from test_scenario_manager_brokers import normalized, two_feds
        _cfg, brokers, _asked = normalized(two_feds())
        assert brokers._hierarchy_broker_config is not None


# ---- D-2: offline / mixed training are reserved placeholders that fail loudly -----------------------------------

def rl_manager(monkeypatch, mode):
    from types import SimpleNamespace
    m = make_manager(scenario({'f1': {'a': {}}}))
    m.config = SimpleNamespace(reinforcement_learning_config=SimpleNamespace(
        run=SimpleNamespace(mode=mode, train=object(), test=None)))
    for stub in ('_modify_config_for_online_training', '_modify_config_for_testing', '_setup_classic_scenario'):
        monkeypatch.setattr(m, stub, MagicMock())
    return m


class TestOfflineTrainingPlaceholder:
    @pytest.mark.parametrize('mode', ['offline', 'mixed'])
    def test_setup_refuses_the_mode_with_a_pointer_to_the_plan(self, monkeypatch, mode):
        m = rl_manager(monkeypatch, mode)
        with pytest.raises(NotImplementedError, match='rl_offline_training_plan'):
            m._setup_scenario()
        m._modify_config_for_online_training.assert_not_called()
        m._setup_classic_scenario.assert_not_called()

    def test_online_mode_unchanged(self, monkeypatch):
        m = rl_manager(monkeypatch, 'online')
        m._setup_scenario()
        m._modify_config_for_online_training.assert_called_once()
        m._setup_classic_scenario.assert_called_once()

    def test_builder_stub_raises(self):
        with pytest.raises(NotImplementedError, match='rl_offline_training_plan'):
            make_manager(scenario({'f1': {'a': {}}}))._rl_builder()._offline_learning()


# ---- O-1 / O-2: catalog reads are memoised per setup call (Redis round-trips ~ distinct models, not federates) --

class CountingRedis:
    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def get_json(self, key):
        self.calls.append(key)
        return self.inner.get_json(key)


def counting_manager(n_per_model=40, observed=False):
    from types import SimpleNamespace
    from sm_harness import FakeRedis
    models = ('spring_mass_damper', 'simple_building')
    fed = {f'{mod}_{i}': {'model': mod} for mod in models for i in range(n_per_model)}
    redis = CountingRedis(FakeRedis())
    m = make_manager(scenario({'f1': fed}), redis=redis)
    m.simulation_id = 'sim'
    if observed:  # observed_models lives on the RL federate config only: stand-in federates
        feds = {n: SimpleNamespace(observed_models={f'f1.{n}.0.position': 'spring_mass_damper'}, controlled_models=None)
                for n in fed if n.startswith('spring')}
        m.config = SimpleNamespace(federations={'f1': SimpleNamespace(federate_configs=feds)})
    return m, redis, len(models)


class TestCatalogReadsMemoised:
    def test_federate_engine_lookups_scale_with_models_not_federates(self):
        m, redis, n_models = counting_manager()
        engine_of = m._sync_planner()._engine_of
        engines = {engine_of(f) for f in m.config.federations['f1'].federate_configs.values()}
        assert engines == {''}
        assert len(redis.calls) <= n_models + 1  # one catalog:index read + one doc per model

    def test_each_setup_call_starts_with_a_fresh_cache(self):
        m, redis, _ = counting_manager(n_per_model=1)
        fed = next(iter(m.config.federations['f1'].federate_configs.values()))
        m._sync_planner()._engine_of(fed)
        first = len(redis.calls)
        m._sync_planner()._engine_of(fed)
        assert len(redis.calls) == 2 * first  # no module/instance-level memory across calls

    def test_assert_catalog_ready_scales_with_models_not_federates(self):
        m, redis, n_models = counting_manager(observed=True)
        m._catalog_prep()._assert_catalog_ready()
        assert len(redis.calls) <= 2  # catalog:index once + the one observed model's doc

    def test_assert_catalog_ready_still_rejects_missing_attribute(self):
        m, _, _ = counting_manager(n_per_model=1, observed=True)
        fed = m.config.federations['f1'].federate_configs['spring_mass_damper_0']
        fed.observed_models = {'f1.spring_mass_damper_0.0.no_such_output': 'spring_mass_damper'}
        with pytest.raises(RuntimeError, match='no_such_output'):
            m._catalog_prep()._assert_catalog_ready()


# ---- O-4: the scenario dump is only formatted when it will be emitted ----------------------------------------

class TestConfigDumpGuarded:
    def test_pformat_not_called_when_info_is_the_floor(self, monkeypatch):
        from core.orchestration import catalog_prep
        m = make_manager(scenario({'f1': {'a': {}}}))
        m.simulation_id = 'sim'
        prep = m._catalog_prep()
        prep.logger = logging.getLogger('r3.catalog_prep')
        prep.logger.setLevel(logging.INFO)
        prep.redis_client = MagicMock()
        spy = MagicMock(return_value='dump')
        monkeypatch.setattr(catalog_prep.pp, 'pformat', spy)
        prep._upload_config('k')
        spy.assert_not_called()

    def test_pformat_called_at_debug(self, monkeypatch):
        from core.orchestration import catalog_prep
        m = make_manager(scenario({'f1': {'a': {}}}))
        m.simulation_id = 'sim'
        prep = m._catalog_prep()
        prep.logger = logging.getLogger('r3.catalog_prep2')
        prep.logger.setLevel(logging.DEBUG)
        prep.redis_client = MagicMock()
        spy = MagicMock(return_value='dump')
        monkeypatch.setattr(catalog_prep.pp, 'pformat', spy)
        prep._upload_config('k')
        spy.assert_called_once()
