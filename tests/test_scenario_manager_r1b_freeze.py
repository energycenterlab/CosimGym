"""
test_scenario_manager_r1b_freeze.py — behaviour frozen at HEAD before the R1b extraction.

Pins what a green golden/unit run would NOT catch when code moves from ``src/core/`` down to
``src/core/orchestration/``: the ``helics_broker`` command lines (hierarchy + federation broker),
every ``__file__``-relative path (federate launcher script, rsync deploy root, results dir,
CSV base dir) and the perf.json written under COSIM_PERF_LOG=1. No Redis, no HELICS, no process.

Run: pytest tests/test_scenario_manager_r1b_freeze.py -v
"""
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from sm_harness import ROOT, attach_collaborators, make_manager, scenario
from utils.config_dataclasses import ScenarioConfig


class FakePopen:
    calls = []

    def __init__(self, cmd, **kw):
        self.cmd, self.kw, self.pid = list(cmd), kw, 4242
        FakePopen.calls.append(self)

    def poll(self):
        return None


@pytest.fixture
def popen(monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, 'Popen', FakePopen)
    monkeypatch.setattr(shutil, 'which', lambda name: f'/usr/bin/{name}')
    return FakePopen


def _logger_system(tmp_path):
    (tmp_path / 'federates').mkdir(exist_ok=True)
    return SimpleNamespace(
        scenario_log_dir=tmp_path, scenario_name='t', run_timestamp='t0',
        get_broker_logger=lambda broker_name, federation_name: logging.getLogger(f'fake.{broker_name}'),
    )


# ---- the one place that changes when the code moves: how the object under test is built -------------------

def broker_owner(cfg, tmp_path):
    """Object exposing the broker methods; calls are recorded in ``owner.labels``."""
    mgr = make_manager(cfg)
    mgr.logger_system = _logger_system(tmp_path)
    attach_collaborators(mgr)
    m = mgr.brokers
    m.run_metrics.perf_enabled = False
    m.labels = []
    m._assert_broker_ports_free = lambda conf, label: m.labels.append(('ports_free', label))
    m._wait_for_broker_listening = lambda proc, conf, label: m.labels.append(('listening', label))
    m._start_broker_log_reader = lambda proc, logger: m.labels.append(('reader',))
    m._get_n_available_tcp_ports = lambda n, exclude_ports=None: [23400 + i for i in range(n)]
    return m


def manager_for_paths(cfg, tmp_path):
    mgr = make_manager(cfg)
    mgr.logger_system = _logger_system(tmp_path)
    mgr.simulation_id = 'scn_20240101_120000_abcd'
    attach_collaborators(mgr)
    m = mgr.launcher
    m.redis_url, m.redis_key = 'redis://h:1/0', 'cosim:config:x'
    return m


# ---- helics_broker command lines ---------------------------------------------------------------------------

def remote_cfg(name='t'):
    """One federate on machine 'gpu' (scenario() cannot set `host:` without a deployment block)."""
    raw = scenario({'f1': {'a': {}}}, name=name).model_dump(mode='json')
    raw['federations']['f1']['federate_configs']['a']['host'] = 'gpu'
    raw['deployment'] = {'manager_address': '192.168.1.10',
                         'machines': {'gpu': {'host': '192.168.1.42', 'workdir': '/w'}}}
    return ScenarioConfig.model_validate(raw)


class TestBrokerCommands:
    def _normalized(self, tmp_path, n_fed):
        spec = {'f1': {'a': {}}, 'f2': {'b': {}}} if n_fed == 2 else {'f1': {'a': {}}}
        cfg = scenario(spec)
        m = broker_owner(cfg, tmp_path)
        m._normalize_broker_and_core_configs()
        return cfg, m

    def test_hierarchy_broker_loopback(self, tmp_path, popen):
        cfg, m = self._normalized(tmp_path, 2)
        m._start_local_hierarchy_broker(m._hierarchy_broker_config)
        (p,) = popen.calls
        assert p.cmd == ['helics_broker', '--sub_brokers=2', '--port=23402', '--loglevel=' + cfg.log_level.to_helics_level(),
                         '--coreType=tcp', '--name=main.broker']
        assert p.kw['env']['BROKER_NAME'] == 'main.broker'
        assert p.kw['env']['BROKER_LOG_FILE'] == str(tmp_path / 'brokers' / 'main_broker_process.log')
        assert (p.kw['preexec_fn'], p.kw['stdout'], p.kw['stderr']) == (__import__('os').setsid, subprocess.PIPE, subprocess.PIPE)
        assert m.labels == [('ports_free', 'Hierarchy broker'), ('listening', 'Hierarchy broker'), ('reader',)]
        assert m.broker_processes == [p] and m.run_metrics.metrics['process_counts']['brokers_started'] == 1

    def test_hierarchy_broker_external_host_binds_all_interfaces(self, tmp_path, popen):
        _, m = self._normalized(tmp_path, 2)
        conf = m._hierarchy_broker_config
        conf.host = '192.168.1.10'
        m._start_local_hierarchy_broker(conf)
        assert popen.calls[0].cmd[-1] == '--local_interface=0.0.0.0'
        assert popen.calls[0].cmd[-2] == '--name=main.broker'

    def test_federation_broker_with_address(self, tmp_path, popen):
        cfg, m = self._normalized(tmp_path, 2)
        bc = cfg.federations['f1'].broker_config
        m._start_local_federation_broker(bc, 'f1')
        (p,) = popen.calls
        assert p.cmd == ['helics_broker', '--federates=1', '--port=23400', '--loglevel=' + bc.log_level.to_helics_level(),
                         '--coreType=tcp', '--name=f1.broker', '--broker_address=127.0.0.1:23402']
        assert p.kw['env']['BROKER_NAME'] == 'f1.broker'
        assert p.kw['env']['BROKER_LOG_FILE'] == str(tmp_path / 'brokers' / 'broker_f1_process.log')
        assert m.labels == [('ports_free', "Broker for federation 'f1'"), ('listening', "Broker for federation 'f1'"), ('reader',)]
        assert m.broker_processes == [p] and m.run_metrics.metrics['process_counts']['brokers_started'] == 1

    def test_federation_broker_without_address_has_no_empty_argument(self, tmp_path, popen):
        """Single federation: no hierarchy broker, so broker_address is unset and the argv has no --broker_address (F-23)."""
        cfg, m = self._normalized(tmp_path, 1)
        bc = cfg.federations['f1'].broker_config
        assert not bc.broker_address
        m._start_local_federation_broker(bc, 'f1')
        assert popen.calls[0].cmd == ['helics_broker', '--federates=1', '--port=23400',
                                      '--loglevel=' + bc.log_level.to_helics_level(), '--coreType=tcp', '--name=f1.broker']

    def test_federation_broker_external_host_flag_is_appended_last(self, tmp_path, popen):
        cfg, m = self._normalized(tmp_path, 1)
        bc = cfg.federations['f1'].broker_config
        bc.host = '192.168.1.10'
        m._start_local_federation_broker(bc, 'f1')
        assert popen.calls[0].cmd[-2:] == ['--name=f1.broker', '--local_interface=0.0.0.0']


# ---- __file__-relative paths -------------------------------------------------------------------------------

class TestPaths:
    def test_local_federate_launcher_script(self, tmp_path, popen):
        cfg = scenario({'f1': {'a': {}}})
        m = manager_for_paths(cfg, tmp_path)
        fed = cfg.federations['f1'].federate_configs['a']
        m._create_local_federate('a', fed, 'f1')
        cmd = popen.calls[0].cmd
        assert cmd[0] == sys.executable and cmd[1] == str(ROOT / 'src' / 'core' / 'federate_launcher.py')
        assert Path(cmd[1]).is_file()
        assert cmd[2:4] == ['--name', 'a'] and '--log-file' in cmd

    def test_rsync_deploy_root_is_project_root(self, tmp_path, monkeypatch):
        m = manager_for_paths(remote_cfg(), tmp_path)
        m.remote_executors = {}
        ex = MagicMock()
        ex.run.return_value = (0, '', '')
        patched = 0
        # RemoteExecutor is looked up in whichever module owns it: patch every candidate that has it.
        for name in ('core.ScenarioManager', 'core.orchestration.federate_launching'):
            mod = sys.modules.get(name)
            if mod is not None and hasattr(mod, 'RemoteExecutor'):
                monkeypatch.setattr(mod, 'RemoteExecutor', MagicMock(return_value=ex))
                patched += 1
        assert patched
        m._setup_remote_execution()
        ex.deploy.assert_called_once_with(str(ROOT))

    def test_collect_uses_project_results_dir(self, tmp_path):
        m = manager_for_paths(remote_cfg(), tmp_path)
        ex = MagicMock()
        m.remote_executors = {'gpu': ex}
        m._collect_remote_results()
        calls = {c.args[0]: c.args[1] for c in ex.collect.call_args_list}
        assert calls['/w/results/t/' + m.simulation_id[-15:]] == str(ROOT / 'results' / 't' / m.simulation_id[-15:])

    def test_csv_base_dir_is_src_models(self, tmp_path):
        mgr = make_manager(scenario({'f1': {'a': {}}}))
        mgr.simulation_id = 'sim'
        m = mgr._catalog_prep()
        assert m._resolve_csv_path_for_base_reader('x/y.csv') == str(ROOT / 'src' / 'models' / 'x' / 'y.csv')
        assert m._resolve_csv_path_for_base_reader('/abs/y.csv') == '/abs/y.csv'


# ---- perf.json ----------------------------------------------------------------------------------------------

class TestPerfLog:
    def _manager(self, tmp_path, monkeypatch, results_dir):
        monkeypatch.setenv('COSIM_PERF_LOG', '1')
        m = manager_for_paths(scenario({'f1': {'a': {}}}, name='r1bperf'), tmp_path).run_metrics
        m.perf_enabled = True
        m.perf = {'broker_setup_s': 1.5, 'federate_spawn_s': 2.5}
        m.perf_failure_reason = 'boom'
        m.results_dir = str(results_dir) if results_dir is not None else None
        from datetime import datetime
        m.metrics['setup_start'] = datetime.fromtimestamp(100.0)
        m.metrics['phase_durations']['setup_duration'] = 7.0
        m.metrics['phase_durations']['simulation_duration'] = 9.0
        return m

    def _fragment(self, d):
        (d / 'f1').mkdir(parents=True, exist_ok=True)
        (d / 'f1' / 'a_perf_fragment.json').write_text(json.dumps(
            {'ready_at': 103.0, 'first_tick_start': 200.0, 'last_tick_end': 210.0, 'n_ticks': 3,
             'tick_times': [1.0, 2.0, 3.0], 'failure_mode': None}))

    def test_perf_json_with_results_dir(self, tmp_path, monkeypatch):
        rd = tmp_path / 'res'
        m = self._manager(tmp_path, monkeypatch, rd)
        self._fragment(rd)
        m.write_perf_log(m.results_dir)
        assert json.loads((rd / 'perf.json').read_text()) == {
            'sim_id': m.simulation_id[-15:], 'scenario_name': 'r1bperf', 'setup_s': 3.0, 'broker_setup_s': 1.5,
            'federate_spawn_s': 2.5, 'sim_wall_s': 10.0, 'n_ticks': 3, 'tick_mean_s': 2.0, 'tick_median_s': 2.0,
            'tick_p95_s': 3.0, 'failure_mode': 'boom'}

    def test_perf_json_default_location_is_project_results(self, tmp_path, monkeypatch):
        m = self._manager(tmp_path, monkeypatch, None)
        target = ROOT / 'results' / 'r1bperf' / m.simulation_id[-15:]
        try:
            m.write_perf_log(m.results_dir)
            assert (target / 'perf.json').is_file()
        finally:
            shutil.rmtree(ROOT / 'results' / 'r1bperf', ignore_errors=True)

    def test_noop_when_disabled(self, tmp_path, monkeypatch):
        rd = tmp_path / 'res'
        m = self._manager(tmp_path, monkeypatch, rd)
        m.perf_enabled = False
        m.write_perf_log(m.results_dir)
        assert not (rd / 'perf.json').exists()
