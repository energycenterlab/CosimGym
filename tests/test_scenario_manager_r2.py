"""
test_scenario_manager_r2.py — one test group per R2 fix (F-06..F-25) of the ScenarioManager refactor.
Each test was written first and fails on the pre-fix HEAD. No Redis, no HELICS, no process.

Run: pytest tests/test_scenario_manager_r2.py -v
"""
import gc
import json
import shutil
import signal
import threading
import warnings
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from test_scenario_manager_brokers import normalized, two_feds
from sm_harness import make_manager, scenario, sm_module
from test_scenario_manager_r1b_freeze import manager_for_paths, popen, remote_cfg  # noqa: F401  (popen is a fixture)


# ---- F-24: _setup_results_folder closes metadata.json --------------------------------------------------------

class TestF24ResultsFolder:
    def test_metadata_file_is_closed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sm_module, '__file__', str(tmp_path / 'src' / 'core' / 'ScenarioManager.py'))
        m = make_manager(scenario({'f1': {'a': {}}}))
        m.simulation_id = 'sim_20260101_000000'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            m._setup_results_folder()
            gc.collect()
        assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
        meta = json.loads((tmp_path / 'results' / m.scenario_name / m.simulation_id[-15:] / 'metadata.json').read_text())
        assert meta['simulation_id'] == m.simulation_id


# ---- F-20: _emergency_cleanup phase key + guarded redis delete -----------------------------------------------

class RaisingRedis:
    def delete(self, key):
        raise ConnectionError('redis is gone')


def cleanup_manager(redis):
    m = make_manager(scenario({'f1': {'a': {}}}))
    m.logger_system = MagicMock()
    m.logger_system.get_log_paths.return_value = {'scenario_log_dir': 'x', 'manager_logs': 'x', 'broker_logs': 'x', 'federate_logs': 'x'}
    m._cleanup_done, m._cleanup_lock = False, threading.Lock()
    m.redis_client, m.redis_key = redis, 'cosim:cfg'
    m.metrics['simulation_start'] = datetime.now()
    m._write_perf_log = MagicMock()
    m._prune_empty_results_folder = MagicMock()
    return m


class TestF20Cleanup:
    def test_cleanup_duration_uses_declared_key(self):
        m = cleanup_manager(MagicMock())
        m._emergency_cleanup(success=True)
        durations = m.metrics['phase_durations']
        assert durations['cleanup_duration'] is not None and 'cleanup' not in durations

    def test_failing_redis_delete_does_not_skip_the_rest_of_cleanup(self):
        m = cleanup_manager(RaisingRedis())
        m._emergency_cleanup()
        m._write_perf_log.assert_called_once()
        m._prune_empty_results_folder.assert_called_once()


# ---- F-21: the manager closes its copy of a local federate's stdio file --------------------------------------

class TestF21StdioClosed:
    def test_stdio_file_closed_after_spawn(self, tmp_path, popen):  # noqa: F811
        cfg = scenario({'f1': {'a': {}}})
        m = manager_for_paths(cfg, tmp_path)
        m._create_local_federate('a', cfg.federations['f1'].federate_configs['a'], 'f1')
        assert popen.calls[0].kw['stdout'].closed

    def test_stdio_file_closed_when_spawn_fails(self, tmp_path, monkeypatch):
        opened = []

        def boom(cmd, **kw):
            opened.append(kw['stdout'])
            raise OSError('no exec')
        monkeypatch.setattr('subprocess.Popen', boom)
        cfg = scenario({'f1': {'a': {}}})
        m = manager_for_paths(cfg, tmp_path)
        with pytest.raises(OSError):
            m._create_local_federate('a', cfg.federations['f1'].federate_configs['a'], 'f1')
        assert opened[0].closed


# ---- F-07: the signal handler exits with 128 + signum --------------------------------------------------------

class TestF07SignalExit:
    @pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM])
    def test_exit_code_is_128_plus_signum(self, signum):
        saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}  # the handler sets SIG_IGN
        try:
            m = make_manager(scenario({'f1': {'a': {}}}))
            m._emergency_cleanup = MagicMock()
            with pytest.raises(SystemExit) as exc:
                m._signal_handler(signum, None)
            assert exc.value.code == 128 + signum
            m._emergency_cleanup.assert_called_once_with()
        finally:
            for s, h in saved.items():
                signal.signal(s, h)


# ---- F-23: no '' in the broker argv; broker_logger bound before the try --------------------------------------

class TestF23BrokerStart:
    def test_missing_helics_broker_raises_runtime_error_not_unbound_local(self, tmp_path, popen, monkeypatch):  # noqa: F811
        cfg = scenario({'f1': {'a': {}}})
        m = manager_for_paths(cfg, tmp_path)
        b = m.brokers
        monkeypatch.setattr(shutil, 'which', lambda name: None)
        with pytest.raises(RuntimeError, match='helics_broker executable not found'):
            b._start_local_federation_broker(cfg.federations['f1'].broker_config, 'f1')


# ---- F-08: main() exits non-zero when the scenario raises ----------------------------------------------------

class TestF08MainExitCode:
    def test_exception_gives_exit_code_1_and_keeps_the_message(self, monkeypatch, capsys):
        def boom(name):
            raise ValueError('bad scenario')
        monkeypatch.setattr(sm_module, 'ScenarioManager', boom)
        with pytest.raises(SystemExit) as exc:
            sm_module.main('nope')
        assert exc.value.code == 1
        assert 'bad scenario' in capsys.readouterr().out


# ---- F-25: Redis keys have no TTL and are deleted explicitly by the cleanup ----------------------------------

class RecordingRedis:
    def __init__(self):
        self.set_calls, self.deleted = [], []

    def set_json(self, key, data, expire_seconds=None):
        self.set_calls.append((key, expire_seconds))
        return True

    def get_json(self, key):
        return None

    def delete(self, key):
        self.deleted.append(key)
        return True


class TestF25RedisKeys:
    def test_config_and_override_keys_are_written_without_ttl(self):
        redis = RecordingRedis()
        cfg = scenario({'f1': {'a': {'model': 'base_csv_reader'}}})
        m = make_manager(cfg, redis)
        m.simulation_id = 'sim1'
        prep = m._catalog_prep()
        prep._build_dynamic_base_csv_specs = lambda *a, **k: {}
        prep._upload_config('cosim:config:sim1')
        prep._enrich_dynamic_catalog_metadata()
        assert len(redis.set_calls) == 3  # config + 1 override + index
        assert all(ttl is None for _, ttl in redis.set_calls)

    def test_spawn_keys_are_written_without_ttl(self, tmp_path):
        redis = RecordingRedis()
        m = manager_for_paths(remote_cfg(), tmp_path)
        m.redis_client = redis
        m._redis_port, m._redis_db = 6379, 0
        m.remote_executors = {'gpu': MagicMock()}
        m._pending_remote_federates = {'gpu': [{'name': 'a'}]}
        m._spawn_remote_batches()
        assert [k for k, _ in redis.set_calls] == ['cosim:spawn:scn_20240101_120000_abcd:gpu']
        assert all(ttl is None for _, ttl in redis.set_calls)

    def test_cleanup_deletes_config_spawn_override_and_index_keys(self):
        redis = RecordingRedis()
        m = cleanup_manager(redis)
        m.launcher._spawn_keys.append('cosim:spawn:s:gpu')
        m._override_keys = ['cosim:catalog_override:s:f1:a:0']
        m.dynamic_catalog_index_key = 'cosim:catalog_override_index:s'
        m._emergency_cleanup(success=True)
        assert set(redis.deleted) == {'cosim:cfg', 'cosim:spawn:s:gpu', 'cosim:catalog_override:s:f1:a:0',
                                      'cosim:catalog_override_index:s'}


# ---- F-06: a zmq broker owns a block of ports: advertised, +1, and its cores at +5 .. +4+n ------------------

class TestF06ZmqPortBlocks:
    ADJACENT = list(range(23400, 23460))  # what a real scan hands out on a quiet machine

    @staticmethod
    def blocks(cfg, m):
        """Measured with `ss` on HELICS 3.6.1: broker P, P+1; its n cores bind P+5 .. P+4+n."""
        fed = [(f.broker_config.port, len(f.federate_configs)) for f in cfg.federations.values()]
        return [set(range(p, p + 5 + n)) for p, n in fed + [(m._hierarchy_broker_config.port, len(fed))]]

    def test_auto_assigned_zmq_blocks_do_not_overlap(self):
        cfg, m, _ = normalized(two_feds(), ports=self.ADJACENT, brokers={'f1': {'core_type': 'zmq'}})
        blocks = self.blocks(cfg, m)
        assert len(blocks) == 3 and len(set.union(*blocks)) == sum(map(len, blocks))

    def test_auto_port_skips_the_block_of_a_user_specified_zmq_port(self):
        cfg, m, _ = normalized(two_feds(), ports=self.ADJACENT, brokers={'f1': {'core_type': 'zmq', 'port': 23400}})
        blocks = self.blocks(cfg, m)
        assert cfg.federations['f1'].broker_config.port == 23400
        assert len(set.union(*blocks)) == sum(map(len, blocks))

    def test_tcp_still_asks_for_exactly_the_brokers_it_needs(self):
        _, _, asked = normalized(two_feds(), ports=self.ADJACENT)
        assert asked[0][0] == 3
