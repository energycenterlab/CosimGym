"""Shared helpers of the ScenarioManager characterization tests (R0): no Redis, no HELICS, no ports."""
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from core.ScenarioManager import ScenarioManager  # noqa: E402
from models.model_catalog.catalog_loader import CATEGORY_MAP, DEFAULT_CATEGORY  # noqa: E402
from utils.config_dataclasses import ScenarioConfig  # noqa: E402

# `core.ScenarioManager` is shadowed by the class in the package namespace: use sys.modules for the module.
sm_module = sys.modules['core.ScenarioManager']


class FakeRedis:
    """Just `get_json`, with the keys `catalog_loader.upload_catalog` writes, built from catalog.yaml."""

    def __init__(self):
        models = yaml.safe_load((ROOT / 'src/models/model_catalog/catalog.yaml').read_text())['models']
        self.docs, index = {}, {}
        for name, data in models.items():
            cat = CATEGORY_MAP.get(data.get('category', DEFAULT_CATEGORY), DEFAULT_CATEGORY)
            self.docs[f'catalog:{cat}:{name}'] = {'name': name, **data}
            index.setdefault(cat, []).append(name)
        self.docs['catalog:index'] = index

    def get_json(self, key):
        return self.docs.get(key)


def make_manager(config: ScenarioConfig, redis=None) -> ScenarioManager:
    """A ScenarioManager built like tests/test_scenario_manager_remote.py does: `__init__` bypassed."""
    mgr = object.__new__(ScenarioManager)
    mgr.config = config
    mgr.scenario_name = config.name
    mgr.logger = logging.getLogger('sm_harness')
    mgr.start_time = datetime.fromisoformat(config.start_time)
    mgr.end_time = datetime.fromisoformat(config.end_time)
    mgr.duration_time = None
    mgr.redis_client = redis if redis is not None else FakeRedis()
    mgr.dynamic_catalog_index_key = None
    attach_collaborators(mgr)
    return mgr


def attach_collaborators(mgr):
    """What ``ScenarioManager.__init__`` builds after the logging system exists (``__init__`` is bypassed here)."""
    from core.orchestration.run_metrics import RunMetrics
    from core.orchestration.brokers import BrokerSupervisor
    from core.orchestration.federate_launching import FederateLauncher
    logger_system = getattr(mgr, 'logger_system', None)
    sim_id = getattr(mgr, 'simulation_id', 'sim')
    mgr.run_metrics = RunMetrics(mgr.logger, logger_system, mgr.scenario_name, sim_id)
    mgr.brokers = BrokerSupervisor(mgr.config, mgr.logger, logger_system, mgr.run_metrics)
    mgr.launcher = FederateLauncher(mgr.config, mgr.logger, logger_system, mgr.run_metrics, mgr.brokers, mgr.scenario_name, sim_id)


def planner(config: ScenarioConfig, redis=None):
    """The SyncPlanner of a manager built by make_manager (same config, logger, run window, engine lookup)."""
    return make_manager(config, redis)._sync_planner()


def scenario(federates, *, synchronization=None, rl=None, name='t', horizon_s=3600, brokers=None, federate_extra=None):
    """ScenarioConfig from {federation: {federate: {real_period, subscribes: [(key, targets, causality)], time_offset}}}."""
    feds = {}
    for fname, members in federates.items():
        confs = {}
        for n, spec in members.items():
            timing = {'real_period': spec.get('real_period', 1)}
            if 'time_offset' in spec:
                timing['time_offset'] = spec['time_offset']
            conf = {'type': 'base', 'timing_configs': timing,
                    'model_configs': {'instantiation': {'model_name': spec.get('model', 'sync_probe')}},
                    'memory_config': {}}
            subs = [{'key': k, 'type': 'float', 'units': '-', 'targets': t, **({'causality': c} if c else {})}
                    for k, t, c in spec.get('subscribes', [])]
            pubs = [{'key': k, 'type': 'float', 'units': '-'} for k in spec.get('publishes', ['t_sim'])]
            conf.update((federate_extra or {}).get(n, {}))
            conf['connections'] = {'publishes': pubs, 'subscribes': subs}
            confs[n] = conf
        feds[fname] = {'federate_configs': confs, **({'broker_config': brokers[fname]} if brokers and fname in brokers else {})}
    raw = {'name': name, 'start_time': '2024-01-01T00:00:00',
           'end_time': datetime.fromisoformat('2024-01-01T00:00:00').replace(
               hour=horizon_s // 3600 % 24, minute=horizon_s % 3600 // 60, second=horizon_s % 60).isoformat(),
           'memory_config': {}, 'federations': feds}
    if synchronization is not None:
        raw['synchronization'] = synchronization
    if rl is not None:
        raw['reinforcement_learning_config'] = rl
    return ScenarioConfig.model_validate(raw)
