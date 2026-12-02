"""
test_sync_planner_s1.py — S1 of docs/changes_reports/synchronization_semantics_plan.md.

Causality is resolved once and persisted on the subscription; per arc the planner picks ONE mechanism
(HELICS order via time offsets, or staging in the federate), never both. No Redis, no HELICS.
"""
import logging

import pytest

from sm_harness import planner, scenario, ROOT
from utils.config_reader import read_scenario_config


def sub(key, target, causality=None):
    return (key, [target], causality)


def run(spec, **kw):
    cfg = scenario(spec, **kw)
    planner(cfg)._scenario_setup_timing_vars()
    return cfg


def fed(cfg, name, f='f1'):
    return cfg.federations[f].federate_configs[name]


def staged(cfg, name, i=0):
    return fed(cfg, name).connections.subscribes[i].staged


def offsets(cfg):
    return {n: f.timing_configs.time_offset for n, f in cfg.federations['f1'].federate_configs.items()}


def loop(back='next_step'):  # x <- z (back), y <- x, z <- y
    return {'f1': {'x': {'subscribes': [sub('in_1', 'z.0/t_sim', back)]},
                   'y': {'subscribes': [sub('in_1', 'x.0/t_sim')]},
                   'z': {'subscribes': [sub('in_1', 'y.0/t_sim')]}}}


# ------------------------------------------------------------------ step 1: causality resolved once

def test_default_causality_applies_to_unmarked_subscription():  # F-05
    spec = {'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim')]}}}
    cfg = run(spec, synchronization={'default_subscription_causality': 'next_step'})
    s = fed(cfg, 'b').connections.subscribes[0]
    assert (s.causality, s.causality_origin) == ('next_step', 'default')


def test_resolved_causality_is_persisted_with_origin():
    cfg = run(loop())
    assert [(fed(cfg, n).connections.subscribes[0].causality, fed(cfg, n).connections.subscribes[0].causality_origin)
            for n in 'xyz'] == [('next_step', 'declared'), ('same_step', 'default'), ('same_step', 'default')]


def test_subscription_without_causality_is_none_in_schema():
    cfg = scenario({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim')]}}})
    assert fed(cfg, 'b').connections.subscribes[0].causality is None


# ------------------------------------------------------------------ steps 4-6: one mechanism per arc

def test_backward_next_step_uses_order_not_staging():  # the double delay of KNOWN_ISSUES §16
    cfg = run(loop())
    assert offsets(cfg) == {'x': 0.0, 'y': 0.1, 'z': 0.2}
    assert staged(cfg, 'x') is False


def test_forward_next_step_with_parallel_same_step_path_uses_staging():
    spec = {'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim'), sub('in_2', 'a.0/t_sim', 'next_step')]}}}
    cfg = run(spec)
    assert offsets(cfg) == {'a': 0.0, 'b': 0.1}
    assert (staged(cfg, 'b', 0), staged(cfg, 'b', 1)) == (False, True)


def test_isolated_next_step_is_ordered_consumer_first():
    cfg = run({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim', 'next_step')]}}})
    assert offsets(cfg) == {'b': 0.0, 'a': 0.1}
    assert staged(cfg, 'b') is False


def test_reciprocal_next_step_one_ordered_one_staged():
    spec = {'f1': {'a': {'subscribes': [sub('in_1', 'b.0/t_sim', 'next_step')]},
                   'b': {'subscribes': [sub('in_1', 'a.0/t_sim', 'next_step')]}}}
    cfg = run(spec)
    assert (staged(cfg, 'a'), staged(cfg, 'b')) == (False, True)
    assert offsets(cfg)['a'] < offsets(cfg)['b']


def test_same_step_never_staged():
    cfg = run(loop())
    assert staged(cfg, 'y') is False and staged(cfg, 'z') is False


def test_stage_and_offset_source_are_recorded():
    cfg = run(loop())
    t = fed(cfg, 'z').timing_configs
    assert (t.stage, t.time_offset_source) == (2, 'auto')


# ------------------------------------------------------------------ manual offsets: mechanism from the final offsets

def test_manual_offsets_choose_mechanism_per_arc(caplog):
    spec = {'f1': {'a': {'time_offset': 0.3}, 'b': {'time_offset': 0.1, 'subscribes': [sub('in_1', 'a.0/t_sim', 'next_step')]},
                   'c': {'time_offset': 0.5, 'subscribes': [sub('in_1', 'a.0/t_sim', 'next_step')]}}}
    cfg = run(spec)
    assert (staged(cfg, 'b'), staged(cfg, 'c')) == (False, True)  # a after b: ordered; a before c: staged
    assert fed(cfg, 'a').timing_configs.time_offset_source == 'manual'


def test_same_step_against_manual_order_warns_not_raises(caplog):  # error is S3
    spec = {'f1': {'a': {'time_offset': 0.2}, 'b': {'time_offset': 0.2, 'subscribes': [sub('in_1', 'a.0/t_sim')]}}}
    with caplog.at_level(logging.WARNING):
        run(spec)
    assert any('same_step' in r.message and 'offset' in r.message for r in caplog.records)


def test_equal_manual_offsets_next_step_not_staged():  # S0(e): HELICS gives the k-1 value at equal time
    spec = {'f1': {'a': {'time_offset': 0.1}, 'b': {'time_offset': 0.1, 'subscribes': [sub('in_1', 'a.0/t_sim', 'next_step')]}}}
    assert staged(run(spec), 'b') is False


def test_fast_producer_staged_warns(caplog):
    spec = {'f1': {'a': {'real_period': 1}, 'b': {'real_period': 15, 'subscribes': [sub('in_1', 'a.0/t_sim'), sub('in_2', 'a.0/t_sim', 'next_step')]}}}
    with caplog.at_level(logging.WARNING):
        cfg = run(spec)
    assert staged(cfg, 'b', 1) is True
    assert any('faster' in r.message for r in caplog.records)


# ------------------------------------------------------------------ federate side

def _federate(subs):
    from core.BaseFederate import BaseFederate

    class S:
        name = 'm.0/x'

        def is_updated(self):
            return True

    b = object.__new__(BaseFederate)
    b.logger = logging.getLogger('t')
    b.inputs, b._deferred_inputs, b.time_granted = {'m.0': {}}, {'m.0': {}}, 0
    b._read_subscription_value = lambda s: 7.0
    b.subs = [{'entity_name': 'm.0', 'subid': S(), **d} for d in subs]
    return b


def test_federate_stages_only_when_planner_says_so():
    b = _federate([{'causality': 'next_step', 'staged': False}])
    b._receive_inputs()
    assert b.inputs['m.0']['x'] == 7.0 and b._deferred_inputs['m.0'] == {}
    b = _federate([{'causality': 'next_step', 'staged': True}])
    b._receive_inputs()
    assert 'x' not in b.inputs['m.0'] and b._deferred_inputs['m.0'] == {'x': 7.0}


def test_federate_without_staged_key_does_not_stage():  # InterfaceFederate builds its subs without it
    b = _federate([{'causality': 'same_step'}])
    b._receive_inputs()
    assert b._deferred_inputs['m.0'] == {}


def test_register_subs_copies_staged_from_config():
    from core.BaseFederate import BaseFederate
    src = open(ROOT / 'src/core/BaseFederate.py').read()
    assert "sub['staged']" in src and 'staged' in BaseFederate._register_subs.__code__.co_consts + BaseFederate._register_subs.__code__.co_names


# ------------------------------------------------------------------ the probe scenario (S0) planned as expected

def test_probe_scenario_mechanisms():
    cfg = read_scenario_config('sync_delay_probe')
    from sm_harness import FakeRedis, make_manager
    m = make_manager(cfg, FakeRedis())
    m._setup_classic_scenario = m._scenario_setup_timing_vars
    m._setup_scenario()
    f = cfg.federations['federation_1'].federate_configs
    assert f['p_x'].connections.subscribes[0].staged is False       # (c) backward: ordered
    assert f['p_b'].connections.subscribes[1].staged is True        # (b) forward next_step with a same_step path
