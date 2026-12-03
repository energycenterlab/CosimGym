"""
test_sync_planner_s3.py — S3 of docs/changes_reports/synchronization_semantics_plan.md.

Manual offsets are an expert mode with an "all or none" rule per weakly connected component (all arcs, any
federation): every federate declares `time_offset` -> manual (kept, validated); otherwise -> WARNING and the
automatic offsets replace all of them. Manual same_step arcs must satisfy off_p < off_c (error otherwise); a
next_step arc at equal offsets is valid (HELICS gives delay 1). With `cycles: auto_break` the arcs to break in a
manual cycle follow the offsets (off_p >= off_c), not the heuristic. `auto_offset.enabled` /
`override_existing_offsets` are gone. No Redis, no HELICS.
"""
import logging

import pytest

from sm_harness import planner, scenario
from utils.config_dataclasses import AutoOffsetConfig, SynchronizationConfig


def sub(key, target, causality=None):
    return (key, [target], causality)


def run(spec, **kw):
    cfg = scenario(spec, **kw)
    p = planner(cfg)
    p._scenario_setup_timing_vars()
    return cfg, p


def fed(cfg, name, f='f1'):
    return cfg.federations[f].federate_configs[name]


def offsets(cfg, f='f1'):
    return {n: x.timing_configs.time_offset for n, x in cfg.federations[f].federate_configs.items()}


def sources(cfg, f='f1'):
    return {n: x.timing_configs.time_offset_source for n, x in cfg.federations[f].federate_configs.items()}


def chain(oa=None, ob=None, oc=None):  # a -> b -> c, same_step; offset None = not declared
    def f(o, subs=()):
        return {**({'time_offset': o} if o is not None else {}), 'subscribes': list(subs)}
    return {'f1': {'a': f(oa), 'b': f(ob, [sub('in_1', 'a.0/t_sim')]), 'c': f(oc, [sub('in_1', 'b.0/t_sim')])}}


def ring(oy=None, oz=None, ox=None):  # x <- z, y <- x, z <- y  (all same_step)
    def f(o, target):
        return {**({'time_offset': o} if o is not None else {}), 'subscribes': [sub('in_1', f'{target}.0/t_sim')]}
    return {'f1': {'x': f(ox, 'z'), 'y': f(oy, 'x'), 'z': f(oz, 'y')}}


# ------------------------------------------------------------------ all or none

def test_all_declared_component_is_manual_and_untouched(caplog):
    with caplog.at_level(logging.WARNING):
        cfg, _ = run(chain(0.3, 0.4, 0.5))
    assert offsets(cfg) == {'a': 0.3, 'b': 0.4, 'c': 0.5}
    assert set(sources(cfg).values()) == {'manual'}
    assert not caplog.records


def test_mixed_component_warns_and_everything_becomes_automatic(caplog):
    with caplog.at_level(logging.WARNING):
        cfg, _ = run(chain(0.3, None, 0.5))
    assert offsets(cfg) == {'a': 0.0, 'b': 0.1, 'c': 0.2}
    assert set(sources(cfg).values()) == {'auto'}
    msg = [r.message for r in caplog.records if 'time_offset' in r.message]
    assert len(msg) == 1 and all(n in msg[0] for n in ('a', 'b', 'c'))  # lists the federates


def test_none_declared_stays_silent(caplog):
    with caplog.at_level(logging.WARNING):
        run(chain())
    assert not caplog.records


def test_components_are_judged_independently():
    spec = chain(0.3, 0.4, 0.5)
    spec['f1'].update({'p': {'time_offset': 0.7}, 'q': {'subscribes': [sub('in_1', 'p.0/t_sim')]}})  # p declared, q not
    cfg, _ = run(spec)
    assert offsets(cfg) == {'a': 0.3, 'b': 0.4, 'c': 0.5, 'p': 0.0, 'q': 0.1}
    assert [sources(cfg)[n] for n in 'abcpq'] == ['manual'] * 3 + ['auto'] * 2


def test_component_spans_federations():
    spec = {'f1': {'a': {'time_offset': 0.2}}, 'f2': {'b': {'subscribes': [sub('in_1', 'a.0/t_sim')]}}}
    cfg, _ = run(spec)
    assert offsets(cfg, 'f1') == {'a': 0.0} and offsets(cfg, 'f2') == {'b': 0.1}  # b undeclared -> mixed


def test_isolated_federate_keeps_its_declared_offset():
    cfg, _ = run({'f1': {'a': {'time_offset': 0.4}, 'b': {}}})
    assert offsets(cfg) == {'a': 0.4, 'b': 0.0}
    assert sources(cfg) == {'a': 'manual', 'b': 'auto'}


# ------------------------------------------------------------------ validation of manual offsets

@pytest.mark.parametrize('oa, ob', [(0.5, 0.2), (0.3, 0.3)])
def test_manual_same_step_against_the_order_is_an_error(oa, ob):
    with pytest.raises(RuntimeError, match='same_step') as e:
        run(chain(oa, ob, 0.9))
    assert 'a' in str(e.value) and 'b' in str(e.value) and 'time_offset' in str(e.value)


def test_error_lists_every_violation():
    with pytest.raises(RuntimeError) as e:
        run(chain(0.5, 0.2, 0.1))
    assert 'a->b' in str(e.value) and 'b->c' in str(e.value)


def test_manual_next_step_at_equal_offsets_is_valid_and_not_staged():
    spec = {'f1': {'a': {'time_offset': 0.1}, 'b': {'time_offset': 0.1, 'subscribes': [sub('in_1', 'a.0/t_sim', 'next_step')]}}}
    cfg, _ = run(spec)
    assert fed(cfg, 'b').connections.subscribes[0].staged is False


# ------------------------------------------------------------------ auto_break follows the manual order

def test_auto_break_breaks_the_arc_that_goes_against_the_offsets():
    # the heuristic alone breaks x.in_1 (z->x); manual offsets x=0.3 > y=0.1 make x->y (y.in_1) the closing arc
    cfg, _ = run(ring(oy=0.1, oz=0.2, ox=0.3))
    s = {n: fed(cfg, n).connections.subscribes[0] for n in 'xyz'}
    assert [(n, s[n].causality, s[n].causality_origin) for n in 'xyz'] == [
        ('x', 'same_step', 'default'), ('y', 'next_step', 'auto_break'), ('z', 'same_step', 'default')]
    assert offsets(cfg) == {'x': 0.3, 'y': 0.1, 'z': 0.2}  # offsets untouched
    assert s['y'].staged is False  # order already gives delay 1


def test_auto_break_with_equal_manual_offsets_in_a_cycle_breaks_both_directions():
    spec = {'f1': {'a': {'time_offset': 0.1, 'subscribes': [sub('i', 'b.0/t_sim')]},
                   'b': {'time_offset': 0.1, 'subscribes': [sub('i', 'a.0/t_sim')]}}}
    cfg, _ = run(spec)
    assert all(fed(cfg, n).connections.subscribes[0].causality == 'next_step' for n in 'ab')


def test_cycles_error_with_manual_offsets_suggests_the_manual_arc():
    with pytest.raises(RuntimeError, match='same_step dependency cycles') as e:
        run(ring(oy=0.1, oz=0.2, ox=0.3), synchronization={'cycles': 'error'})
    assert 'x->y' in str(e.value)


def test_backward_arc_outside_any_cycle_is_an_error_even_with_auto_break():
    with pytest.raises(RuntimeError, match='same_step'):
        run(chain(0.5, 0.2, 0.9))


# ------------------------------------------------------------------ legacy keys are gone

def test_legacy_auto_offset_keys_are_dropped_from_the_schema():
    assert set(AutoOffsetConfig.model_fields) == {'offset_step'}
    cfg = SynchronizationConfig(auto_offset={'enabled': False, 'override_existing_offsets': True, 'offset_step': 0.2})
    assert cfg.auto_offset.offset_step == 0.2 and not hasattr(cfg.auto_offset, 'enabled')


def test_old_yaml_keys_do_not_change_the_plan():
    cfg, _ = run(chain(0.3, 0.4, 0.5), synchronization={'auto_offset': {'enabled': False, 'override_existing_offsets': True}})
    assert offsets(cfg) == {'a': 0.3, 'b': 0.4, 'c': 0.5}


# ------------------------------------------------------------------ execution plan

def test_execution_plan_records_manual_source():
    _, p = run(chain(0.3, 0.4, 0.5))
    assert {f['time_offset_source'] for f in p.execution_plan['federates'].values()} == {'manual'}
    assert {f['stage'] for f in p.execution_plan['federates'].values()} == {None}  # a topological stage means nothing for manual offsets


def test_manual_scenario_file_keeps_offsets_and_breaks_the_backward_arc():
    from sm_harness import FakeRedis, make_manager
    from utils.config_reader import read_scenario_config
    cfg = read_scenario_config('sync_manual_offsets_test')
    m = make_manager(cfg, FakeRedis())
    m._setup_classic_scenario = m._scenario_setup_timing_vars
    m._setup_scenario()
    f = cfg.federations['federation_1'].federate_configs
    assert [f[n].timing_configs.time_offset for n in ('weather_federate', 'pid_federate', 'heatpump_federate', 'building_federate')] == [0.0, 0.1, 0.2, 0.3]
    assert {x.timing_configs.time_offset_source for x in f.values()} == {'manual'}
    assert [s.causality_origin for s in f['pid_federate'].connections.subscribes] == ['auto_break']
