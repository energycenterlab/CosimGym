"""
test_sync_planner_s5.py — S5 of docs/changes_reports/synchronization_semantics_plan.md: ``scheme: parallel``.

Every arc is next_step, all offsets are 0, nothing is staged: at equal time HELICS never delivers the value of the
same instant, so the delay is naturally 1 tick (measured in S0(e), re-measured by `sync_parallel_probe`).
Combinations that would break that guarantee are errors. No Redis, no HELICS.
"""
import logging

import pytest
from pydantic import ValidationError

from sm_harness import planner, scenario


def sub(key, target, causality=None):
    return (key, [target], causality)


def plan(spec, scheme='parallel', **kw):
    sync = {'scheme': scheme, **kw.pop('synchronization', {})} if scheme else kw.pop('synchronization', None)
    p = planner(scenario(spec, synchronization=sync, **kw))
    p._scenario_setup_timing_vars()
    return p


# chain a -> b -> c plus the backward arc c -> a (same_step cycle a,b,c in sequential)
CYCLE = {'f1': {'a': {'subscribes': [sub('in_1', 'c.0/t_sim', 'same_step')]},
                'b': {'subscribes': [sub('in_1', 'a.0/t_sim', 'same_step')]},
                'c': {'subscribes': [sub('in_1', 'b.0/t_sim', 'same_step')]}}}


def subs(p):
    return [s for f in p.config.federations.values() for fed in f.federate_configs.values() for s in fed.connections.subscribes]


def test_scheme_defaults_to_sequential_and_rejects_unknown_values():
    assert scenario(CYCLE).synchronization.scheme == 'sequential'
    with pytest.raises(ValidationError):
        scenario(CYCLE, synchronization={'scheme': 'jacobi'})


def test_parallel_turns_every_arc_into_unstaged_next_step_with_offset_zero():
    p = plan({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim', 'same_step'), sub('in_2', 'a.0/t_sim', 'next_step')]},
                     'c': {'real_period': 5, 'subscribes': [sub('in_1', 'b.0/t_sim')]}}})
    assert [s.causality for s in subs(p)] == ['next_step'] * 3
    assert not any(s.staged for s in subs(p))
    for fed in p.config.federations['f1'].federate_configs.values():
        t = fed.timing_configs
        assert (t.time_offset, t.stage, t.time_offset_source) == (0.0, 0, 'auto')


def test_converted_arcs_are_labelled_and_declared_next_step_is_left_alone():
    p = plan({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim', 'same_step'), sub('in_2', 'a.0/t_sim', 'next_step')]}}})
    assert [s.causality_origin for s in subs(p)] == ['parallel', 'declared']


def test_same_step_cycle_is_not_an_error_nor_broken_under_parallel():
    p = plan(CYCLE, synchronization={'cycles': 'error'})
    assert p.execution_plan['cycles'] == []
    assert [s.causality for s in subs(p)] == ['next_step'] * 3
    assert not any('cycle' in w for w in p.execution_plan['warnings'])


def test_sequential_is_unchanged_by_an_explicit_scheme():
    a, b = plan(CYCLE, scheme=None), plan(CYCLE, scheme='sequential')
    assert a.execution_plan == b.execution_plan and a.execution_plan['scheme'] == 'sequential'
    assert a.execution_plan['cycles']  # auto_break still breaks the cycle


def test_multirate_producer_faster_than_consumer_is_not_staged():
    p = plan({'f1': {'fast': {}, 'slow': {'real_period': 15, 'subscribes': [sub('in_1', 'fast.0/t_sim', 'next_step')]}}})
    assert not any(s.staged for s in subs(p))
    assert not any('staged' in w for w in p.execution_plan['warnings'])


def test_execution_plan_reports_scheme_and_counts_instead_of_listing_arcs(caplog):
    with caplog.at_level(logging.INFO):
        p = plan(CYCLE)
    ep = p.execution_plan
    assert ep['scheme'] == 'parallel' and ep['arcs_total'] == 3 and ep['arcs'] == []
    assert ep['arcs_converted_same_step'] == 3
    assert any('parallel' in r.getMessage() and '3' in r.getMessage() and r.levelno == logging.INFO for r in caplog.records)


def test_execution_plan_files_can_be_written(tmp_path):
    from core.orchestration.sync_planner import write_execution_plan
    write_execution_plan(plan(CYCLE).execution_plan, tmp_path)
    assert 'parallel' in (tmp_path / 'execution_plan.md').read_text()


# ------------------------------------------------------------------ combinations that are refused

def test_declared_time_offset_is_an_error_under_parallel():
    with pytest.raises(ValueError, match=r"time_offset.*\bb\b"):
        plan({'f1': {'a': {}, 'b': {'time_offset': 0.2, 'subscribes': [sub('in_1', 'a.0/t_sim')]}}})


def test_wait_for_current_time_update_is_an_error_under_parallel():
    with pytest.raises(ValueError, match=r"wait_for_current_time_update.*\bb\b"):
        plan({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim')]}}},
             federate_extra={'b': {'flags': {'wait_for_current_time_update': True}}})


def test_rl_federate_is_an_error_under_parallel_until_s6():
    with pytest.raises(ValueError, match=r"parallel.*rl"):
        plan({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim')]}}}, federate_extra={'b': {'type': 'rl'}})


def test_sequential_still_accepts_those_settings():
    plan({'f1': {'a': {}, 'b': {'time_offset': 0.2, 'subscribes': [sub('in_1', 'a.0/t_sim')]}}}, scheme='sequential',
         federate_extra={'b': {'flags': {'wait_for_current_time_update': True}}})


def test_unresolved_target_and_non_multiple_period_still_raise_under_parallel():
    with pytest.raises(ValueError, match='ghost'):
        plan({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'ghost.0/t_sim')]}}})
    with pytest.raises(ValueError, match='multiple'):
        plan({'f1': {'a': {'real_period': 4}, 'b': {'real_period': 6}}})
