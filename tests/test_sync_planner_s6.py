"""
test_sync_planner_s6.py — S6 of docs/changes_reports/synchronization_semantics_plan.md: RL exchange semantics.

Invariant: for every *response* observation (producer reachable from the agent) the action->observation latency is
exactly one agent tick, so a transition (s_k, a_k, s_{k+1}) is never delayed by the exchange. ``exchange: auto``
rewrites the arcs next to the agent to guarantee it; ``manual`` keeps the YAML and only validates. *Context*
observations (producer not reachable from the agent) are read as declared. No Redis, no HELICS.
"""
import glob
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from sm_harness import make_manager, planner, scenario
from utils.config_reader import read_scenario_config

AGENT = {'agent': {'type': 'rl'}}


def sub(key, target, causality=None):
    return (key, [target], causality)


def rl_plan(spec, **kw):
    p = planner(scenario(spec, federate_extra={**AGENT, **kw.pop('federate_extra', {})}, **kw))
    p._scenario_setup_timing_vars()
    return p


def sub_of(p, fed, key, federation='f1'):
    return next(s for s in p.config.federations[federation].federate_configs[fed].connections.subscribes if s.key == key)


def pattern_b(act, obs):
    """agent -> plant (action) and plant -> agent (observation), causalities as the YAML wrote them."""
    return {'f1': {'agent': {'publishes': ['act'], 'subscribes': [sub('obs', 'plant.0/t_sim', obs)]},
                   'plant': {'subscribes': [sub('act', 'agent.0/act', act)]}}}


def test_exchange_defaults_to_auto_and_rejects_unknown_values():
    cfg = read_scenario_config('smoke_rl_dqn')
    assert cfg.reinforcement_learning_config.environment.exchange == 'auto'
    raw = cfg.reinforcement_learning_config.model_dump()
    raw['environment']['exchange'] = 'sometimes'
    with pytest.raises(ValidationError):
        type(cfg.reinforcement_learning_config).model_validate(raw)


@pytest.mark.parametrize('act,obs', [('next_step', 'next_step'), ('same_step', 'same_step'), (None, None)])
def test_auto_makes_the_action_same_step_and_the_response_next_step_unstaged(act, obs):
    p = rl_plan(pattern_b(act, obs))
    a, o = sub_of(p, 'plant', 'act'), sub_of(p, 'agent', 'obs')
    assert (a.causality, o.causality) == ('same_step', 'next_step')
    assert not a.staged and not o.staged
    if act == 'next_step':  # a declared next_step is overruled: say so in the plan
        assert a.causality_origin == 'rl_enforced'
    if obs != 'next_step':
        assert o.causality_origin == 'rl_enforced'


def test_auto_leaves_context_observations_as_declared():
    spec = {'f1': {'ctx': {}, 'ctx2': {},
                   'agent': {'publishes': ['act'], 'subscribes': [sub('c1', 'ctx.0/t_sim', 'same_step'), sub('c2', 'ctx2.0/t_sim', 'next_step'),
                                                                  sub('obs', 'plant.0/t_sim')]},
                   'plant': {'subscribes': [sub('act', 'agent.0/act'), sub('in', 'ctx.0/t_sim', 'same_step')]}}}
    p = rl_plan(spec)
    assert (sub_of(p, 'agent', 'c1').causality, sub_of(p, 'agent', 'c2').causality) == ('same_step', 'next_step')
    assert sub_of(p, 'agent', 'obs').causality == 'next_step'
    kinds = {o['key']: o['kind'] for o in p.execution_plan['rl']['observations']}
    assert kinds == {'c1': 'context', 'c2': 'context', 'obs': 'response'}


def test_plan_reports_one_tick_latency_for_every_response():
    p = rl_plan(pattern_b(None, None))
    (obs,) = p.execution_plan['rl']['observations']
    assert (obs['kind'], obs['action_latency']) == ('response', 1)


def chain(p1_p2):
    return {'f1': {'agent': {'publishes': ['act'], 'subscribes': [sub('obs', 'p2.0/t_sim')]},
                   'p1': {'subscribes': [sub('act', 'agent.0/act')]},
                   'p2': {'subscribes': [sub('in', 'p1.0/t_sim', p1_p2)]}}}


def test_chain_of_plants_keeps_one_tick():
    p = rl_plan(chain('same_step'))
    assert p.execution_plan['rl']['observations'][0]['action_latency'] == 1


def test_declared_next_step_between_plants_is_an_error_naming_the_arc():
    with pytest.raises(ValueError, match=r"p1.*p2"):
        rl_plan(chain('next_step'))


def test_plant_loop_is_broken_at_the_entry_of_the_action():
    spec = {'f1': {'agent': {'publishes': ['act'], 'subscribes': [sub('obs', 'bldg.0/t_sim')]},
                   'hp': {'subscribes': [sub('act', 'agent.0/act'), sub('back', 'bldg.0/t_sim', 'same_step')]},
                   'bldg': {'subscribes': [sub('in', 'hp.0/t_sim', 'same_step')]}}}
    p = rl_plan(spec, synchronization={'cycles': 'auto_break'})
    assert sub_of(p, 'bldg', 'in').causality == 'same_step'      # action path stays instantaneous
    assert sub_of(p, 'hp', 'back').causality == 'next_step'      # the loop closes behind the entry
    assert p.execution_plan['rl']['observations'][0]['action_latency'] == 1


def test_slow_context_producer_is_not_an_error_but_a_slow_response_producer_is():
    ctx = {'f1': {'weather': {'real_period': 10},
                  'agent': {'publishes': ['act'], 'subscribes': [sub('w', 'weather.0/t_sim', 'same_step'), sub('obs', 'plant.0/t_sim')]},
                  'plant': {'subscribes': [sub('act', 'agent.0/act')]}}}
    rl_plan(ctx)
    slow = {'f1': {'agent': {'publishes': ['act'], 'subscribes': [sub('obs', 'plant.0/t_sim')]},
                   'plant': {'real_period': 10, 'subscribes': [sub('act', 'agent.0/act')]}}}
    with pytest.raises(ValueError, match=r"plant.*real_period"):
        rl_plan(slow)


def real_rl_manager(name, mutate):
    cfg = read_scenario_config(name)
    mutate(cfg)
    m = make_manager(cfg)
    m._setup_classic_scenario = m._scenario_setup_timing_vars
    m._setup_scenario()
    return cfg


def test_manual_keeps_the_yaml_and_rejects_a_two_tick_loop():
    def break_it(cfg):
        cfg.reinforcement_learning_config.environment.exchange = 'manual'
        for f in cfg.federations['federation_1'].federate_configs.values():
            for s in f.connections.subscribes:
                if s.key == 'force':
                    s.causality = 'next_step'
    with pytest.raises(ValueError, match=r"exchange"):
        real_rl_manager('smoke_rl_dqn', break_it)


def test_auto_repairs_the_same_wiring_on_a_real_scenario():
    def break_it(cfg):
        for f in cfg.federations['federation_1'].federate_configs.values():
            for s in f.connections.subscribes:
                if s.key == 'force':
                    s.causality = 'next_step'
    cfg = real_rl_manager('smoke_rl_dqn', break_it)
    force = next(s for s in cfg.federations['federation_1'].federate_configs['spring_federate'].connections.subscribes if s.key == 'force')
    assert (force.causality, force.causality_origin) == ('same_step', 'rl_enforced')


RL_SCENARIOS = sorted(Path(f).stem for f in glob.glob(str(Path(__file__).resolve().parents[1] / 'src/scenarios/*.yaml'))
                      if re.search(r'^reinforcement_learning_config:', Path(f).read_text(), re.M))


@pytest.mark.parametrize('name', RL_SCENARIOS)
def test_every_rl_scenario_plans_under_auto_with_nothing_staged_on_the_agent(name):
    cfg = real_rl_manager(name, lambda c: None)
    agent = cfg.federations['rl_federation'].federate_configs['rl_agent']
    assert not any(s.staged for s in agent.connections.subscribes)
