"""
test_sync_planner_s2.py — S2 of docs/changes_reports/synchronization_semantics_plan.md.

`synchronization.cycles: auto_break | error` (default auto_break): a same_step cycle is broken by the
source/sink heuristic (Eades-Lin-Smyth, weights = subscribed variables, RL federates first, external inputs
count as dependencies), the closing arcs become next_step (`causality_origin: auto_break`) with a WARNING each;
`error` raises with the arcs the heuristic would break. The planner also builds the `execution_plan` the manager
writes next to the run logs. No Redis, no HELICS.
"""
import json
import logging

import pytest
from pydantic import ValidationError

from sm_harness import planner, scenario, make_manager, ROOT
from utils.config_dataclasses import SynchronizationConfig
from utils.config_reader import read_scenario_config
import core.orchestration.sync_planner as sp


def sub(key, target, causality=None):
    return (key, [target], causality)


def run(spec, **kw):
    cfg = scenario(spec, **kw)
    p = planner(cfg)
    p._scenario_setup_timing_vars()
    return cfg, p


def fed(cfg, name, f='f1'):
    return cfg.federations[f].federate_configs[name]


def broken(cfg):
    """{(producer-less) consumer.key} of every subscription turned into next_step by auto_break."""
    return sorted(f"{n}.{s.key}" for fn in cfg.federations.values() for n, f in fn.federate_configs.items()
                  for s in f.connections.subscribes if s.causality_origin == 'auto_break')


def sub_origin(cfg, name, key):
    s = next(s for fn in cfg.federations.values() for n, f in fn.federate_configs.items() if n == name
             for s in f.connections.subscribes if s.key == key)
    return s.causality, s.causality_origin


def ring(order='xyz'):  # x <- z, y <- x, z <- y   (all same_step)
    prev = {'x': 'z', 'y': 'x', 'z': 'y'}
    return {'f1': {n: {'subscribes': [sub('in_1', f'{prev[n]}.0/t_sim')]} for n in order}}


def offsets(cfg):
    return {n: f.timing_configs.time_offset for n, f in cfg.federations['f1'].federate_configs.items()}


# ------------------------------------------------------------------ schema

def test_cycles_defaults_to_auto_break():
    assert SynchronizationConfig().cycles == 'auto_break'


def test_cycles_rejects_unknown_value():
    with pytest.raises(ValidationError):
        SynchronizationConfig(cycles='ignore')


# ------------------------------------------------------------------ error mode

class TestErrorMode:
    def test_cycle_raises_and_suggests_arc(self):
        with pytest.raises(RuntimeError, match='same_step dependency cycles') as e:
            run(ring(), synchronization={'cycles': 'error'})
        assert 'x' in str(e.value) and 'z' in str(e.value)  # members and the suggested closing arc z->x

    def test_declared_next_step_is_not_a_cycle(self):
        spec = ring()
        spec['f1']['x']['subscribes'] = [sub('in_1', 'z.0/t_sim', 'next_step')]
        cfg, _ = run(spec, synchronization={'cycles': 'error'})
        assert broken(cfg) == []

    def test_legacy_key_no_longer_switches_anything(self):
        with pytest.raises(RuntimeError):
            run(ring(), synchronization={'cycles': 'error', 'validate_causality_cycles': False})
        cfg, _ = run(ring(), synchronization={'validate_causality_cycles': True})  # default auto_break wins
        assert broken(cfg) == ['x.in_1']


# ------------------------------------------------------------------ auto_break: synthetic graphs

class TestAutoBreak:
    def test_ring_without_externals_ties_by_yaml_order(self):
        cfg, _ = run(ring())
        s = fed(cfg, 'x').connections.subscribes[0]
        assert (s.causality, s.causality_origin, s.staged) == ('next_step', 'auto_break', False)
        assert broken(cfg) == ['x.in_1']
        assert offsets(cfg) == {'x': 0.0, 'y': 0.1, 'z': 0.2}

    def test_ring_tie_follows_yaml_order_not_name(self):
        cfg, _ = run(ring('yzx'))
        assert broken(cfg) == ['y.in_1']  # y is first in the YAML: its input (from x) is the one that closes the ring

    def test_external_input_decides_cs_s0_case(self):
        # pid <- building, heatpump <- pid, building <- heatpump; weather feeds heatpump and building.
        spec = {'f1': {'weather': {},
                       'pid': {'subscribes': [sub('T_indoor', 'building.0/t_sim')]},
                       'heatpump': {'subscribes': [sub('T_ext', 'weather.0/t_sim'), sub('mod', 'pid.0/t_sim')]},
                       'building': {'subscribes': [sub('T_ext', 'weather.0/t_sim'), sub('Q', 'heatpump.0/t_sim')]}}}
        cfg, _ = run(spec)
        assert broken(cfg) == ['pid.T_indoor']
        assert offsets(cfg) == {'weather': 0.0, 'pid': 0.0, 'heatpump': 0.1, 'building': 0.2}

    def test_two_disjoint_cycles(self):
        spec = {'f1': {'a': {'subscribes': [sub('i', 'b.0/t_sim')]}, 'b': {'subscribes': [sub('i', 'a.0/t_sim')]},
                       'c': {'subscribes': [sub('i', 'd.0/t_sim')]}, 'd': {'subscribes': [sub('i', 'c.0/t_sim')]}}}
        cfg, _ = run(spec)
        assert broken(cfg) == ['a.i', 'c.i']

    def test_cycles_sharing_a_node_leave_a_dag(self):
        # two 2-cycles sharing b: a<->b, b<->c
        spec = {'f1': {'a': {'subscribes': [sub('i', 'b.0/t_sim')]},
                       'b': {'subscribes': [sub('i', 'a.0/t_sim'), sub('j', 'c.0/t_sim')]},
                       'c': {'subscribes': [sub('i', 'b.0/t_sim')]}}}
        cfg, p = run(spec)
        assert len(broken(cfg)) == 2
        o = offsets(cfg)
        assert len(set(o.values())) == 3  # planner reached a consistent order

    def test_diamond_with_back_arc(self):
        spec = {'f1': {'s': {'subscribes': [sub('i', 't.0/t_sim')]},
                       'a': {'subscribes': [sub('i', 's.0/t_sim')]}, 'b': {'subscribes': [sub('i', 's.0/t_sim')]},
                       't': {'subscribes': [sub('i', 'a.0/t_sim'), sub('j', 'b.0/t_sim')]}}}
        cfg, _ = run(spec)
        assert broken(cfg) == ['s.i']

    def test_rl_agent_goes_first_so_observations_are_broken(self):
        spec = {'f1': {'plant': {'subscribes': [sub('act', 'agent.0/t_sim')]},
                       'agent': {'subscribes': [sub('obs', 'plant.0/t_sim')]}},
                }
        # plant is first in the YAML and would win the tie; the rl federate must still run first.
        cfg = scenario(spec)
        fed(cfg, 'agent').type = 'rl'
        planner(cfg)._scenario_setup_timing_vars()
        # S6: the observation arc is now set by the RL exchange rule, not by the cycle heuristic
        assert broken(cfg) == []
        assert sub_origin(cfg, 'agent', 'obs') == ('next_step', 'rl_enforced')
        assert offsets(cfg)['agent'] < offsets(cfg)['plant']

    def test_variables_vs_arcs_weight_diverge(self):
        # ring b,c,a (YAML order); a <- c (1 var), b <- a (3 vars), c <- b (1 var)
        def spec():
            return {'f1': {'b': {'subscribes': [sub('i1', 'a.0/t_sim'), sub('i2', 'a.0/t_sim'), sub('i3', 'a.0/t_sim')]},
                           'c': {'subscribes': [sub('i', 'b.0/t_sim')]},
                           'a': {'subscribes': [sub('i', 'c.0/t_sim')]}}}
        cfg, _ = run(spec())
        assert broken(cfg) == ['a.i']  # variables: a is first (heavy out-arc a->b), c->a closes the ring
        cfg = scenario(spec())
        p = planner(cfg)
        p._cycle_weight = 'arcs'
        p._scenario_setup_timing_vars()
        assert broken(cfg) == ['b.i1', 'b.i2', 'b.i3']  # arcs: all equal, YAML order puts b first, a->b closes it

    def test_declared_next_step_is_respected(self):
        spec = ring()
        spec['f1']['y']['subscribes'] = [sub('in_1', 'x.0/t_sim', 'next_step')]
        cfg, _ = run(spec)
        assert broken(cfg) == []
        assert fed(cfg, 'y').connections.subscribes[0].causality_origin == 'declared'

    def test_subscription_with_mixed_targets_warns(self, caplog):
        spec = ring()
        spec['f1']['w'] = {}
        spec['f1']['x']['subscribes'] = [('in_1', ['z.0/t_sim', 'w.0/t_sim'], None)]
        spec['f1']['y']['subscribes'] = [sub(f'in_{i}', 'x.0/t_sim') for i in range(3)]  # heavy x->y: x runs first
        with caplog.at_level(logging.WARNING):
            cfg, _ = run(spec)
        assert broken(cfg) == ['x.in_1']
        assert any('also lists' in r.message for r in caplog.records)

    def test_warning_per_broken_arc_names_the_arc(self, caplog):
        with caplog.at_level(logging.WARNING):
            run(ring())
        msgs = [r.message for r in caplog.records if 'auto_break' in r.message]
        assert len(msgs) == 1 and 'z->x' in msgs[0] and 'in_1' in msgs[0] and 'next_step' in msgs[0]

    def test_debug_log_describes_choices(self, caplog):
        with caplog.at_level(logging.DEBUG):
            run(ring())
        text = '\n'.join(r.message for r in caplog.records if r.levelno == logging.DEBUG)
        assert 'delta' in text and 'tie:yaml-order' in text

    def test_no_cycle_nothing_changes(self):
        spec = {'f1': {'a': {}, 'b': {'subscribes': [sub('i', 'a.0/t_sim')]}}}
        cfg, p = run(spec)
        assert broken(cfg) == [] and p.execution_plan['cycles'] == []


# ------------------------------------------------------------------ execution plan

class TestExecutionPlan:
    def test_plan_content(self):
        cfg, p = run(ring())
        plan = p.execution_plan
        assert plan['scheme'] == 'sequential' and plan['cycles_policy'] == 'auto_break'
        assert plan['min_real_period'] == 1 and plan['offset_step'] == 0.1
        x = plan['federates']['f1.x']
        assert (x['real_period'], x['time_period'], x['stage'], x['time_offset'], x['time_offset_source']) == (1, 1, 0, 0.0, 'auto')
        arc = next(a for a in plan['arcs'] if a['consumer'] == 'f1.x')
        assert (arc['producer'], arc['variables'], arc['causality'], arc['causality_origin'], arc['mechanism'],
                arc['expected_delay']) == ('f1.z', ['in_1'], 'next_step', 'auto_break', 'order', 1)
        assert not [a for a in plan['arcs'] if a['consumer'] == 'f1.y']  # plain same_step/order arcs are not listed
        (cyc,) = plan['cycles']
        assert sorted(cyc['members']) == ['f1.x', 'f1.y', 'f1.z']
        assert cyc['broken'] == [{'producer': 'f1.z', 'consumer': 'f1.x', 'variables': ['in_1']}]
        assert {r['node'] for r in cyc['table']} == {'f1.x', 'f1.y', 'f1.z'}
        assert len(plan['warnings']) == 1

    def test_plan_lists_only_non_default_arcs_with_counts(self):
        # a -> b same_step, plus a -> b next_step on another variable (producer already runs first: staged), c -> d same_step
        spec = {'f1': {'a': {'subscribes': []},
                       'b': {'subscribes': [sub('in_1', 'a.0/t_sim'), sub('in_2', 'a.0/t_sim', 'next_step')]},
                       'c': {'subscribes': []}, 'd': {'subscribes': [sub('in_1', 'c.0/t_sim')]}}}
        _, p = run(spec)
        plan = p.execution_plan
        assert [(a['producer'], a['consumer'], a['variables'], a['mechanism']) for a in plan['arcs']] == [('f1.a', 'f1.b', ['in_2'], 'staging')]
        assert (plan['arcs_total'], plan['arcs_same_step']) == (3, 2)

    def test_plan_cost_does_not_grow_with_same_step_arcs(self):
        spec = {'f1': {f'n{i}': {'subscribes': [sub('in_1', f'n{i-1}.0/t_sim')] if i else []} for i in range(300)}}
        _, p = run(spec)
        assert p.execution_plan['arcs'] == [] and p.execution_plan['arcs_same_step'] == 299
        assert len(p.execution_plan['federates']) == 300

    def test_planner_does_not_trace_memory(self):
        import tracemalloc
        assert 'tracemalloc' not in open(sp.__file__).read()
        run(ring())
        assert not tracemalloc.is_tracing()

    def test_plan_is_json_serialisable_and_written(self, tmp_path):
        _, p = run(ring())
        sp.write_execution_plan(p.execution_plan, tmp_path)
        data = json.loads((tmp_path / 'execution_plan.json').read_text())
        assert data['arcs'] and data['cycles'] and data['arcs_total'] == 3
        md = (tmp_path / 'execution_plan.md').read_text()
        assert 'f1.z' in md and 'auto_break' in md

    def test_manager_writes_plan_next_to_logs(self, tmp_path):
        cfg = scenario(ring())
        m = make_manager(cfg)
        m.logger_system = type('L', (), {'scenario_log_dir': tmp_path})()
        m._scenario_setup_timing_vars()
        assert (tmp_path / 'execution_plan.json').exists() and (tmp_path / 'execution_plan.md').exists()

    def test_manager_without_logger_system_does_not_write(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        m = make_manager(scenario(ring()))
        m._scenario_setup_timing_vars()
        assert not list(tmp_path.iterdir())


# ------------------------------------------------------------------ corpus: heuristic == hand-written next_step

# Over-specified: both arcs of a loop are hand-written next_step, so one broken arc is enough for the heuristic.
SKIP = {'bui0_heatingpower_DQN', 'sync_delay_probe', 'sync_autobreak_test', 'sync_manual_offsets_test', 'combo_autobreak_multifed'}  # probe: p_e1/p_e2 mutual next_step on purpose (S0 case e); the other two have no hand-written next_step by design


def _is_parallel(path):  # S5: `scheme: parallel` has no auto_break (every arc is next_step), nothing to compare
    return 'scheme: parallel' in path.read_text()


NAMES = sorted(p.stem for p in (ROOT / 'src' / 'scenarios').glob('*.yaml')
               if not p.stem.startswith('_regr_') and p.stem not in SKIP and p.stat().st_size <= 5_000_000
               and not _is_parallel(p))


@pytest.mark.parametrize('name', NAMES)
def test_corpus_auto_break_matches_handwritten_next_step(name):
    from sm_harness import FakeRedis
    cfg = read_scenario_config(name)
    m = make_manager(cfg, FakeRedis())
    seen = {}

    def plan_with_everything_same_step():
        pl = m._sync_planner()
        nodes, lookup = pl._federate_nodes()
        pl._apply_startup_sync_defaults()
        pl._resolve_causalities()
        arcs = list(pl._subscription_arcs(nodes, lookup))
        # SCCs of the graph with every arc treated as same_step; hand-written next_step arcs inside one are the expectation
        adj = {n: set() for n in nodes}
        for _, p, c, _ in arcs:
            adj[p].add(c)
        comp = {n: i for i, cc in enumerate(pl._compute_sccs(nodes, adj)) for n in cc}
        size = {}
        for n, i in comp.items():
            size[i] = size.get(i, 0) + 1
        seen['expected'] = {(p, c) for s, p, c, cau in arcs if cau == 'next_step' and comp[p] == comp[c] and size[comp[p]] > 1}
        for _, _, f in pl._iter_federates():
            for s in f.connections.subscribes:
                s.causality = 'same_step'
        cfg.synchronization.default_subscription_causality = 'same_step'
        pl._scenario_setup_timing_vars()
        seen['got'] = {(a['producer'], a['consumer']) for a in pl.execution_plan['arcs'] if a['causality_origin'] in ('auto_break', 'rl_enforced')}  # S6: arcs into the agent are set by the RL exchange rule

    m._setup_classic_scenario = plan_with_everything_same_step
    m._setup_scenario()
    expected = {(f'{p[0]}.{p[1]}', f'{c[0]}.{c[1]}') for p, c in seen['expected']}
    assert seen['got'] == expected
