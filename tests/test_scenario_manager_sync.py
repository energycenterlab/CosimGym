"""
test_scenario_manager_sync.py — R0 characterization of the sync/timing code of ScenarioManager.

Pins the CURRENT behavior, bugs included (F-05, F-26, KNOWN_ISSUES §16/§17), so the R1 modularization
can be shown not to change it. When S1+ changes behavior on purpose, the affected assertion is updated
in that commit with the reason. No Redis, no HELICS.

Run: pytest tests/test_scenario_manager_sync.py -v
"""
import pytest

from sm_harness import make_manager, scenario
from core.ScenarioManager import reset_in_federate_ticks
from utils.config_dataclasses import StartupSyncConfig


def sub(key, target, causality=None):
    return (key, [target], causality)


def timing(cfg, fed='f1'):
    return {n: f.timing_configs for n, f in cfg.federations[fed].federate_configs.items()}


def offsets(cfg, fed='f1'):
    return {n: t.time_offset for n, t in timing(cfg, fed).items()}


def chain():
    return {'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim')]},
                   'c': {'subscribes': [sub('in_1', 'b.0/t_sim')]}}}


# ------------------------------------------------------------------ targets and graph

class TestTargets:
    def setup_method(self):
        self.m = make_manager(scenario(chain()))

    def test_flatten_forms(self):
        f = self.m._flatten_targets
        assert f(None) == []
        assert f(['a.0/x', '', None]) == ['a.0/x']
        assert f({'0': ['a.0/x'], '1': 'b.0/y', '2': None}) == ['a.0/x', 'b.0/y']
        assert f('a.0/x') == ['a.0/x']

    def test_resolve_three_forms_and_unresolved(self):
        cfg = scenario({'f1': {'a': {}, 'x': {}}, 'f2': {'b': {}, 'x': {}}})
        m = make_manager(cfg)
        nodes = {(fn, n) for fn, f in cfg.federations.items() for n in f.federate_configs}
        lookup = {}
        for n in nodes:
            lookup.setdefault(n[1], []).append(n)
        r = lambda cur, t: m._resolve_target_federate_node(cur, t, nodes, lookup)
        assert r('f1', 'f2.b.0/v') == ('f2', 'b')          # federation.federate.instance
        assert r('f1', 'x.0/v') == ('f1', 'x')             # same-federation first
        assert r('f2', 'a.0/v') == ('f1', 'a')             # unique name in another federation
        assert r('f1', 'b') == ('f2', 'b')                 # short form, unique
        assert r('f1', 'x') is None                        # short form, ambiguous
        assert r('f1', 'nobody.0/v') is None
        assert r('f1', '') is None

    def test_unresolved_target_is_silently_dropped(self):  # KNOWN_ISSUES §17
        cfg = scenario({'f1': {'a': {'subscribes': [sub('in_1', 'ghost.0/t_sim')]}}})
        _, adj, _, edges = make_manager(cfg)._build_federate_dependency_graph()
        assert edges == {} and adj == {('f1', 'a'): set()}

    def test_self_edge_ignored_and_graph_edges(self):
        cfg = scenario({'f1': {'a': {'subscribes': [sub('in_1', 'a.0/t_sim')]},
                               'b': {'subscribes': [sub('in_1', 'a.0/t_sim', 'next_step')]}}})
        _, adj, indeg, edges = make_manager(cfg)._build_federate_dependency_graph()
        assert edges == {(('f1', 'a'), ('f1', 'b')): {'next_step'}}
        assert indeg[('f1', 'b')] == 1
        _, adj2, _, edges2 = make_manager(cfg)._build_federate_dependency_graph(include_next_step=False)
        assert edges2 == {}

    def test_normalize_causality(self):
        n = self.m._normalize_subscription_causality
        assert n(None) == 'same_step' and n('NEXT_STEP') == 'next_step'
        assert n('bogus') == 'same_step'  # unknown -> scenario default (warning)

    def test_scenario_default_causality_ignored_when_omitted_F05(self):
        cfg = scenario(chain(), synchronization={'default_subscription_causality': 'next_step'})
        # FedSubscription.causality defaults to 'same_step' in the schema, so the scenario default never applies.
        assert cfg.federations['f1'].federate_configs['b'].connections.subscribes[0].causality == 'same_step'
        _, _, _, edges = make_manager(cfg)._build_federate_dependency_graph()
        assert set().union(*edges.values()) == {'same_step'}


# ------------------------------------------------------------------ SCC and cycle validation

def cycle(c_back=None):
    return {'f1': {'x': {'subscribes': [sub('in_1', 'z.0/t_sim', c_back)]},
                   'y': {'subscribes': [sub('in_1', 'x.0/t_sim')]},
                   'z': {'subscribes': [sub('in_1', 'y.0/t_sim')]}}}


class TestCycles:
    def test_sccs(self):
        m = make_manager(scenario(cycle()))
        nodes, adj, _, _ = m._build_federate_dependency_graph()
        comps = m._compute_sccs(nodes, adj)
        assert [sorted(c) for c in comps if len(c) > 1] == [[('f1', 'x'), ('f1', 'y'), ('f1', 'z')]]

    def test_same_step_cycle_raises(self):
        with pytest.raises(RuntimeError, match='same_step dependency cycles'):
            make_manager(scenario(cycle()))._validate_causality_cycles()

    def test_next_step_edge_breaks_cycle(self):
        make_manager(scenario(cycle('next_step')))._validate_causality_cycles()

    def test_validation_can_be_disabled(self):
        cfg = scenario(cycle(), synchronization={'validate_causality_cycles': False})
        make_manager(cfg)._validate_causality_cycles()

    def test_cycle_raises_from_timing_setup(self):
        with pytest.raises(RuntimeError):
            make_manager(scenario(cycle()))._scenario_setup_timing_vars()


# ------------------------------------------------------------------ auto offsets

class TestAutoOffsets:
    def apply(self, spec, **sync):
        cfg = scenario(spec, synchronization=sync or None)
        make_manager(cfg)._apply_auto_time_offsets()
        return cfg

    def test_chain(self):
        assert offsets(self.apply(chain())) == {'a': 0.0, 'b': 0.1, 'c': 0.2}

    def test_diamond_takes_longest_path(self):
        spec = {'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim')]},
                       'c': {'subscribes': [sub('in_1', 'a.0/t_sim')]},
                       'd': {'subscribes': [sub('in_1', 'b.0/t_sim'), sub('in_2', 'c.0/t_sim')]}}}
        assert offsets(self.apply(spec)) == {'a': 0.0, 'b': 0.1, 'c': 0.1, 'd': 0.2}

    def test_next_step_edges_do_not_order(self):  # the graph is built on same_step only (KNOWN_ISSUES §16)
        spec = {'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim', 'next_step')]}}}
        assert offsets(self.apply(spec)) == {'a': 0.0, 'b': 0.0}

    def test_in_cycle_order_is_deterministic(self):
        assert offsets(self.apply(cycle('next_step'))) == {'x': 0.0, 'y': 0.1, 'z': 0.2}

    def test_explicit_offset_kept_unless_override(self):
        spec = chain()
        spec['f1']['b']['time_offset'] = 0.5
        assert offsets(self.apply(spec))['b'] == 0.5
        assert offsets(self.apply(spec, auto_offset={'override_existing_offsets': True}))['b'] == 0.1

    def test_step_clamped_below_one_second(self):
        # 3 stages (max_stage 2) * 0.6 >= 1.0 -> step = 0.9 / 2
        assert offsets(self.apply(chain(), auto_offset={'offset_step': 0.6})) == {'a': 0.0, 'b': 0.45, 'c': 0.9}

    def test_disabled(self):
        assert offsets(self.apply(chain(), auto_offset={'enabled': False})) == {'a': 0.0, 'b': 0.0, 'c': 0.0}


# ------------------------------------------------------------------ timing vars, startup sync

class TestTimingVars:
    def test_period_stop_delta(self):
        spec = {'f1': {'a': {'real_period': 60}, 'b': {'real_period': 180}}}
        cfg = scenario(spec, horizon_s=7200)
        m = make_manager(cfg)
        m._scenario_setup_timing_vars()
        t = timing(cfg)
        assert m.min_real_period == 60 and m.duration_time == 7200
        assert (t['a'].time_period, t['b'].time_period) == (1, 3)
        assert (t['a'].time_stop, t['b'].time_stop) == (120, 40)
        assert (t['a'].time_delta, t['b'].time_delta) == (1.0, 3.0)
        assert t['a'].start_time == '2024-01-01T00:00:00'

    def test_non_divisor_period_is_truncated_F26(self):
        cfg = scenario({'f1': {'a': {'real_period': 60}, 'b': {'real_period': 90}}}, horizon_s=7200)
        make_manager(cfg)._scenario_setup_timing_vars()
        assert timing(cfg)['b'].time_period == 1  # int(90/60): silently wrong, no error (F-26)

    def test_startup_sync_default_copied_unless_explicit(self):
        cfg = scenario(chain(), synchronization={'default_startup_sync': {'missing_inputs_policy': 'error'}})
        cfg.federations['f1'].federate_configs['a'].startup_sync = StartupSyncConfig(enabled=False)
        make_manager(cfg)._apply_startup_sync_defaults()
        feds = cfg.federations['f1'].federate_configs
        assert feds['a'].startup_sync.enabled is False
        assert feds['b'].startup_sync.missing_inputs_policy == 'error'
        assert feds['b'].startup_sync is not feds['c'].startup_sync


# ------------------------------------------------------------------ reset_in_federate_ticks

class TestResetTicks:
    def test_conversion(self):
        assert reset_in_federate_ticks({'episode_length': 10}, 60, 30, 'f.a') == {'episode_length': 20}

    def test_not_a_whole_number_of_steps(self):
        with pytest.raises(ValueError, match="federate 'f.a'"):
            reset_in_federate_ticks({'episode_length': 3}, 60, 120, 'f.a')

    def test_rolling_window_unit(self):
        assert reset_in_federate_ticks({'rolling_window': 24}, 3600, 900, 'f.a', rolling_window_unit=86400) == {'rolling_window': 96}
        with pytest.raises(ValueError, match='multiple of 86400s'):
            reset_in_federate_ticks({'rolling_window': 12}, 3600, 900, 'f.a', rolling_window_unit=86400)
