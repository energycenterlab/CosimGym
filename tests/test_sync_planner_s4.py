"""
test_sync_planner_s4.py — S4 of docs/changes_reports/synchronization_semantics_plan.md.

F-26: a real_period that is not a multiple of the smallest one raises (it used to be truncated silently).
F-66: a subscription target that resolves to no federate (or to several) raises with the list (it used to be
dropped from the dependency graph). No Redis, no HELICS.
"""
import pytest

from sm_harness import planner, scenario


def sub(key, target, causality=None):
    return (key, [target], causality)


def run(spec, **kw):
    planner(scenario(spec, **kw))._scenario_setup_timing_vars()


# ------------------------------------------------------------------ F-26

def test_real_period_not_multiple_of_minimum_raises_naming_federates():
    with pytest.raises(ValueError) as e:
        run({'f1': {'a': {'real_period': 400}, 'b': {'real_period': 900}, 'c': {'real_period': 800}}})
    msg = str(e.value)
    assert "f1.b" in msg and "real_period=900" in msg and "400" in msg
    assert "f1.c" not in msg  # 800 is a multiple of 400


def test_multiple_periods_are_accepted():
    run({'f1': {'a': {'real_period': 300}, 'b': {'real_period': 900}}})


def test_non_multiple_across_federations_raises():
    with pytest.raises(ValueError, match="f2"):
        run({'f1': {'a': {'real_period': 400}}, 'f2': {'b': {'real_period': 900}}})


# ------------------------------------------------------------------ F-66

def test_unknown_target_raises_with_consumer_key_and_target():
    with pytest.raises(ValueError) as e:
        run({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'ghost.0/t_sim')]}}})
    msg = str(e.value)
    assert 'f1.b' in msg and 'in_1' in msg and 'ghost.0/t_sim' in msg and 'no federate' in msg


def test_ambiguous_target_raises_and_says_ambiguous():
    spec = {'f1': {'a': {}, 'c': {'subscribes': [sub('in_1', 'a.0/t_sim')]}},
            'f2': {'a': {}, 'd': {'subscribes': [sub('in_1', 'a.0/t_sim')]}}}
    # f1.c resolves to its own federation's 'a'; a name shared by two federations AND absent locally is ambiguous
    spec['f3'] = {'e': {'subscribes': [sub('in_1', 'a.0/t_sim')]}}
    with pytest.raises(ValueError) as e:
        run(spec)
    msg = str(e.value)
    assert 'f3.e' in msg and 'ambiguous' in msg and 'f1.c' not in msg and 'f2.d' not in msg


def test_all_unresolved_targets_are_listed_at_once():
    with pytest.raises(ValueError) as e:
        run({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'x.0/t_sim')]}, 'c': {'subscribes': [sub('in_1', 'y.0/t_sim')]}}})
    assert 'x.0/t_sim' in str(e.value) and 'y.0/t_sim' in str(e.value)


def test_resolvable_targets_still_plan():
    run({'f1': {'a': {}, 'b': {'subscribes': [sub('in_1', 'a.0/t_sim')]}}})


# ------------------------------------------------------------------ F-69

import sys  # noqa: E402

import core.BaseFederate  # noqa: E402,F401  (the package attribute is shadowed by the class)

bf = sys.modules['core.BaseFederate']


class _Fed(bf.BaseFederate):
    """BaseFederate.request_time_advance without the HELICS federate: only the attributes it touches."""

    def __init__(self, granted):
        import logging
        from datetime import datetime
        self.time_granted, self.time_period, self.ts, self.real_period = 0.0, 1, 0, 60
        self.federate, self.stop_time, self.mode = None, 10, 'test'
        self.date_time, self.name = datetime(2024, 1, 1), 'f'
        self.logger = logging.getLogger('f69')
        self._granted = granted


def _advance(fed, monkeypatch):
    monkeypatch.setattr(bf.h, 'helicsFederateRequestTime', lambda _f, _t: fed._granted)
    fed.request_time_advance()


def test_early_grant_warns_once(monkeypatch, caplog):
    fed = _Fed(granted=0.5)  # asked 1.0, HELICS gave 0.5
    with caplog.at_level('WARNING', logger='f69'):
        _advance(fed, monkeypatch)
        fed.time_granted = 0.5
        fed._granted = 0.7  # asked 1.5, early again: no second warning
        _advance(fed, monkeypatch)
    assert [r.levelname for r in caplog.records].count('WARNING') == 1
    assert 'uninterruptible' in caplog.text


def test_first_grant_at_offset_does_not_warn(monkeypatch, caplog):
    fed = _Fed(granted=1.3)  # asked 1.0, offset 0.3: HELICS aligns the first grant to the offset
    with caplog.at_level('WARNING', logger='f69'):
        _advance(fed, monkeypatch)
    assert not caplog.records
