"""S6b part B: ResetTimeline executes the planner's per-federate ``reset_schedule`` tick by tick, without reinterpreting it."""
from fractions import Fraction as F

import pytest

import sm_harness  # noqa: F401  (puts src/ on sys.path)
from core.orchestration.sync_planner import _jsonable, reset_schedule
from core.reset_timeline import ResetTimeline


def plan(agent, feds, phases, mode='full'):
    out = reset_schedule(agent, feds, phases, mode)['federates']
    return {n: _jsonable(v) for n, v in out.items()}


PROBE = dict(agent=(1, F(1, 10)), feds={'spring': (1, F(1, 5), True), 'ctx': (1, 0, False)},
             phases=[('train', 3, 6), ('test', 2, 5)])


def test_reachable_federate_freezes_the_window_tick_and_resets_at_its_start():
    t = ResetTimeline(plan(**PROBE)['spring'])
    assert (t.tick(6).frozen, t.tick(6).reset) == (False, None)
    assert (t.tick(7).frozen, t.tick(7).reset) == (True, 0)          # from_tick of window 0, frozen
    assert (t.tick(8).frozen, t.tick(8).reset) == (False, None)
    assert t.tick(27).reset == 3


def test_exogenous_federate_resets_then_steps_its_startup_ticks():
    t = ResetTimeline(plan(**PROBE)['ctx'])
    assert (t.tick(1).frozen, t.tick(1).reset) == (False, None)      # start-up tick: steps normally
    assert (t.tick(8).frozen, t.tick(8).reset) == (False, 0)         # reset at the start of from_tick, then a normal step


def test_startup_ticks_of_a_reachable_federate_are_frozen():
    t = ResetTimeline(plan(agent=(60, 0), feds={'plant': (15, 0, True)}, phases=[('train', 2, 4)])['plant'])
    assert [t.tick(i).frozen for i in range(1, 6)] == [True, True, True, True, False]


def test_phase_switches_to_test_on_the_tick_after_the_last_train_window():
    sched = plan(**PROBE)['spring']
    last = sched['windows'][-1]
    t = ResetTimeline(sched)
    end = last['from_tick'] + last['frozen'] + last['normal']
    assert [t.tick(i).to_test for i in (end - 1, end, end + 1)] == [False, True, False]


@pytest.mark.parametrize('mode', ['full', 'rolling'])
def test_span_counts_exactly_the_stepped_ticks_between_resets(mode):
    feds = {'plant': (30, 0, True), 'slow': (900, 0, False), 'fast': (20, 0, True)}
    for name, sched in plan((60, 0), feds, [('train', 3, 15), ('test', 2, 15)], mode).items():
        t = ResetTimeline(sched)
        ticks = [t.tick(i) for i in range(1, sched['time_stop'] + 1)]
        stepped = sum(not x.frozen for x in ticks)
        assert t.span() + sum(t.span(i) for i in range(len(sched['windows']))) == stepped, name
        assert sum(x.reset is not None for x in ticks) == len(sched['windows'])


def test_no_windows_means_nothing_frozen_and_one_span_to_the_end():
    sched = plan(**PROBE, mode='none')['spring']
    t = ResetTimeline(sched)
    assert sched['windows'] == [] and t.span() == sched['time_stop']
    assert not any(t.tick(i).frozen or t.tick(i).reset is not None for i in range(1, 30))
