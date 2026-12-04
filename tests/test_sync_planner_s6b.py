"""
test_sync_planner_s6b.py — S6b of docs/changes_reports/synchronization_semantics_plan.md: the RL reset window.

``reset_schedule`` is a pure function (exact Fractions, no Redis, no HELICS): it says, per federate and in its own ticks,
which ticks of each reset window are frozen (model not stepped, ``init_state`` published) and which step normally, so that
every (s_k, a_k, s_{k+1}) transition is exact, including k=0 and the episode boundary.

Timeline used by the examples (agent period 1 s, offsets from the planner): ctx 0.0, agent 0.1, plant 0.2. Agent grants
g_p = p + 0.1; episode e reads s_0 at its first grant and the terminal state at first + L.
"""
from fractions import Fraction as F

import pytest

import sm_harness  # noqa: F401  (puts src/ on sys.path)
from core.orchestration.sync_planner import reset_schedule

AGENT = (1, F(1, 10))
PLANT = (1, F(2, 10), True)      # (real_period, offset, reachable from the action)
CTX = (1, F(0), False)


def sched(feds, phases, mode='full', agent=AGENT):
    return reset_schedule(agent, feds, phases, mode)


def win(s, fed, e):
    return s['federates'][fed]['windows'][e]


def test_equal_rates_cost_one_period_per_reset():
    s = sched({'plant': PLANT, 'ctx': CTX}, [('train', 3, 6)])
    assert s['window_periods'] == 1
    assert s['grants'] == 1 + 18 + 2
    assert [(e['first_grant'], e['last_grant']) for e in s['episodes']] == [(1, 7), (8, 14), (15, 21)]
    # plant: frozen on the tick after the terminal read (7.2); ctx: its tick 8.0 is the tail and steps normally
    assert (win(s, 'plant', 0)['from_tick'], win(s, 'plant', 0)['frozen'], win(s, 'plant', 0)['normal']) == (7, 1, 0)
    assert (win(s, 'ctx', 0)['from_tick'], win(s, 'ctx', 0)['frozen'], win(s, 'ctx', 0)['normal']) == (8, 0, 1)
    assert (win(s, 'plant', 1)['from_tick'], win(s, 'ctx', 1)['from_tick']) == (14, 15)
    assert len(s['federates']['plant']['windows']) == 2          # no window after the last episode
    assert s['federates']['plant']['startup_frozen'] == 0 and s['federates']['ctx']['startup_normal'] == 1


def test_slow_exogenous_federate_widens_the_window():
    s = sched({'plant': PLANT, 'ctx': (2, F(0), False)}, [('train', 3, 6)])
    assert s['window_periods'] == 2
    assert (win(s, 'plant', 0)['from_tick'], win(s, 'plant', 0)['frozen']) == (7, 2)
    # ctx ticks at 2,4,6,8..: only 8.0 falls in (7.1, 9.1]; it started with no tick before the first read -> all frozen
    assert (win(s, 'ctx', 0)['from_tick'], win(s, 'ctx', 0)['frozen'], win(s, 'ctx', 0)['normal']) == (4, 1, 0)
    assert s['grants'] == 1 + 18 + 2 * 2


def test_cs_s2_shape_fifteen_periods():
    s = sched({'plant': (60, F(2, 10), True), 'weather': (900, F(0), False)}, [('train', 2, 2880)],
              agent=(60, F(1, 10)))
    assert s['window_periods'] == 15
    assert win(s, 'plant', 0)['frozen'] == 15
    assert (win(s, 'weather', 0)['frozen'], win(s, 'weather', 0)['normal']) == (1, 0)


def test_faster_plant_freezes_every_tick_of_the_window_and_of_the_startup():
    s = sched({'plant': (1, F(2, 10), True)}, [('train', 2, 3)], agent=(2, F(1, 10)))
    assert s['window_periods'] == 1
    assert s['federates']['plant']['startup_frozen'] == 1        # tick 1.2 precedes the first read at 2.1
    assert (win(s, 'plant', 0)['from_tick'], win(s, 'plant', 0)['frozen']) == (8, 2)   # 8.2, 9.2 in (8.1, 10.1]


def test_test_episodes_get_their_own_windows_and_the_phase_switch():
    s = sched({'plant': PLANT, 'ctx': CTX}, [('train', 2, 4), ('test', 2, 3)])
    assert [e['phase'] for e in s['episodes']] == ['train', 'train', 'test', 'test']
    assert [w['next_phase'] for w in s['federates']['plant']['windows']] == ['train', 'test', 'test']
    assert s['grants'] == 1 + 8 + 6 + 3


def test_no_reset_means_no_window():
    s = sched({'plant': PLANT, 'ctx': CTX}, [('train', 3, 6)], mode='none')
    assert s['window_periods'] == 0 and s['grants'] == 1 + 18
    assert s['federates']['plant']['windows'] == []


def test_episode_not_a_whole_number_of_ticks_of_a_federate_is_an_error():
    with pytest.raises(ValueError, match=r"slow.*real_period"):
        sched({'plant': PLANT, 'slow': (4, F(0), False)}, [('train', 2, 6)])


def test_single_episode_has_no_window():
    s = sched({'plant': PLANT}, [('train', 1, 6)])
    assert s['federates']['plant']['windows'] == [] and s['grants'] == 7


def test_time_stop_counts_the_ticks_up_to_the_last_agent_grant():
    s = sched({'plant': PLANT, 'ctx': CTX}, [('train', 3, 6)])
    # last grant 21.1: plant ticks 1.2..20.2 (20), ctx ticks 1.0..21.0 (21: one extra, it feeds the last read)
    assert (s['federates']['plant']['time_stop'], s['federates']['ctx']['time_stop'], s['agent_time_stop']) == (20, 21, 21)


def test_agent_federate_gets_window_periods():
    """The agent cannot compute W (lcm of every federate's period): the planner hands it over in its own rl_config."""
    from sm_harness import FakeRedis, make_manager
    from utils.config_reader import read_scenario_config
    cfg = read_scenario_config('rl_boundary_probe')
    m = make_manager(cfg, FakeRedis())
    m._setup_classic_scenario = m._scenario_setup_timing_vars
    m._setup_scenario()
    assert cfg.federations['rl_federation'].federate_configs['rl_agent'].rl_config == {'reset_schedule': {'window_periods': 1}}
