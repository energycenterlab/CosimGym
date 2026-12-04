"""S6b part B: BaseFederate and RL_Federate execute the planner's reset windows (no HELICS: stubs for the broker calls)."""
import logging
from fractions import Fraction as F
from types import SimpleNamespace

import pytest

import sm_harness  # noqa: F401  (puts src/ on sys.path)
from core.BaseFederate import BaseFederate
from core.orchestration.sync_planner import _jsonable, reset_schedule
from core.reset_timeline import ResetTimeline

AGENT = (1, F(1, 10))


class FakeModel:
    def __init__(self, init_outputs):
        self.init_state = SimpleNamespace(outputs=dict(init_outputs))
        self.calls = []

    def _step(self, ts, inputs):
        self.calls.append(('step', ts))
        return {'y': 100 + ts}

    def _reset(self, mode, rel_ts_target, span_ticks):
        self.calls.append(('reset', mode, rel_ts_target, span_ticks))


def make(reachable, init_outputs=None, reset_type='full', rolling_window=None, offset=None):
    """A BaseFederate with the real tick logic and no HELICS; period 1, planner offsets 0.2 (plant) / 0.0 (exogenous)."""
    off = F(1, 5) if reachable else F(0)
    sched = _jsonable(reset_schedule(AGENT, {'f': (1, off, reachable)}, [('train', 3, 6), ('test', 2, 5)])['federates']['f'])
    fed = object.__new__(BaseFederate)
    fed.logger = logging.getLogger('t')
    fed.name, fed.ts, fed.mode = 'f', 0, 'train'
    fed._timeline = ResetTimeline(sched)
    fed.reset_type, fed.rolling_window, fed.reset_count = reset_type, rolling_window, 0
    fed.time_period, fed.offset, fed.time_granted = 1, float(off) if offset is None else offset, 0.0
    fed.config = SimpleNamespace(override_enabled=False)
    fed.parallel_executor = None
    model = FakeModel({'y': -1.0} if init_outputs is None else init_outputs)
    fed.entities = [{'id': 'f.0', 'object': model}]
    fed.inputs, fed.outputs, fed.published = {'f.0': {}}, {'f.0': {}}, []
    fed.pubs = [{'entity_name': 'f.0', 'topic': 'fed/f.0/y', 'pubid': SimpleNamespace(publish=fed.published.append)}]
    return fed, model


def tick(fed, n=1):
    for _ in range(n):
        fed.ts += 1
        fed.time_granted = fed.ts * fed.time_period + fed.offset
        fed._tick_models()


def test_frozen_tick_publishes_init_state_and_does_not_step():
    fed, model = make(reachable=True)
    tick(fed, 6)                                          # ticks 1..6: normal
    assert fed.published == [101, 102, 103, 104, 105, 106]
    tick(fed)                                             # tick 7 = window 0, frozen
    assert fed.published[-1] == -1.0
    assert [c[0] for c in model.calls] == ['step'] * 6 + ['reset']


def test_models_reset_at_from_tick_before_the_step_with_the_span_to_the_next_reset():
    fed, model = make(reachable=False)                    # exogenous: window tick 8 steps normally after the reset
    tick(fed, 8)
    assert model.calls[-2:] == [('reset', 'full', 0, 7), ('step', 8)]
    assert fed.reset_count == 1


def test_rolling_target_counts_windows_in_test_too():
    fed, model = make(reachable=True, reset_type='rolling', rolling_window=4)
    tick(fed, 7 + 7 + 7 + 6)                              # windows 0,1,2 (train) and 3 (train -> test) at ticks 7, 14, 21, 27
    assert [c[2] for c in model.calls if c[0] == 'reset'] == [4, 8, 12, 16]


def test_phase_switches_to_test_after_the_last_train_window():
    fed, _ = make(reachable=True)
    tick(fed, 21)                                         # tick 21 = window 2 (frozen), the last one before the test episodes
    assert fed.mode == 'train'
    tick(fed)                                             # tick 22: first of the test phase
    assert fed.mode == 'test'


def test_frozen_tick_publishing_a_key_without_init_value_is_an_error():
    for init in ({}, {'y': None}):
        fed, _ = make(reachable=True, init_outputs=init)
        with pytest.raises(RuntimeError, match="init_state"):
            tick(fed, 7)


def test_grant_off_the_planned_time_is_an_error():
    fed, _ = make(reachable=True)
    fed.ts += 1
    fed.time_granted = 1.0                                # planned 1.2
    with pytest.raises(RuntimeError, match="planned"):
        fed._tick_models()


# ---- RL_Federate state machine (no HELICS) -------------------------------------------------------------------------
from core.RL_Federate import RL_Federate


def make_agent(W, train=(2, 3), test=(1, 2), mode='train'):
    ag = object.__new__(RL_Federate)
    ag.logger, ag.name, ag.mode = logging.getLogger('t'), 'rl_agent', mode
    ag.ts, ag.time_period, ag.offset, ag.time_granted = 0, 1, 0.1, 0.0
    ag.rl_task = SimpleNamespace(run=SimpleNamespace(train=SimpleNamespace(episodes=train[0], episode_length=train[1]),
                                                     test=SimpleNamespace(episodes=test[0], episode_length=test[1]), mode='online'))
    ag._window_periods, ag._total_episodes = W, train[0] + test[0]
    ag._episodes_done = ag._steps_in_episode = 0
    ag._started = ag._fresh = False
    ag._reset_obs = ag._obs_for_action = None
    ag.reset_observation_defaults, ag.inputs, ag.requests = {}, {'rl_agent': {}}, []
    ag._clear_deferred_inputs = lambda: None
    ag._receive_inputs = lambda force_read_all=False: None
    ag._inputs_to_observations = lambda: {'s': ag.ts}
    ag._action_to_publish = ag._publish_outputs = lambda *a, **k: None
    ag.update_storage = lambda **k: None
    ag.on_episode_end = lambda: None
    ag.agent = SimpleNamespace()

    def req(periods=1):
        ag.requests.append(periods)
        ag.ts += periods
        ag.time_granted = ag.ts * ag.time_period + ag.offset
    ag.request_time_advance = req
    ag._apply_deferred_inputs = lambda: None
    return ag


def run_episode(ag, n):
    for _ in range(n):
        out = ag.step({'a': 1})
    return out


def test_first_reset_is_one_period_later_ones_cost_w_and_final_reset_is_free():
    ag = make_agent(W=3)
    ag.reset_episode()
    assert ag.requests == [1]
    assert run_episode(ag, 3)[1] is True                    # terminated on the 3rd step, counted by the agent
    ag.reset_episode()
    assert ag.requests[-1] == 3 and ag.ts == 1 + 3 + 3
    run_episode(ag, 3); ag.mode = 'test'; ag.reset_episode()  # window into the test phase
    assert [run_episode(ag, 1)[1], run_episode(ag, 1)[1]] == [False, True]   # test.episode_length = 2
    n = len(ag.requests)
    ag.reset_episode()                                      # after the final episode: no window, no request
    assert len(ag.requests) == n


def test_reset_with_zero_window_requests_nothing_after_the_first():
    ag = make_agent(W=0)
    ag.reset_episode(); run_episode(ag, 3); ag.reset_episode()
    assert ag.requests == [1, 1, 1, 1]                      # the first reset + 3 steps; the second reset adds nothing


def test_reset_right_after_a_reset_is_a_no_op_returning_the_cached_state():
    ag = make_agent(W=2)
    s0, _ = ag.reset_episode()
    again, _ = ag.reset_episode()
    assert ag.requests == [1] and again == s0


def test_reset_in_the_middle_of_an_episode_raises():
    ag = make_agent(W=1)
    ag.reset_episode(); run_episode(ag, 1)
    with pytest.raises(RuntimeError, match="without terminated"):
        ag.reset_episode()


def test_step_after_terminated_or_before_any_reset_raises():
    ag = make_agent(W=1)
    with pytest.raises(RuntimeError, match="reset"):
        ag.step({'a': 1})
    ag.reset_episode(); run_episode(ag, 3)
    with pytest.raises(RuntimeError, match="reset"):
        ag.step({'a': 1})


def test_grant_off_the_planned_time_raises_in_the_agent_too():
    ag = make_agent(W=1)
    ag.request_time_advance = lambda periods=1: (setattr(ag, 'ts', ag.ts + periods), setattr(ag, 'time_granted', 0.5))
    with pytest.raises(RuntimeError, match="planned"):
        ag.reset_episode()
