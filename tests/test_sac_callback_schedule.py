"""SB3 fills whole train_freq rollouts: the callback stops learn() at total_steps, but only mid-rollout."""
from types import SimpleNamespace

import numpy as np

import sm_harness  # noqa: F401  (puts src/ on sys.path)
from models.model_catalog.RL_agents.rl_simple_SACsb3 import BestEpisodeCheckpointCallback
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit


def _step(cb, timesteps, collected, freq=100):
    cb.model = SimpleNamespace(train_freq=TrainFreq(freq, TrainFrequencyUnit.STEP))
    cb.num_timesteps = timesteps
    cb.locals = {"rewards": np.array([0.0]), "dones": np.array([False]), "num_collected_steps": collected}
    return cb._on_step()


def test_stops_mid_rollout_past_schedule():
    cb = BestEpisodeCheckpointCallback("unused", total_steps=40)
    assert _step(cb, 39, 39) is True
    assert _step(cb, 40, 40) is False


def test_exact_multiple_lets_last_rollout_finish():
    cb = BestEpisodeCheckpointCallback("unused", total_steps=200)
    assert _step(cb, 199, 99) is True
    assert _step(cb, 200, 100) is True  # complete rollout: transition stored and train() runs


def test_no_schedule_never_stops():
    assert _step(BestEpisodeCheckpointCallback("unused"), 10**6, 1) is True
