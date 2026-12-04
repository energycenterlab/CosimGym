"""
rl_scripted_probe.py

Test-only RL agent for the episode-boundary probe (S6b, `docs/changes_reports/synchronization_semantics_changes.md`).
It does not learn: action k is the known value ``1 + k % 40`` (never 0, which is also the reset value), so every action
is identifiable in the plant's storage. Set ``PROBE_AGENT_LOG`` to a file path to get a JSONL of what the agent
actually saw and did (reset obs, obs it acted on, action, next obs).
"""
import json
import os

import numpy as np

from ...base_agent_rl import RLAgent


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


class RL_Scripted_Probe(RLAgent):
    def __init__(self, env, logger=None, rl_task=None):
        super().__init__(env, logger, rl_task)
        self._k = 0
        self._log_path = os.environ.get('PROBE_AGENT_LOG')

    def _log(self, **row):
        if self._log_path:
            with open(self._log_path, 'a') as f:
                f.write(json.dumps(_plain(row)) + '\n')

    def act(self, obs, deterministic=False):
        a = 1 + self._k % 40
        self._log(ev='act', k=self._k, a=a, obs=obs)
        self._k += 1
        return a

    def _reset_env(self):
        obs, _ = self.env.reset()
        self._log(ev='reset', obs=obs)
        self.obs = obs

    def _loop(self, total_steps, reset_on_terminated):
        self._reset_env()
        for _ in range(total_steps):
            action = self.act(self.obs)
            obs, _, terminated, _, _ = self._env_step(action)
            self._log(ev='step', mode=self._mode, next_obs=obs, terminated=bool(terminated))
            if terminated and reset_on_terminated:
                self._reset_env()

    def online_training_loop(self):
        self._mode = 'train'
        self._loop(self.rl_task.run.train.total_steps, True)

    def testing_loop(self):
        self._mode = 'test'
        self._loop(self.rl_task.run.test.total_steps, True)
