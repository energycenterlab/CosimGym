"""S6b: tick-by-tick executor of a federate's ``rl_config['reset_schedule']`` (planner output, never reinterpreted).

A *frozen* tick does not step the model (it publishes ``init_state``); ``reset`` is the window index on the tick a
window starts (models reset at the start of ``from_tick``, before the step); ``to_test`` marks the first tick after the
window that leads into the test phase (storage switches partition there).
"""
from collections import namedtuple

Tick = namedtuple('Tick', 'reset frozen to_test')


class ResetTimeline:
    def __init__(self, schedule):
        self.windows = schedule['windows']
        self.startup_frozen = schedule['startup_frozen']
        self.time_stop = schedule['time_stop']
        self._ticks = {}
        for i, w in enumerate(self.windows):
            end = w['from_tick'] + w['frozen'] + w['normal']
            for j in range(w['frozen'] + w['normal']):
                self._ticks[w['from_tick'] + j] = Tick(i if j == 0 else None, j < w['frozen'], False)
            if w['next_phase'] == 'test':
                self._ticks[end] = Tick(None, False, True)  # end > every tick of this window; a later window may overwrite it

    def tick(self, ts):
        if ts <= self.startup_frozen:
            return Tick(None, True, False)
        return self._ticks.get(ts, Tick(None, False, False))

    def span(self, window=None):
        """Model steps from the start of ``window`` (None = start-up) up to the next reset, or to ``time_stop``."""
        if window is None:
            start, frozen = 1, self.startup_frozen
        else:
            start, frozen = self.windows[window]['from_tick'], self.windows[window]['frozen']
        nxt_i = 0 if window is None else window + 1
        nxt = self.windows[nxt_i]['from_tick'] if nxt_i < len(self.windows) else self.time_stop + 1
        return max(1, nxt - start - frozen)
