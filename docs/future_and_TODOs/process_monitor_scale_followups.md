# Process monitor polling at scale — follow-up

`FederateLauncher._monitor_processes` (`src/core/orchestration/federate_launching.py`) polls every
federate process with `Popen.poll()` each round, and `poll()` is O(N) in the list it scans, so one round
is O(N²). Measured 2026-12-02 (throwaway script, no simulation):

| processes | CPU of one core spent polling |
|---|---|
| 500 | ~0.35 % |
| 2000 | ~18 % |
| 4000 | ~78 % |

Decision (R3, O-6): left as is — irrelevant up to the sizes run today. Revisit before runs beyond ~2000
local processes. Options considered: `os.waitpid(-1)` (rejected: steals return codes from `Popen`, which
then reports wrong exit statuses); `pidfd_open` + `select` (Linux ≥ 5.3, O(ready) per round, needs a
non-Linux fallback); polling in batches with a rotating cursor (keeps portability, bounds the cost per round).

Done when: a scenario with ≥ 2000 federates shows the monitor under ~5 % of a core.
