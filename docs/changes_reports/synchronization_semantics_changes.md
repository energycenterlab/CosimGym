# Synchronization semantics — changes report

Pair of `synchronization_semantics_plan.md`. Written phase by phase; S9 completes it (S0–S4, S6–S8 sections still to be added).

## S5 — `scheme: sequential | parallel` (2026-12-03)

**What**: `synchronization.scheme` (default `sequential`). `parallel` = Jacobi: every `time_offset` is 0, every arc `next_step` and not staged. At equal HELICS time the value of the same instant is never delivered (S0(e)), so each arc costs exactly 1 tick naturally. Implemented in `SyncPlanner._plan_parallel` (`src/core/orchestration/sync_planner.py`); the execution plan reports `scheme` and the counts `arcs_total` / `arcs_converted_same_step`.

**Why refused at launch** (`ValueError` listing the federates): declared `time_offset` (contradicts the scheme); `flags.wait_for_current_time_update: true` (HELICS would deliver same-instant values; several such federates deadlock, error -101 measured); `type: rl` (not re-checked until S6, KNOWN_ISSUES §22).

**Alternatives rejected**: silently ignoring offsets/flag (hides a wrong config); converting RL to parallel without S6 checks.

**Semantics note**: multi-rate fast→slow `next_step` is 1 s in parallel but 15 s (staged) in sequential; slow→fast is zero-order hold. Documented in `docs/user_guide/scenario_configuration/synchronization.md`.

**Timings** (no tracemalloc, alternated runs):

| Measure | sequential | parallel |
| --- | --- | --- |
| Planner, n=3000 (4 pairs HEAD/new) | 0.10–0.12 s (HEAD identical), 179 MB | 0.064–0.074 s (≈−40%), 175 MB |
| `benchmark_scale_local`, 1 simulated day, wall clock, 2 runs | 32.1 s, 28.9 s | 29.3 s, 28.3 s |

The end-to-end difference is within noise: process start-up and HELICS dominate, not the planner. A real scaling comparison (`scripts/scaling_study/`) is left open in `docs/future_and_TODOs/synchronization_causality_plan.md`.

**Tests**: `tests/test_sync_planner_s5.py` (13), `test_parallel_check_flags_a_same_instant_delivery` in `tests/test_sync_semantics.py`; regression scenarios `sync_parallel_probe` (SCENARIOS) and `combo_scheme_parallel_dist` (COMBOS, parallel + distributed). Golden: +2 entries only. `test_sync_planner_s2.py` corpus test now skips `scheme: parallel` scenarios (no `auto_break` to compare).

**Problems hit**: (1) a hacked scenario with `wait_for_current_time_update: true` on several federates failed in HELICS with `[-101] Multiple federates declaring wait_for_current_time flag will result in deadlock` — this is why the flag is refused under `parallel`; (2) `test_corpus_auto_break_matches_handwritten_next_step` failed on the two new parallel scenarios (it compares `auto_break` arcs, which do not exist in `parallel`) — fixed by skipping `scheme: parallel` scenarios by rule, not by name.

## S6 — RL exchange semantics (2026-12-03)

**What**: `reinforcement_learning_config.environment.exchange: auto | manual` (default `auto`). The planner guarantees an action→observation latency of one agent tick for every *response* observation (producer reachable from the agent) and reads *context* observations as declared. `RL_Federate` no longer needs `use_staged_next_step`.

**Modified**: `src/utils/config_dataclasses.py` (field); `src/core/orchestration/sync_planner.py` (`_enforce_rl_exchange`, `_validate_rl_latency`, `rl-entry` head in `_cycle_order`, `rl` block in `execution_plan.json`, new message for RL under `parallel`); `src/core/RL_Federate.py`, `src/core/BaseFederate.py` (removed staging path and dead `staged_value`).

**Why**: `use_staged_next_step` patched only `bui0_heatingpower_DQN` (hand-written `next_step` action, order feeder→building→RL: the agent loop took 2 ticks). With the exchange rule the right wiring is derived (auto) or checked (manual), for future scenarios too. Pattern A (action `same_step`, observation `next_step`, order feeder→RL→plant) is the correct one.

**Alternatives rejected**: warning only (an MDP broken silently); keeping `auto_break` as the origin of the rewritten arc (false provenance); RL under `parallel` (d = 2 by construction, hybrid scheme deferred); delay compensation (changes the MDP, deferred).

**Result**: corpus of 43 RL scenarios unchanged except `bui0_heatingpower_DQN` (`HeatingLoadTarget` same_step → next_step, a response observation of `building_federate`); no scenario hits the new errors. **Tests**: `tests/test_sync_planner_s6.py` (55); S2 assertions on the origin updated (`rl_enforced`).

**Problem found, not caused by S6**: on `smoke_rl_dqn` (HEAD identical) the first transition of each episode is wrong (lost first action, stale `observations_before_action[0]`): Known Issues §24, phase S6b.
