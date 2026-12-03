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
