# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-12-03, `eclab-cloud1`)

Phase **S5** of `docs/changes_reports/synchronization_semantics_plan.md`: `synchronization.scheme: sequential | parallel`. Only S5.

## Current progress

Branch `ScenarioManager-refactoring` (HEAD `679d38a` = S4). S5 **implemented, NOT committed**. Plan S5 ticked with Esito (Italian). Code graph rebuilt after the main edits (not after the last doc-only edits).
- Regression suite (full, after S5): **54 passed, 0 FAILED, 2 xfail** (`simple_test_rlagent`, `Adelaide_test`). Includes both new scenarios.
- Full pytest (`GOLDEN_SLOW=1`, final tree, 2026-12-03): **765 passed, 2 skipped** (baseline 747 + 18 new; the 2 corpus-test ids for the parallel scenarios no longer exist because they are excluded by rule).

### Done
- `config_dataclasses.py`: `SynchronizationConfig.scheme: Literal['sequential','parallel'] = 'sequential'`.
- `sync_planner.py`: `_plan_parallel` (all offsets 0, stage 0, every arc `next_step` unstaged; converted same_step arcs get `causality_origin: parallel`; skips cycle check, `auto_offset` and `_reaches`). Refused with one `ValueError` listing federates: declared `time_offset`, `flags.wait_for_current_time_update: true`, `type: rl`. F-66/F-26 still raise. Plan JSON reports `scheme`, `arcs_total`, `arcs_converted_same_step` (no arc list); `write_execution_plan` has a parallel branch.
- Docs: `synchronization.md` (new section "Scheme: parallel", YAML example, summary row), `general.md` (2 places), `overview.md`, `KNOWN_ISSUES.md` §22 (RL refused under parallel → S6), `future_and_TODOs/synchronization_causality_plan.md` (scaling-cost line), plan Esito, new `docs/changes_reports/synchronization_semantics_changes.md` (S5 section only; S9 completes it). `developer_guide.md` and `scenario_tests.md` left unchanged on purpose (no command changed; catalogue does not list `sync_*`).
- Perf (WITHOUT tracemalloc, alternated HEAD `git archive` / working tree): planner n=3000 sequential 0.10–0.12 s both, 179 MB; parallel 0.064–0.074 s, 175 MB. `benchmark_scale_local` copy, 2+2 alternated: sequential 32.1/28.9 s, parallel 29.3/28.3 s → noise. Verified the parallel run's `execution_plan.json` has scheme `parallel`, offsets all 0. Scripts: scratchpad `perf_s5.py`, `bench.py`.

### `tests/` diff
- NEW `tests/test_sync_planner_s5.py` (13 tests; 9 red on HEAD, 4 controls).
- `tests/test_sync_semantics.py`: `EXPECTED_PARALLEL`, `check_parallel_probe_results`, test `test_parallel_check_flags_a_same_instant_delivery`.
- `tests/test_sync_planner_s2.py` (approved): corpus test now excludes scenarios containing `scheme: parallel` via `_is_parallel`; no assertion changed.
- `tests/scenario_manager_golden.json` (approved): +540 lines, 0 deleted (2 new entries).
- `tests/regression_suite.py`: SCENARIOS += `sync_parallel_probe`; COMBOS += `combo_scheme_parallel_dist`; `POST_CHECK`; `EXPECT_PARALLEL` check on `execution_plan.json`.
- NEW scenarios: `src/scenarios/sync_parallel_probe.yaml`, `src/scenarios/combo_scheme_parallel_dist.yaml`.
- Note: `git status` also shows S4 changes (HANDOFF of S4 said "NOT committed"; check `git log` — the S4 commit `679d38a` exists, so S4 files like `BaseFederate.py`, `test_sync_planner_s4.py` appearing in the graph diff may be stale graph state; trust `git status`).

### Hunk map for `git add -p`
- `src/core/orchestration/sync_planner.py`: `self._converted`; `_plan_parallel`; branch in `_scenario_setup_timing_vars`; `scheme`/counts in `_build_execution_plan`; parallel branch in `write_execution_plan`.
- `src/utils/config_dataclasses.py`: 1 field.
- Scenarios + tests as above; docs as above (incl. the new changes report).

## What worked
- HELICS at equal time never delivers the same-instant value → delay 1 tick for free (probe: every edge 1 tick; slow→fast zero-order hold 1..15 s).
- Multi-rate difference (documented): fast→slow `next_step` is 1 s in parallel but 15 s (staged) in sequential.

## What did not work / notes
- Hacked scenario with `wait_for_current_time_update: true`: HELICS `[-101]` deadlock with several federates → refused under parallel.
- Skipping the S2 corpus test by scenario *name* was rejected by the author; skipping by rule was approved.
- graph `detect_changes` reports "test gaps" for `SyncPlanner` etc. (coverage "none"): graph artifact, the planner is covered by the `test_sync_planner_s*` files via `sm_harness`.
- Never run the regression suite and pytest/`run_scenario` together (`_regr_*.yaml`).
- Name collision: `parallel_execution` (parallel model execution) is unrelated to `scheme: parallel`.

## Open / next steps
1. Author: review and commit S5.
2. Plan "Rischi e punti aperti": the two stale bullets were struck through and updated (author's request). "Ritocchi finali" re-read: nothing made stale by S5.
3. Next phase: S6 (`RL_Federate`); it must decide how RL works under `scheme: parallel` (KNOWN_ISSUES §22) — the "RL first" rule does not apply there.
4. Residual: §17 (legacy `auto_offset` keys, S8), §21 (recursive Tarjan), `_reaches` O(n) per `next_step` arc, graphify docs graph not updated (docs changed in S2–S5).
