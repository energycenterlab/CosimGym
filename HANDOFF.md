# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-12-02, `eclab-cloud1`)

Phase **S2** of `docs/changes_reports/synchronization_semantics_plan.md`: `synchronization.cycles: auto_break | error`, source/sink heuristic, DEBUG log, `execution_plan`.

## Current progress

Branch `ScenarioManager-refactoring` (HEAD `2bce441` = S1). S2 **implemented, NOT committed**. Plan S2 ticked with Esito (Italian).
- Full pytest before the plan slimming: 716 passed, 2 skipped; re-run after it: see below (`s2_pytest3.log`).
- Regression suite (full) NOT run: needs the user's go-ahead. Via `run_scenario`: `sync_autobreak_test`, `combo_autobreak_multifed`, `cs_s0_baseline`, `sync_delay_probe` all PASS.
- `sync_autobreak_test` results == `cs_s0_baseline` results (only `metadata.json` differs).
- Code graph rebuilt.

### Done
- `config_dataclasses.py`: `SynchronizationConfig.cycles: Literal['auto_break','error'] = 'auto_break'`; legacy `validate_causality_cycles` kept but ignored (removed in S8).
- `sync_planner.py`: `_validate_causality_cycles(arcs)` rewritten (Eades–Lin–Smyth; rl first; weight = #variables; ties = YAML order; WARNING per broken arc `causality_origin: auto_break`; `error` raises, message keeps "same_step dependency cycles"); `_cycle_order`, `_build_execution_plan`, `write_execution_plan`; arcs resolved once and shared with `_apply_auto_time_offsets(arcs)`.
- `ScenarioManager.py`: writes `execution_plan.json/.md` next to `execution_metrics.json` only if `logger_system` exists (OSError -> warning).
- New YAMLs: `sync_autobreak_test.yaml`, `combo_autobreak_multifed.yaml` (3-fed ring over 2 federations).
- Docs: `synchronization.md`, `general.md`, `troubleshooting.md`; KNOWN_ISSUES §21 (new); plan Esito.

### `tests/` diff
- NEW `tests/test_sync_planner_s2.py` (135 tests, written first, red on HEAD). Corpus test `SKIP` (line ~237) = `bui0_heatingpower_DQN`, `sync_delay_probe`, `sync_autobreak_test`, `combo_autobreak_multifed`.
- `tests/test_scenario_manager_sync.py` (approved): deleted `test_same_step_cycle_raises`, `test_validation_can_be_disabled`, `test_cycle_raises_from_timing_setup` (replaced by S2 tests); comment added in `TestCycles`. `test_next_step_edge_breaks_cycle` kept.
- `tests/scenario_manager_golden.json` (approved): +235 lines, 0 modified/removed (2 new entries).
- `tests/regression_suite.py`: `import json`; `SCENARIOS += sync_autobreak_test`; `COMBOS += combo_autobreak_multifed`; `EXPECT_BROKEN` dict; in `run_scenario` (after the PORT retry) a check that `logs/<tmp>/*/execution_plan.json` records the expected broken arc — only for names in `EXPECT_BROKEN`.

### Hunk map for `git add -p`
- Schema `config_dataclasses.py` (3 lines); planner `sync_planner.py`; manager `ScenarioManager.py` (import + write block).
- YAML: 2 new files. Tests as above. Docs: 3 user-guide pages, KNOWN_ISSUES §21, plan.

## What worked
- Corpus check: heuristic reproduces the hand-written `next_step` arcs on 110 scenarios; no same_step SCC exists in the corpus, so the golden is unaffected by behaviour.
- Perf, WITHOUT tracemalloc (the earlier tracemalloc numbers were inflated, ignore): the first plan version (one dict per arc) doubled the planner (0.14→0.23 s at n=3001). Fix, test-first: the plan lists only delayed/staged arcs + counts `arcs_total`/`arcs_same_step`. Now plan build 0.005 s (n=3001) / 0.02 s (n=9001); total on par with HEAD (≈0.13 s; 0.65–0.9 s at n=9001, noise); JSON 1.4 MB, write 0.07 s. Tracemalloc appears only in scratchpad perf scripts, never in `src/`; guard test `test_planner_does_not_trace_memory`.
- Remaining known cost (S1, pre-existing): `_reaches` per next_step arc is O(n) → at n=9001 ≈0.3–0.5 s inside `_validate_causality_cycles` (was in `_apply_auto_time_offsets` on HEAD; net equal). Candidate for a later optimisation phase; not touched.

## What did not work / decisions
- Deep chains (>~1000) → `RecursionError` in the pre-existing recursive Tarjan (HEAD too). KNOWN_ISSUES §21, not scheduled. Perf harness therefore used chains of 500.
- `sync_delay_probe` excluded from the corpus test (mutual next_step on purpose).
- Dead SCC>1 fallback branch in `_apply_auto_time_offsets` left in place (user decision).
- Stale text "raises RuntimeError" still in `scripts/scaling_study/CONTRACT.md:76`, `RUNBOOK.md`, `gen_scenario.py`, `findings/phaseD_exchange.md` (outside `docs/`, untouched).

## Open / next steps
1. Check `s2_pytest2.log` (0 failed); then ask the user's go-ahead for the full regression suite (`conda run -n cosim_gym python tests/regression_suite.py`).
2. Discuss the perf numbers with the user.
3. Author commits S2. Next: S3 (manual offsets "all or none", violations become errors).
4. Carry-over: `rl_integration.md`/`overview.md` staging text (grep found nothing stale); `verify_distributed_demo.py` SystemExit note (R3); graphify not rebuilt (docs changed).
