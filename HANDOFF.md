# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-12-03, `eclab-cloud1`)

Phase **S4** of `docs/changes_reports/synchronization_semantics_plan.md` ("Fix collegati": F-05, F-26, F-66, F-69). Only S4.

## Current progress

Branch `ScenarioManager-refactoring` (HEAD `f1f7707` = S3). S4 **implemented, NOT committed**. Plan S4 ticked with Esito (Italian). Code graph rebuilt (before the last string-only edit).
- Full pytest (`GOLDEN_SLOW=1`): **747 passed, 2 skipped** (baseline 738 + 9 new). It predates one string-only change (ambiguity hint wording in `_why_unresolved`, one test line); after it, s4/sync/golden/s2 files re-run: 280 passed, 3 skipped.
- Regression suite: **NOT run** (needs the author's go-ahead; last: 52 passed, 0 FAILED, 2 xfail).

### Done
- **F-05**: nothing to do (fixed in S1; covered by `test_default_causality_applies_to_unmarked_subscription`, `test_scenario_default_causality_applies_when_omitted_F05`). No red test possible.
- **F-26**: `sync_planner._scenario_setup_timing_vars` raises `ValueError` listing federates whose `real_period` is not a multiple of the minimum (TODO removed).
- **F-66**: `_subscription_arcs` collects unresolved targets in the same pass and raises one `ValueError` at the end (consumer, key, reason via `_why_unresolved`: "no federate with that name" / "ambiguous ... federate names must be unique across federations"). `Adelaide_test.yaml`: target → `my_fmu_federate.0/Indoor Temp.` (verified in the FMU `modelDescription.xml`); `causality: next_step` was already declared, so no new cycle.
- **F-69**: probe (temporary instrumentation, removed) on `sync_manual_offsets_test`, `sync_delay_probe`, `cs_s4_topo`, `cs_s5_dt`, `cs_s2_dqn`: ~1,900 requests, granted ≠ requested only at `ts=1` (initial offset). Hypothesis NOT reproduced. Author chose: one-off WARNING in `BaseFederate.request_time_advance` if `granted < requested − 1e-9`; no change to `ts`/`date_time` nor to the `uninterruptible` default.
- Docs: `synchronization.md` (two checks), `federate.md` (flag note), `future_and_TODOs/synchronization_causality_plan.md` (event-driven prerequisite reworded), KNOWN_ISSUES (§4 without the dangling-subscription point; §17 reduced to the residual legacy `auto_offset` keys item → S8, per the author's choice), plan Esito.

### `tests/` diff
- NEW `tests/test_sync_planner_s4.py` (9 tests: F-26 ×3, F-66 ×4, F-69 ×2; red on HEAD except controls).
- `tests/test_scenario_manager_sync.py` (approved): `test_unresolved_target_is_silently_dropped` → `test_unresolved_target_raises_F66`; `test_non_divisor_period_is_truncated_F26` → `test_non_divisor_period_raises_F26` (both `pytest.raises`); header comment updated.
- `tests/scenario_manager_golden.json` (approved): ONE line, Adelaide_test target string.
- `tests/regression_suite.py`: unchanged. `Adelaide_test` stays in `KNOWN_FAIL` (MinIO object missing; only config-level verification possible). No new scenario (validation errors, unit-covered).

### Hunk map for `git add -p`
- `src/core/orchestration/sync_planner.py`: F-26 block after `min_real_period`; `_why_unresolved` + collect-and-raise in `_subscription_arcs`; removed TODO.
- `src/core/BaseFederate.py`: class attr `_early_grant_warned` + warning in `request_time_advance`.
- `src/scenarios/Adelaide_test.yaml`: 1 line.
- Docs: `KNOWN_ISSUES.md`, plan, `synchronization.md`, `federate.md`, `synchronization_causality_plan.md`.
- Tests as above.

## What worked
- Perf (WITHOUT tracemalloc, 4 alternated pairs HEAD `git archive` / working tree): planner n=3000 ≈0.10–0.12 s both; `request_time_advance` ≈3.7 µs both; maxrss ≈180 MB both. Script: scratchpad `perf_s4.py`.
- Corpus scan (scratchpad `scan_unres.py`): only `Adelaide_test` had an unresolved target; no scenario has a non-multiple `real_period`.

## What did not work / notes
- A federation-qualified target is NOT a valid fix for an ambiguous name (`federation.md:134`: HELICS gets the string unchanged; publication keys are global) — hence the "rename one" message.
- `Ritocchi finali` untouched; S4 makes nothing in it stale. Not rebuilt: graphify (docs changed in S2–S4).
- Never run the regression suite and pytest/`run_scenario` together (`_regr_*.yaml`).

## Open / next steps
1. Author: review, commit S4, and give the go-ahead for the full regression suite (S4 gate).
2. Next phase: S5 (`scheme: sequential | parallel`), plan section `### S5`.
3. Residual known issues: §17 (legacy `auto_offset` keys, S8), §21 (recursive Tarjan), `_reaches` O(n) per `next_step` arc.
