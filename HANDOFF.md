# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-12-02/03, `eclab-cloud1`)

Phase **S3** of `docs/changes_reports/synchronization_semantics_plan.md`: manual `time_offset` as an expert mode, "all or none" per connected component, validated against the causalities.

## Current progress

Branch `ScenarioManager-refactoring` (HEAD `06af438` = S2). S3 **implemented, NOT committed**. Plan S3 ticked with Esito (Italian).
- Full pytest (`GOLDEN_SLOW=1`, before the last small `stage` fix): **738 passed, 2 skipped** (baseline 719). After the `stage` fix: sync/golden/s1/s2/s3 files re-run, 306 passed. A full re-run is not repeated.
- Regression suite (full, run after the `stage` fix, covers S2+S3): **52 passed, 0 FAILED, 2 xfail** (`simple_test_rlagent`, `Adelaide_test`, both known); unit phase 735 passed, 5 skipped (no `GOLDEN_SLOW`). Gate S2 and S3 closed. No `_regr_*.yaml` left behind.
- Code graph rebuilt.

### Done
- `config_dataclasses.py`: `AutoOffsetConfig` keeps only `offset_step` (`enabled`, `override_existing_offsets` removed; old YAMLs load, keys ignored).
- `sync_planner.py`:
  - `_manual` attribute + `_classify_components(arcs)`: union-find over ALL arcs (any federation, RL included), cached. All declared → manual; partly → one WARNING per component, all automatic; isolated federate judged alone.
  - `_assign_mechanisms`: `same_step` with `off_p >= off_c` → `RuntimeError` listing every violation (was WARNING).
  - `_validate_causality_cycles`: in a manual SCC the order is the offsets; closing arcs are `off_p >= off_c` (`causality_origin: auto_break`); `cycles: error` suggests that arc.
  - `_apply_auto_time_offsets`: manual nodes keep offset, `time_offset_source='manual'`, `stage` stays None; manual nodes excluded from `max_stage`.
- `sync_delay_probe.yaml`: p_e1.in_1 same_step → next_step (equal offsets same_step is now an error).
- New `src/scenarios/sync_manual_offsets_test.yaml` (all four federates declare offsets 0.0/0.1/0.2/0.3).
- Docs: `synchronization.md` (new "Manual offsets" section), `general.md`, `overview.md`, `federate.md`; KNOWN_ISSUES §17 (+1 bullet: legacy keys silently ignored); plan Esito.

### `tests/` diff
- NEW `tests/test_sync_planner_s3.py` (18 tests, written first, red on HEAD).
- `tests/test_sync_planner_s1.py` (approved): `test_same_step_against_manual_order_warns_not_raises` → `test_same_step_against_manual_order_raises` (`pytest.raises`).
- `tests/test_scenario_manager_sync.py` (approved): `test_explicit_offset_kept_unless_override` → `test_single_explicit_offset_makes_the_group_mixed_so_all_automatic`; `test_disabled` deleted.
- `tests/test_sync_semantics.py`: only two REPORT_ONLY labels (p_e1 in_1/in_2).
- `tests/test_sync_planner_s2.py`: `sync_manual_offsets_test` added to the corpus `SKIP`.
- `tests/regression_suite.py`: `SCENARIOS += sync_manual_offsets_test`; `EXPECT_BROKEN += sync_manual_offsets_test` (building→pid).
- `tests/scenario_manager_golden.json` (approved, regenerated with `GOLDEN_SLOW=1`): 69 `time_offset` values changed in 14 mixed scenarios, `sync_delay_probe` p_e1.in_1 causality, + new entry for `sync_manual_offsets_test`. No key added/removed otherwise.

### Hunk map for `git add -p`
- Schema (`config_dataclasses.py`, 2 lines); planner (`sync_planner.py`: `_classify_components`, `_assign_mechanisms`, cycles manual branch, `_apply_auto_time_offsets`); YAML: probe edit + 1 new file; tests as above; docs: 4 user-guide pages, KNOWN_ISSUES §17, plan.

## What worked
- Perf (WITHOUT tracemalloc, alternating HEAD via `git archive`/working tree, chains of 500): n=3000 ≈ 0.105 → 0.113 s (+~10 ms), n=9000 0.56–0.83 s for both (noise); memory not measurably different. Script: scratchpad `perf_s3.py`.
- Corpus: no scenario uses legacy keys in a way that changes behaviour (`pv_batt_DQN` has `override_existing_offsets: true`, is mixed, golden unchanged).

## What did not work / notes
- `ru_maxrss` delta is a coarse high-water mark: do not claim a memory gain.
- Do not `pkill -f` a pattern that matches your own shell (exit 144); Monitors with `pgrep -f "pytest ..."` match themselves and never end.
- Stale text "raises RuntimeError" still in `scripts/scaling_study/{CONTRACT,RUNBOOK}.md`, `gen_scenario.py`, `findings/phaseD_exchange.md` (outside `docs/`, untouched). `generate_scale_benchmark.py` and `generate_s1_replicas.py` still write the legacy `auto_offset` keys (→ S8). `verify_distributed_demo.py` SystemExit note (R3) not checked. `rl_integration.md`/`overview.md`: no stale staging text found.
- Known, untouched: KNOWN_ISSUES §21 (recursive Tarjan), `_reaches` O(n) per next_step arc.

## Open / next steps
1. Author commits S3. Next phase: S4 (F-05 test, F-26, F-66, F-69). Plan section: `### S4 — Fix collegati`.
2. The plan now has a `### Ritocchi finali` section (stale text outside `docs/`, generators, `_reaches`/Tarjan, graphify): do not forget it at the end.
3. graphify not rebuilt (docs changed). Never run the regression suite and pytest/`run_scenario` at the same time; do not edit `src/`/`tests/` while the suite runs.
