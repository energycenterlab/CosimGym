# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-12-02, `eclab-cloud1`)

Phase **S1** of `docs/changes_reports/synchronization_semantics_plan.md`: causality resolved once and persisted; one delay mechanism per arc (order vs staging); fix of the double delay (old KNOWN_ISSUES §16).

## Current progress

Branch `ScenarioManager-refactoring` (HEAD `f1f8e14`). S1 **implemented, NOT committed**. Plan S1 ticked with Esito. **Regression suite: 49 passed / 0 FAILED / 2 xfail** (simple_test_rlagent, Adelaide_test); `sync_delay_probe` now PASS, `eplus_ec_pattern_test` PASS. S1 gate closed.

- `sync_delay_probe` passes (backward next_step = 1 tick; equal-offset next_step = 1). `KNOWN_FAIL` entry removed, KNOWN_ISSUES §16 and §8 (F-05) deleted; probe added to `SCENARIOS` in the regression suite (it was only in KNOWN_FAIL before, so it would have left the suite).
- Golden (`scenario_manager_golden.json`) unchanged (113 passed fast). Full pytest `GOLDEN_SLOW=1`: 583 passed, 2 skipped.
- Code graph rebuilt.

### Done
- `config_dataclasses.py`: `FedSubscription` += `causality` (Optional), `causality_origin`, `staged`; `FedTimingConfig` += `time_offset_source`, `stage`.
- `sync_planner.py`: `_federate_nodes`, `_subscription_arcs`, `_resolve_causalities`, `_reaches`, `_order_graph` (G': same_step arcs + per next_step arc: staging if p⇝c exists, else c→p), `_assign_mechanisms` (sets `staged`, WARNING on same_step violated by offsets / staged producer faster than consumer); `_apply_auto_time_offsets` now uses G' and records `stage`/`time_offset_source`.
- `BaseFederate.py`: staging only when `sub['staged']`; local causality fallback kept.
- 15 scenario YAMLs: removed `default_subscription_causality: next_step` (offsets unchanged). `eplus_ec_pattern_test.yaml` keeps it (now active via F-05) — NOT yet checked its planner output.
- Docs: `synchronization.md`, `synchronization_causality_plan.md` (ref), plan tick + Esito.

### `tests/` diff
- NEW `tests/test_sync_planner_s1.py` (17 tests, written first; 16 red on HEAD).
- `tests/test_scenario_manager_sync.py`: 2 R0 assertions changed **with user approval**: `test_scenario_default_causality_ignored_when_omitted_F05` → `..._applies_when_omitted_F05`; `test_next_step_edges_do_not_order` → `test_isolated_next_step_order_consumer_first` ({b:0.0,a:0.1}); docstring line updated.
- `tests/regression_suite.py`: `KNOWN_FAIL["sync_delay_probe"]` removed; `("SYNC delay probe","sync_delay_probe")` added to `SCENARIOS`.
- `tests/test_sync_semantics.py`: comments only (the second replacement may not have matched — check).

### Hunk map for `git add -p`
- Schema: `config_dataclasses.py`. Planner: `sync_planner.py`. Federate: `BaseFederate.py`.
- YAML: 15 files (one-line deletions). Tests as above.
- Docs: `synchronization.md`, `synchronization_causality_plan.md`, plan, KNOWN_ISSUES (§8, §16 deleted), this file.

## What worked
- Corpus scan (112 scenarios): no offset changes once default lines removed; only `bui0_heatingpower_DQN` has a staging arc. RL federation is created before the planner runs (`_modify_config_for_online_training` → `_setup_classic_scenario`), so agent subscriptions are planned too.
- Probe via `regression_suite.run_scenario('sync_delay_probe')`: (True, 4.4 s).

## What did not work / decisions
- Deviation from plan step 6: equal-offset next_step is NOT staged (HELICS natural delay 1).
- Perf (4 alternating runs, arcs resolved once): planner n=9001 ≈1.85→2.4 s, 31→38 MB (one-off setup, accepted); `_receive_inputs` unchanged ≈720 µs/1000 subs.

## Open / next steps
1. Author commits S1. Next phase: S2 (`auto_break`).
2. Grep `rl_integration.md`/`overview.md` for staging wording.
4. `verify_distributed_demo.py` SystemExit note from R3 remains.
5. graphify not rebuilt (docs changed). Author commits (nothing committed by Claude).
