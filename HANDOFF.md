# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-11-30/12-01, `eclab-cloud1`)

Phase **R1a** of `docs/changes_reports/scenario_manager_refactor_plan.md`: extract `sync_planner` and `rl_setup` from
`ScenarioManager` into `src/core/orchestration/` as a pure refactor (golden byte-identical, no S1 fix).

## Current progress

Branch `ScenarioManager-refactoring`. R1a **done, verified, ticked in the plan, NOT committed, not pushed** (author commits).

- New: `src/core/orchestration/{__init__,sync_planner,rl_setup}.py`. Code moved verbatim (sliced by line range).
  - `SyncPlanner(config, logger, start_time, end_time, engine_of=None)` + `reset_in_federate_ticks` (re-exported from `core.ScenarioManager`).
  - `RLScenarioBuilder(config, logger, normalize_causality, start_time, end_time)`.
  - Import direction is one-way: `sync_planner` imports `rl_setup` (`SyncPlanner.rl_builder()`); the builder gets the causality normalizer as a callable.
- `ScenarioManager` keeps thin wrappers with the old names, building the class at call time with the current `start_time`/`end_time`:
  `_sync_planner`, `_scenario_setup_timing_vars` (copies `duration_time`/`min_real_period` back in a `finally`), `_rl_builder`,
  `_offline_learning`, `_create_RL_federation`, `_modify_config_for_testing/_online_training` (read back `rl.end_time`).
  `_federate_engine` stays in the manager (lazy Redis) and is passed as `engine_of`. The uncalled `self._offline_learning` (F-09) still resolves.
- Test diff: `tests/test_scenario_manager_sync.py` is only `make_manager(` → `planner(` (about 18 receiver swaps, no assertion line touched) plus a new
  `planner()` helper in `tests/sm_harness.py`. Golden JSON and `test_scenario_manager_golden.py` untouched.
- Docs: plan ticked + R1a outcome paragraph + header STATUS; KNOWN_ISSUES §8 and `federation.md` references repointed; `developer_guide.md` §5 note on where the code lives;
  `_validate_causality_cycles` name swapped in `scripts/scaling_study/{CONTRACT,RUNBOOK}.md`, `findings/phaseD_exchange.md`, `gen_scenario.py` comments.

## Verification (all against the reference of the previous session)

- `pytest tests --ignore=tests/regression_suite.py`: 511 passed, 5 skipped.
- `GOLDEN_SLOW=1 pytest tests/test_scenario_manager_golden.py`: 116 passed (incl. the 3 huge scenarios), golden JSON unchanged.
- Full `tests/regression_suite.py` (EnergyPlus 23.1.0 on PATH): **46 passed, 0 FAILED, 5 xfail** — same five (pv_batt_DQN, pv_batt_SAC, simple_test_rlagent, Adelaide_test, sync_delay_probe).
- code-review-graph refreshed after the edits; `callers_of` shows the moved RL helpers are called only inside `rl_setup.py`.

## What worked / gotchas

- Slicing the moved methods by line range with a script kept them byte-identical; only `self._federate_engine(` → `self._engine_of(`, `self._normalize_subscription_causality(` → `self._normalize_causality(`, and the `_get_rl_period` call in `_assign_federate_rl_configs` (now via `self.rl_builder()`) changed.
- Keeping the manager entry-point names meant the golden and rl_setup tests (which monkeypatch `_setup_classic_scenario = _scenario_setup_timing_vars`) needed no change.
- Edits made via Bash/python bypass the Edit/Write graph hook: run `build_or_update_graph_tool` manually.
- `rsync` deploy ships the whole `src/`, so the new package reaches remote hosts.

## Next steps

1. Author reviews and commits R1a (nothing committed by Claude; push not approved).
2. **R1b** (`brokers`, `federate_launching`, `catalog_prep`, `run_metrics`) per the plan: decide the owner of shared state (`broker_processes`, `federate_processes`, `remote_executors`, `_pending_remote_federates`, `_spawn_keys`, `_perf`, `metrics`, `_hierarchy_broker_config`); update monkeypatch targets in `tests/test_scenario_manager_remote.py`; `ScenarioManager.py` < ~700 lines; run `src/test_script.py`; update CLAUDE.md "Execution flow" point 1 to cite `src/core/orchestration/`.
3. Leftovers deliberately kept for R3: now-unused imports in `ScenarioManager.py` (`deque`, RL config dataclasses, maybe `timedelta`); `SyncPlanner(engine_of=None)` would crash in an RL-reset scenario if a future caller omits it (the manager always passes it).
4. Open from before (untouched): FMU vs `eplus_model` numeric comparison; `burn_in_days` default; KNOWN_ISSUES §5 stale; CLAUDE.md "~32 scenarios"; plans say 114 scenarios, corpus is 115; graphify graph of `docs/` stale; `docs/future_and_TODOs/remote_brokers_plan.md` cites old `ScenarioManager.py:NNNN` line numbers (broker code, fix in R1b).
5. Reference for R1b: same numbers as above (46/0/5, 511/5, golden identical incl. `GOLDEN_SLOW=1`). `sync_delay_probe` flips to UNEXPECTED-PASS only after S1. `sync_probe` is loaded only in cloud1's Redis; elsewhere run `catalog_loader.py` first.

## Uncommitted / in-flight state

Uncommitted: `src/core/ScenarioManager.py`, `src/core/orchestration/` (new), `tests/sm_harness.py`, `tests/test_scenario_manager_sync.py`, the docs and `scripts/scaling_study` files above, this file.
