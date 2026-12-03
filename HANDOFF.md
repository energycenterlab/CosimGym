# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-12-03, `eclab-cloud1`)

Phase **S6** of `docs/changes_reports/synchronization_semantics_plan.md`: `RL_Federate` aligned to the new sync semantics. Only S6.

## Current progress

Branch `ScenarioManager-refactoring` (HEAD `edd29ba` = S5). S6 **implemented, NOT committed** (the author commits). Plan: S6 ticked with Esito (Italian); new phase **S6b** added (not started). Code graph rebuilt after the last edits.
- Full pytest (`GOLDEN_SLOW=1`, final tree): **820 passed, 2 skipped** (S5 baseline 765 + 55 new).
- **Regression suite NOT run** (needs the author's go-ahead). `bui0_heatingpower_DQN` — the only scenario whose runtime wiring changed — has not been run end-to-end after the `RL_Federate` edits; pytest covers the planner only. Run at least the RL entries before committing/merging.
- Runtime check done only on `smoke_rl_dqn` (one run, HEAD vs tree identical).

### Done
- `config_dataclasses.py`: `EnvironmentConfig.exchange: Literal['auto','manual'] = 'auto'`.
- `sync_planner.py`: `_enforce_rl_exchange` (auto: rewrites only arcs next to the agent — action→`same_step`, response obs→`next_step`; origin `rl_enforced`), `_validate_rl_latency` (0-1 BFS; every *response* obs must have d = 1, else `ValueError` with path; slow response producer = error; *context* obs as declared), `rl-entry` head in `_cycle_order`, `rl` block in `execution_plan.json` (`exchange`, per obs `kind`/`action_latency`), new text for RL under `parallel` (still refused).
- `RL_Federate.py`: `_inputs_to_observations` without `use_staged_next_step`. `BaseFederate.py`: dead `staged_value` removed.
- Docs: `rl.md` (new `exchange` section + limitation row), `rl_integration.md` (timing section), `synchronization.md` (`rl_enforced`), `KNOWN_ISSUES.md` §22 reworded, §23 (intrinsic delays), §24 (first transition of every episode), `docs/changes_reports/synchronization_semantics_changes.md` (S6 section), type-3: `docs/future_and_TODOs/rl_parallel_hybrid_plan.md`, `rl_delayed_mdp_followups.md`, `rl_episode_boundary_plan.md` (evidence included).
- Corpus of 43 RL scenarios planned on HEAD vs tree: only `bui0_heatingpower_DQN` changes. **`HeatingLoadTarget` went from `same_step` to `next_step`** (producer `building_federate`, a *response* observation): this changes what that MDP observes; the author was told in chat.
- Perf (no tracemalloc, alternating HEAD/tree, planner n=3000): RL-free 0.11–0.15 s both, 179 MB (no regression). With one RL node: HEAD 0.11–0.13 s vs tree 0.22–0.33 s (reachability BFS; still sub-second). Script: scratchpad `perf_s6.py`.

### `tests/` diff
- NEW `tests/test_sync_planner_s6.py` (55 tests).
- `tests/test_sync_planner_s2.py` (**approved by the author**): `test_corpus_auto_break_matches_handwritten_next_step` counts origins `auto_break` + `rl_enforced`; `test_rl_agent_goes_first_so_observations_are_broken` now expects `broken == []` and `('next_step','rl_enforced')` on `agent.obs`; new helper `sub_origin`. No assertion weakened otherwise.
- `tests/scenario_manager_golden.json` (**approved**): only the `bui0_heatingpower_DQN` entry, 4 lines added / 4 removed.

### Hunk map for `git add -p`
- `src/core/orchestration/sync_planner.py`: `__init__` (`_rl_entries`, `_rl_report`); `_scenario_setup_timing_vars` sequential branch; `_rl_nodes`/`_exchange`/`_enforce_rl_exchange`/`_validate_rl_latency`; `_cycle_order` `rl-entry`; `_plan_parallel` reason text; `_build_execution_plan` `rl` block.
- `src/utils/config_dataclasses.py`: 1 field. `src/core/RL_Federate.py`: `_inputs_to_observations` + call in `step`. `src/core/BaseFederate.py`: `_receive_inputs` (`staged_value`).
- Tests as above; docs as listed above.

## What worked
- Planner-side enforcement + validator (corpus-checked) instead of runtime staging.
- Red-first tests with the `sm_harness` synthetic RL (`federate_extra={'agent': {'type': 'rl'}}`).

## What did not work / notes
- Dump script running the real `_setup_scenario` created 43 placeholder dirs `results|logs/<scenario>/xxxxxxxxxxxxxxx` (deleted). Override `m._setup_classic_scenario = m._scenario_setup_timing_vars` instead.
- 43 S2 test failures after the first full pytest: only the origin label (`rl_enforced` vs `auto_break`); fixed by updating assertions with approval.
- Do not read `after_k` of the agent against the spring row k: the storage files are offset by one row (spring `force[k-1] == 7.5*a_k` for 39/39 rows). A naive post-check reports a false d = 2.
- Never run the regression suite and pytest together (`_regr_*.yaml`).
- Leftover run dirs `results/smoke_rl_dqn/20261203_121210` and `logs/...` (gitignored): kept as evidence for S6b; delete when no longer needed.

## Open / next steps
1. Author: review and commit S6. Decide on running the regression suite (RL entries at least) before merge.
2. **S6b** (next, own session): probe-first fix of the first transition of each episode — `docs/future_and_TODOs/rl_episode_boundary_plan.md`, KNOWN_ISSUES §24. Not done in S6 and promised-but-missing as a consequence: the `KNOWN_FAIL` for k = 0 and the RL regression scenario/combo in `tests/regression_suite.py` (they need the probe).
3. Then S7. Follow-ups (type-3): RL hybrid parallel, delayed-MDP compensation.
4. Residual: graphify docs graph not updated (docs changed in S2–S6); KNOWN_ISSUES §17, §21.
