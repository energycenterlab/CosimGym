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

## S6b part A — planner reset window (2026-12-03, runtime NOT touched)

**What**: pure `reset_schedule` (exact `Fraction` arithmetic) + planner integration: derived per-federate `time_stop`, `end_time`/`duration_time` stretched by `(E−1)·W` agent periods, `schedule` block in `execution_plan.json['rl']`, `rl_config['reset_schedule']` per federate. New planner errors: `reset.period ≠ run.train.episode_length`; `L·Pa` not a multiple of a federate `real_period` (names the federate). Warning: `reset.force_defaults: true` (ignored by the exact window). One RL node only.

**Why**: a tick-count reset cannot give both an exact terminal state and an exact s_0 (one read per step feeds both), so each `reset()` gets a dedicated window of W agent periods, W·Pa = lcm(Pa, every real_period).

**Status**: RL scenarios are not verified runnable until session B (nothing was run; with no window in `BaseFederate`/`RL_Federate` the transitions are expected to desync). Do not commit A alone without a `KNOWN_ISSUES.md` entry; do not run the regression suite before B.

**Corpus (43 RL scenarios, all plan without error)**: end = old + windows·W·Pa + 1·Pa (the initial grant adds one agent period to every RL scenario, `reset: none` included; checked: simple_DQN_test +1001 = 1000·1+1, bui_hp_DQN +6060 = 100·60+60, bui0_setpoint_DQN +600 = 0+600). `reset: none`: no windows. `cs_s2_*`/`cs_s4*`: W=15, 100 windows, +90 000 s. `bui_hp_*`, `combo_parallel_rl_rollingreset`: W=1, +6 000 s. `cs_s5_fmu`: W=1, +60 600 s. `pv_batt_DQN/SAC`: W=1, +36 M / +3.6 M s (~0.1%) and the `force_defaults` warning (drop it from the YAMLs). `simple_*`, `smoke_rl_dqn`, `rl_boundary_probe`: W=1, +2…+1000 s. `bui0_setpoint_DQN_rolling`: W=1, +2400 s.

**Tests**: `tests/test_sync_planner_s6b.py` (9 scheduler tests). 48 existing tests failed (43 golden, 3 `end_time` assertions, scenario-set golden, one more); author approved the update. Golden `summarize` now records only a summary of `reset_schedule` (count, first/last window, totals) and 43 entries were regenerated; 3 `end=` values in `test_scenario_manager_rl_setup.py` updated.

**Problems hit**: the manager's `end_time` did not follow the planner's, so `ScenarioManager._scenario_setup_timing_vars` now copies `planner.end_time` (a non-planner file changed in a planner-only session). `InterfaceFederate` does not override `run()` (checked).

**Alternatives rejected**: full golden with every window (+52 000 lines, unreadable diff); leaving tests red until B.

## S6b part B — reset windows in the runtime (2026-12-03)

**What.** Every federate executes the planner's `rl_config['reset_schedule']` without reinterpreting it; the agent runs the windows itself.
- `src/core/reset_timeline.py` (new): `ResetTimeline(schedule).tick(ts)` → `(reset window index | None, frozen, to_test)`; `span(window)` = model steps until the next reset (or `time_stop`).
- `BaseFederate._tick_models` (used by `run()` when a schedule exists): assert the grant is the planned `ts·P + o`; switch `mode` to `test` on the tick after the window leading into test; reset the models (and `parallel_executor`) at the start of `from_tick`, before the step; a *frozen* tick does not step and publishes `init_state` (error if a published key has no non-None value there). `rel_ts` moves only in `BaseModel._step`, so frozen ticks consume no data rows and FMUs keep `_fmi_start_time = offset + horizon_pos_s(rel_ts)` consistent (read, not run with a real FMU). Rolling target = `(window+1)·rolling_window`, the counter continues into test. `_clear_deferred_inputs` is NOT called by `BaseFederate` (a value staged on the last frozen tick is the `init_state` the first stepped tick needs); it stays in `RL_Federate.reset_episode`. Without a schedule the legacy tick-count `_reset` still runs (pinned by `test_model_reset.py`). `request_time_advance(periods=1)`.
- `RL_Federate`: the agent counts its own steps per phase (`terminated` from `train|test.episode_length`; episode ids stay counter-based, grep found no `ts // L` left). First `reset()` = 1 period (window 0), later ones = `window_periods` in **one** `request_time`; `force_defaults` is now a no-op. Guards: step before reset / after `terminated` raises; reset mid-episode raises; reset right after a reset, or after the final episode (SB3 auto-reset), is a no-op without requesting time; grant ≠ planned raises.
- Planner: the agent gets `rl_config = {'reset_schedule': {'window_periods': W}}`; `rl_setup`: the agent federate is `uninterruptible` (needed so the single W-period request is granted exactly there; without it the multi-rate probe was granted early and the guard fired: "granted 8.1, planned 10.1"). This applies to every RL scenario.
- `rl_simple_DQN.testing_loop` now keeps `env.reset()`'s observation (approved).

**Evidence.** `rl_boundary_probe`: 28/28 transitions, plant `force` == agent action `a_k` (the brief said 7.5·a_k; 41 bins over [0,40] map index→same value, so force == a_k), `acceleration == a_k` in the next observation, `s_0` = reset state in every window incl. the train→test one. `rl_boundary_probe_multirate` (new, plant 1 s, ctx 3 s feeding `disturbance`, rolling window 3, W=3): 30/30. `smoke_rl_dqn`, `simple_SACsb3_test`, `simple_rllib_test` complete with exact episode lengths; the SB3/RLlib final-reset no-op fired. pytest 856 passed / 5 skipped (base 831).

**Assertions changed (approved):** golden (`rl_agent.rl_config` and the new multirate entry), `rl_config is None` on the agent in `test_scenario_manager_rl_setup.py`.

**Not verified.** Real FMU/EnergyPlus run with windows; `reset: none` + slow federates beyond the corpus plan; a past corpus run that now fails the hard grant guard (before: one warning, "before the requested"); `InterfaceFederate` has no `run()` override so it inherits the windows, untested.

## S6b part C — regression, backends, docs (2026-12-03)

**What.** `rl_boundary_probe` (`SCENARIOS`) and `rl_boundary_probe_multirate` (`COMBOS`: windows + multi-rate + exogenous feeder + rolling) with a post-check, `tests/test_rl_boundary_check.py::check_rl_boundary_results` (`POST_CHECK` is now `(module, function, kwargs)`). Per phase (train and test) it maps agent step k to the plant row at `t_k − Pa` and requires: `inputs.force == a_k`; every plant output == `after_k`; `before_k == after_{k-1}`, and `before` of an episode's first step == the reset state (this is §24); plant `disturbance` and the agent's ctx observation == the latest ctx value ≤ that time (the last transition of each episode included); with `ctx_period_s` the latest ctx row must be younger than one ctx period for both the plant and the agent, which catches a ctx federate that stopped early even when storage and agent agree (a value-only comparison cannot); every non-step plant row == `init_state` and exactly `W·Pa/P` of them between two episodes; with `ctx_rolling_s`, ctx `t_rel` restarts at `e·rolling_window` (the counter continues from train into test). 6 unit tests (green; first action lost; stale `before_0`; stale last context; wrong window length; ctx stopped early) prove it can fail; on the real multirate run it passes and fails with `ctx_rolling_s=0` (full-reset value) or 2.

**Why a new output.** With rolling, `t_sim` (absolute time) is identical to a full reset, so the probe could not tell them apart. `sync_probe` gets `t_rel = rel_ts·real_period` (catalog + `sync_probe.py`; `sync_delay_probe` untouched, it reads `t_sim`).

**Backends** (one at a time): `smoke_rl_dqn`, `simple_SACsb3_test`, `simple_rllib_test` complete (exit 0), agent logs show only the two legal no-ops (reset right after a reset; reset after the final episode — SB3/RLlib's automatic one) and no mid-episode reset; the raising guards (mid-episode reset, step after `terminated`, grant ≠ plan) are pinned by `tests/test_reset_runtime.py`, not by these runs (a guard that fires would fail the run, none did). The SAC run rewrites `checkpoints/best_sac_sb3_model.pth`: restored with `git checkout`.

**Docs.** KNOWN_ISSUES §24 deleted, §25 added (what is not verified). `rl.md` (reset window, derived `end_time`/`time_stop`, plant row ≠ agent step, errors, `force_defaults` no-op, L·Pa check also covers test), `rl_integration.md`. `rl_episode_boundary_plan.md` deleted (everything is here). `pv_batt_DQN/SAC`: `force_defaults: true` removed. No legacy `time_stop` in any RL YAML. Dashboard/analytics: episodes come from `episode_lengths` of the RL storage, nothing slices by row count (grepped `src/`; `scripts/` and `src/compare` have no RL storage readers).

**Kept (approved):** `rl_simple_DQN.testing_loop` keeps `env.reset()`'s observation.

**Not verified:** Known Issues §25, checks in `fmu_horizon_and_reset_followups.md`. **Regression suite:** see part D.


## S6b part D — first regression-suite run (2026-12-04)

First run: 44 PASS / 12 FAIL / 2 xfail. Nine of the 12 were environment, not code: six FMU scenarios timed out because `energyplus` 23.1.0 was not on `PATH`, and their orphaned `helics_broker` / `federate_launcher.py` processes (`killpg` does not reach them) made three later scenarios fail with "Unable to connect to broker". All nine pass on a clean rerun (`PATH=…/energyplus/23.1.0`, no orphans). Known Issues §26 tracks the leak.

The other three (`bui_hp_SAC`, `pv_batt_SAC`, `cs_s2_reset_rolling`) were real: SB3 fills a whole `train_freq` rollout, and `_shorten` cuts `total_steps` to ~40 against `train_frequency: 100`, so SB3 stepped the env past its last episode and the S6b guard raised. Real configs (288000 / 48000 steps) are exact multiples and were never hit.

**Fix:** `BestEpisodeCheckpointCallback` (`rl_simple_SACsb3.py`) stops `learn()` once `num_timesteps >= train.total_steps`, **but only mid-rollout**. SB3 calls `callback.on_step()` before `_store_transition` and breaks before `train()` on `False`, so stopping on a complete rollout (exact multiple) would drop the last transition and the last gradient steps. Test: `tests/test_sac_callback_schedule.py`.

**Rejected:** (a) shrink `train_frequency`/`prefill_steps` in `_shorten` only (real configs with a non-multiple would still crash); (c) reject at parse time (a legal SB3 config becomes an error).

**Result (2026-12-04):** clean full run with `energyplus` on `PATH` and no orphans: 56 PASS, 0 FAIL, 2 xfail (known). pytest alone (final tree): 865 passed / 5 skipped.


## S7 — strict startup sync (2026-12-04)

**What.** `StartupSyncConfig.missing_inputs_policy` / `invalid_inputs_policy` now default to `"error"` (`config_dataclasses.py`). `BaseFederate.run` enters initializing mode, publishes `init_state`, then enters executing mode (before: executing mode first). `_required_input_names` leaves out inputs fed only by `rl_agent/...` (`sub['targets']` is now kept by `_register_connections`; `RL_AGENT_PREFIX`). `rl_setup` builds the agent's `startup_sync` from a deep copy of the scenario `default_startup_sync` plus `required_inputs` (before: class defaults, so the scenario default was ignored). Tests: `tests/test_startup_sync_s7.py` (written red first).

**Why.** Premise of the plan (§1.12.7) measured, not assumed: two inproc HELICS federates both publishing 42.0 and force-reading the peer — published after `EnterExecutingMode` the reader gets `(updated=False, -1e49)`, published in initializing mode `(True, 42.0)`. With `error` and the old order nearly every scenario would have died at startup on a check that was only noise; the old logs already showed `invalid_sentinel` warnings on peer-fed inputs (`sync_delay_probe`, `cs_s0_baseline`, `bui0_*`). The one genuinely unfillable input is an RL action (the agent publishes nothing before its first step): confirmed by a single run of `rl_boundary_probe` under `error` (only `spring_federate.force` failed).

**Behaviour not changed.** The startup force-read still writes the sentinel into `self.inputs` of an RL-action input (as before); only the alarm is gone. The reset path (`_publish_init_state` in `reset`) is untouched. Scenarios with an explicit `default_startup_sync: warn` (46) keep `warn`; their removal is S8. A per-federate `startup_sync` block still does not inherit the scenario default (omitted keys → `error`).

**Alternatives rejected.** (A) the agent publishes an initial action (changes k=0 physics, needs a source value); disabling `startup_sync` on controlled federates (loses all checks there); inferring required inputs from subscriptions only (touches every scenario).

**Single runs under `error`** (one at a time, no orphans): `rl_boundary_probe`, `sync_delay_probe`, `sync_parallel_probe`, `simple_test` pass, their post-checks included.

**Regression suite under `error`** (2026-12-04, 54 PASS / 2 FAIL / 2 xfail on the first run; all FMU/EnergyPlus scenarios pass). The two failures were inputs really unavailable at startup, fixed in the YAML and rerun alone (PASS):
- `pv_batt_DQN`: an explicit `required_inputs` listed the RL action `Battery_power` (explicit lists are respected, the action filter only applies to implicit ones); removed from the list.
- `m5_bk4_demo_b_digital_twin`: `force`/`disturbance` come from real MQTT sensors through an `interface` federate, which has no initial value; `spring_federate` gets an explicit `warn` block. A configurable initial value in the interface federate is a possible follow-up (changes the interface API, out of S7).

Of the 55 suite scenarios (`SCENARIOS` + `COMBOS`, all in the golden), 38 run only with `error` and 17 carry at least one explicit `warn` (including `m5_bk4_demo_b_digital_twin` after the fix), so those 17 do not exercise the new default.

**Not verified.** Full suite rerun after the two YAML fixes: 56 PASS / 0 FAIL / 2 xfail, no orphans; golden regenerated with the slow entries too. Not verified: whether the plant's first-window ticks (force = sentinel) reach the stored episode data — believed erased by the window reset, not read through.
