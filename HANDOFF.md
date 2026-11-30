# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-11-30, `eclab-cloud1`)

Implement ONLY phase **R0** of `docs/changes_reports/scenario_manager_refactor_plan.md` (characterization tests + golden of
the normalized config) and phase **S0** of `docs/changes_reports/synchronization_semantics_plan.md` (per-edge delay
measurement, in `KNOWN_FAIL`), without changing framework behavior in `src/`.

## Current progress

Branch `ScenarioManager-refactoring` (local tracking branch created from `origin/…`). Both phases done and ticked in the plans;
committed locally, **not pushed** (the author must approve the push).

- **S0** — results are written in the semantics plan (section S0, table). Summary: (a) same_step fwd 0 tick; (b) next_step
  fwd 1; (c) next_step backward **2** (confirms KNOWN_ISSUES §16, no contradiction); (d) multi-rate = zero-order hold
  (slow→fast same_step 0–14 s, next_step 1–15 s; fast→slow same 0, next 15 s); (e) equal manual offset: same_step costs
  **1 tick** (HELICS does not deliver the same-instant value), next_step 2 ticks — stable over 5 runs → matters for S5
  (`parallel`). `helicsInputLastUpdateTime` exists in pyhelics 3.6.1.
  - New: scenario `src/scenarios/sync_delay_probe.yaml`, model `sync_probe` (`src/models/model_catalog/physical_models/sync_probe.py`
    + `catalog.yaml` entry — the only additions under `src/`, purely additive; the shared Redis catalog was reloaded),
    `tests/test_sync_semantics.py` (table printer + `check_probe_results` + 3 synthetic unit tests),
    `tests/regression_suite.py`: `sync_delay_probe` in `KNOWN_FAIL` + `POST_CHECK` hook (exit code alone would pass).
    Verified: `run_scenario('sync_delay_probe')` → False with the §16 message (= xfail).
- **R0** — `tests/sm_harness.py` (FakeRedis from catalog.yaml, `make_manager`, `scenario()`), `test_scenario_manager_sync.py`
  (24), `_rl_setup.py` (18; simple_DQN_test, bui_hp_DQN, bui0_setpoint_DQN), `_brokers.py` (11, port probe patched),
  `_golden.py` + `scenario_manager_golden.json` (115 scenarios, 1.3 MB, no setup errors).
  `pytest tests -q --ignore=tests/regression_suite.py` → 511 passed, 5 skipped, ~7 min (the unit suite was already slow).
- Docs: plans ticked, KNOWN_ISSUES §16 now "measured", `docs/developer_guide.md` §5 has the golden/probe commands.

## What worked

- Golden by calling the real `_setup_scenario` with `_setup_classic_scenario` monkeypatched to `_scenario_setup_timing_vars`
  and a fake Redis (needed by `_federate_engine` in RL scenarios). Targets > 2000 chars stored as len + sha256.

## What did not work / gotchas (do not retry)

- First golden stored full target lists: 43 MB and 208 s. The 3 scenarios `cs_s1_models_N10000/N30000/N30000_distributed`
  (14–42 MB YAML) take ~3 min to parse → skipped unless `GOLDEN_SLOW=1`. **Run them with `GOLDEN_SLOW=1` before merging R1/R2/R3.**
- A fake port probe that ignores `exclude_ports` makes broker tests lie (explicit port reused); the shipped one honors it.
- Broker `federates` mismatch is rejected by the Pydantic validator at parse time; the manager's own check is only a 2nd line.
- Need `export PATH=/opt/conda/envs/cosim_gym/bin:$PATH` (helics_broker) and EnergyPlus 23.1.0 on PATH for FMU scenarios.

- `sync_probe` is in the catalog file but only the shared Redis on cloud1 has it loaded: on another machine run
  `catalog_loader.py` first. The suite's xfail for `sync_delay_probe` does not check *why* it failed (any failure = xfail);
  the real signal is the UNEXPECTED-PASS expected after S1.

## Next steps

1. **R1 reference (run 2026-11-30 on HEAD f6a752a, EnergyPlus 23.1.0 on PATH):** full `tests/regression_suite.py` →
   **46 passed, 0 FAILED, 5 xfail** (xfail = pv_batt_DQN, pv_batt_SAC, simple_test_rlagent, Adelaide_test, sync_delay_probe).
   Any change in R1+ must keep exactly this; `sync_delay_probe` flipping to UNEXPECTED-PASS is expected only after S1.
2. Author commits/pushes `ScenarioManager-refactoring` themselves (push not approved to Claude).
3. Next phase: **R1a** (`sync_planner` + `rl_setup` in `src/core/orchestration/`), tests of R0 only change imports; golden must stay identical
   (also with `GOLDEN_SLOW=1`).
4. Open from before (untouched): FMU vs `eplus_model` numeric comparison; `burn_in_days` default; KNOWN_ISSUES §5 stale;
   CLAUDE.md "~32 scenarios"; plans say 114 scenarios, corpus is now 115 (probe added); graphify graph of `docs/` stale.

## Uncommitted / in-flight state

None after the R0+S0 commit. `results/` and `logs/` are git-ignored (probe runs left there).
