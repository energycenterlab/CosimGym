# Model reset & horizon restart — follow-ups

Context. Two independent concepts live in `BaseModel` / `BaseFMUModel`:

- **Model horizon restart** — a model with an intrinsic limit (`max_sim_time`: an
  EnergyPlus run period, a CSV covering one year) is restarted when it reaches it.
  Applies to any model, RL or not. An edge case: the normal answer is to pick models
  whose limit covers the scenario.
- **RL episode reset** — `full` / `rolling` / `none`, only in RL runs.

The mechanics of both are being redesigned (see `docs/KNOWN_ISSUES.md` §5;
user-facing page: `docs/user_guide/fmu_models.md` §4). This file keeps only the
deferred items that stay valid whatever the redesign decides. The earlier analysis of
restart-by-replay, run-period shifting and checkpoint slaves rested on a wrong premise
about EnergyPlus (an EnergyPlus FMU can start and restart at any date inside its maximum
time) and has been removed; the history is in
`docs/changes_reports/fmu_horizon_and_reset_changes.md`.

---

## 1. No horizon is ever inferred — it must be declared

A model with no `max_sim_time` in its catalog entry is treated as unbounded and is never
restarted; one that does have a limit then fails when stepped past it. Inferring a limit
means a model silently acquiring a limit nobody wrote down, so the explicit field plus a
warning from `fmu_catalog_register.py` when nothing is detected was preferred.

**Possible later:** at registration, if the entry declares no horizon but the FMU is
recognisably an EnergyPlus export, default it from the run period and log it.

## 2. The discontinuity at a restart is not signalled to the RL agent

A restart returns the model to its initial conditions, so the transition spanning it is
not a valid MDP transition. Nothing marks it. Rare when the horizon is long; every
episode when an episode is longer than the horizon.

**Possible later:** raise a discontinuity flag that reaches `RL_Federate` as
`truncated=True` (truncation, not termination), or restart only at an episode boundary,
or refuse such a configuration at parse time.

## 3. Horizon coherence across federates

Restart is currently per model: each model restarts from its own `max_sim_time`. A
schedule model and the building it feeds stay in phase only if they declare the same
horizon (or none); `BaseFederate._report_simulation_horizons` warns about a mismatch
inside one federate but not across federates. `sim_start_date` sets each model's origin (`BaseModel._origin_seconds`), but results are
not labelled with it, so a scenario calendar and a model's own calendar can differ in
labels only.

## 4. `parallel_execution` does not propagate resets to worker processes

`src/core/parallel_executor.py` has no reset path: workers rebuild their model shard from
config and step their own copies, so a reset in the main process never reaches them. RL is
already rejected together with `parallel_execution`, but a model's horizon restart is not
RL. Options: reject a horizon-declaring model with `parallel_execution`, or give the
executor a reset entry point that tells every worker to reset. `RL_Federate` has its own
run loop and does no horizon handling; same class of gap.

## 5. After a rolling reset one tick publishes the initial state

`BaseFederate._reset` (full and rolling) calls `_publish_init_state`, which sends
`init_state.outputs`. For a clock-driven model that is not the value at the restart instant:
a CSV reader publishes row 0 (or `starting_row`) instead of the row of the new position, an FMU
its default `TBuilding`. The correct value is published from the first step after the reset,
so the agent sees one wrong observation per reset. Possible fix: after `_reset`, let the model
fill `state.outputs` for the new `rel_ts` before the publish.

## 6. E+ FMU auto-discovery of the engine

`user_defined.fmu_engine: energyplus` is set by hand (`fmu_catalog_register.py --engine`). The
register script could read `generationTool` from `modelDescription.xml`
(`idf-to-fmu-export-prep-*` for EnergyPlus) and set it automatically.

---

## RL reset windows (S6b) — to verify on real plants (Known Issues §25)

The reset window is exact on the spring/probe models. Open checks, in order of risk:

1. **FMU / EnergyPlus plant with windows**: frozen ticks do not step, so `rel_ts` and `_fmi_start_time = offset + horizon_pos_s(rel_ts)` should stay consistent (regression suite: `bui0_setpoint_DQN/_rolling/_SAC` and `bui0_heatingpower_DQN` pass with windows on a trimmed episode count, 2026-12-04; a full-length run is still open). Run `bui0_heatingpower_DQN` / `cs_s5_fmu` and check the first stepped tick after a window.
2. **`InterfaceFederate`** inherits `run()` and therefore the windows; no test.
3. **Hard grant guard**: grant ≠ planned time now raises (before: one warning). Run the RL corpus (not only the 43 planned ones) and list the scenarios that fail.
4. **Plant faster than the agent**: the plant-row formula `(e·(L+W)+k)·Pa/P` in `rl.md` is unverified; a multi-rate probe with `P < Pa` would confirm it.
