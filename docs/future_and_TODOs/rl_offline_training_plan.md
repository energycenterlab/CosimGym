# RL offline / mixed training — reserved seams

Status: **not implemented, design open.** `run.mode: offline | mixed` parses (`RunConfig.mode`,
`experiment.offline`) but `ScenarioManager._setup_scenario` stops with `NotImplementedError` pointing
here. Known-issue entry: `docs/KNOWN_ISSUES.md` §10.

## Intent

Train an agent from recorded transitions *before* an online run or a test, without starting HELICS:
`offline` = offline phase only, `mixed` = offline phase, then the usual online training.
Open design questions: the datasource (a file/dataset, or a previous co-simulation used as a
datasource — see the comment that lived in `_offline_learning`), how the trained weights reach the
online agent (checkpoint file vs in-memory), and whether the offline phase runs in the manager
process or in a spawned process.

## Where the integration goes (verified 2026-12-02)

| Place | Today | What the feature changes |
|---|---|---|
| `ScenarioManager._setup_scenario` (`offline` / `mixed` branches) | call `_offline_learning()` → `NotImplementedError` | `mixed`: offline phase, then `_modify_config_for_online_training()` (already wired in that order) |
| `RLScenarioBuilder._offline_learning` (`rl_setup.py`) | raises `NotImplementedError` | instantiate the agent, run its offline loop on the datasource, save the checkpoint |
| `RLScenarioBuilder._modify_config_for_testing` (`rl_setup.py`, `has_online_training`) | `mode != 'offline'` ⇒ treated as "no online training" | an offline-trained agent tested alone takes the "only test" path: confirm it loads the offline checkpoint |
| `SyncPlanner` reset-tick check (`sync_planner.py`, `mode == 'offline'`) | skips reset alignment | correct for `offline`; `mixed` keeps the online alignment |
| `RL_Federate` run loop (`RL_Federate.py`, `mode != 'offline'`) | online loop only when not offline | `offline` never reaches a federate; revisit if the offline phase runs inside the RL federate |
| `ExperimentConfig.offline` (`config_dataclasses.py`) | free-form dict, unused | typed schema once the datasource is decided |
| RL agents (`models/model_catalog/RL_agents/`) | only `online_training_loop` / `testing_loop` | an offline loop on the agent base class |

## Done when

A scenario with `run.mode: offline` and one with `mixed` run in `tests/regression_suite.py`; the
`NotImplementedError` guard and its test (`tests/test_scenario_manager_r3.py::TestOfflineTrainingPlaceholder`)
are replaced; `rl.md` Known Limitations row removed; KNOWN_ISSUES §10 loses the `run.mode` mention.
