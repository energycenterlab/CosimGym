# ScenarioManager refactor — changes report (R3)

Pairs with `scenario_manager_refactor_plan.md`. Covers R1a–R3.

## What moved where (R1a/R1b — pure refactor, golden unchanged)

`ScenarioManager` (`src/core/ScenarioManager.py`) is now the orchestrator/facade; the rest lives in `src/core/orchestration/`:
`sync_planner.py` (`SyncPlanner`: timing, offsets, causality; gets `engine_of` injected because it needs the catalog in Redis),
`rl_setup.py` (`RLScenarioBuilder`), `brokers.py` (`BrokerSupervisor`), `federate_launching.py` (`FederateLauncher`),
`catalog_prep.py` (`CatalogPrep`, built per call), `run_metrics.py` (`RunMetrics`). Shared state: the manager keeps the
config/Redis/clock and exposes collaborator state through read-only properties (`self.brokers`, `self.launcher`,
`self.run_metrics`); collaborators receive only what they need (config, logger, redis client) rather than the manager.

## R2 problems worth remembering

F-06: reserving only `port+1` per zmq broker passed the preflight but `pv_batt_*` still failed (core ports sit above the pair; a zmq broker owns `[P, P+4+n]`), hence port blocks (KNOWN_ISSUES §20 for what is not probed). Three existing r1b assertions were changed with the author's approval (F-22, F-23 x2).

## R3

## Dead code removed (verified with code-review-graph `callers_of` = 0 before deleting)

| Item | What | Replaced by |
|---|---|---|
| D-3 | `ScenarioManager.stop_federation`, `debug_cleanup`, `stop_all_brokers`; `BrokerSupervisor.stop_all_brokers` | `__exit__` / `_emergency_cleanup` |
| D-4 | `ScenarioManager.get_running_processes` (and its call in `main()`) | `metrics['process_counts']` |
| D-1 | `_setup_multi_computer_scenario`, `MultiComputerConfig`, `ScenarioConfig.multi_computer[_config]`, the `multi_computer` branch (and TODO) in `BrokerSupervisor._normalize_broker_and_core_configs`, the `general.md` section | top-level `deployment` + per-federate `host:`. Remote *brokers* remain unimplemented (tracked in `remote_brokers_plan.md`). A leftover `multi_computer:` key in an old YAML is silently ignored (`extra='ignore'`, no validator — author's decision). |
| D-5 | commented-out code and obsolete TODOs in `ScenarioManager.py` | — |

## Behavior changes (approved)

- **§18**: `start_scenario()` returns its success flag; `main()` logs the summary through the logger (the error message is logged and still printed: the R2 F-08 test asserts it on stdout) and calls `sys.exit(1)` when the run failed. `_emergency_cleanup` prints are kept (the regression suite greps stdout for "completed successfully"). Side effect: `verify_distributed_demo.py` calls `run_scenario` without try/except, so a failed run now raises `SystemExit(1)` there.
- **D-2**: `run.mode: offline | mixed` now stops setup with `NotImplementedError` (pointer to `docs/future_and_TODOs/rl_offline_training_plan.md`), instead of silently running a no-op (`mixed` also called `self._offline_learning` without parentheses, F-09). The schema `Literal` is kept; one pointer comment sits at each insertion point.

## Optimizations

- **O-1/O-2**: `catalog_prep.static_model_doc(redis, model, cache)` reads `catalog:index` once and each model's doc once per setup call; used by `ScenarioManager._federate_engine` (cache lives as long as one `SyncPlanner`, created per `_sync_planner()` call) and `CatalogPrep._assert_catalog_ready` (override payloads cached too). No module-level cache. Redis `get_json` calls drop from 2 per federate to ≤ distinct models + 1 (test: 80 federates, 2 models → ≤ 3 calls).
- **O-4** (author: INFO = few lines, DEBUG = full detail, per-entity `log_level` already exists in the schema; the dump therefore sits at DEBUG, no file added; the exact placement of messages is left for a later logging review) (first half only: the plan's second half, the duplicated Redis-connection logic, was outside the approved scope): the `pp.pformat(config)` dump is only built when DEBUG is enabled (it moved from INFO to DEBUG). The results folder does **not** store the config (only `metadata.json`), so the full config is no longer in the default logs; nothing was added.
- **O-3 rejected**: one `set_json` per `base_csv_reader` instance is the only per-instance write left and `RedisClient` has no pipeline; gain negligible.
- **O-6 rejected**: `_monitor_processes` untouched; quadratic polling measured and recorded in `docs/future_and_TODOs/process_monitor_scale_followups.md`.
- O-5 belongs to S1/S2; O-7 was done in R1b.

## Measurements (N30000 = `cs_s1_models_N30000.yaml`, setup only, no simulation, FakeRedis; HEAD via `git archive`)

| | HEAD | R3 |
|---|---|---|
| `get_json` calls | 0 | 0 |
| timing setup / upload config | 0.52 s / 0.28 s | 0.51 s / 0.28 s |
| peak RSS | 1373 MB | 1373 MB |

Neutral here: N30000 is 7 federates × 30000 instances, so `engine_of` is never called and the config dump is small.
The O-1/O-2 gain shows with many *federates* on an RL / energyplus path: the unit test (80 federates, 2 models)
goes from 160 `get_json` calls to ≤ 3. Wall time with a real Redis (network round-trips) was not measured.

## Problems hit in R3

- D-6 vs the R2 F-08 test: it asserts the constructor error on stdout, so `main()` keeps a `print` of the error next to the logger call (author's decision); the message appears twice on the console when the manager does not exist yet.
- `observed_models` exists only on the RL federate config, so the O-2 test uses stand-in federates.

## Alternatives rejected

- `extra='forbid'` or a validator on `ScenarioConfig` to reject `multi_computer` — would break old scenarios loudly; the author prefers migrating them.
- Removing offline/mixed entirely — kept as a planned feature.

## Tests

`tests/test_scenario_manager_r3.py` (new): every item above, each written first and failing on the pre-R3 HEAD.
