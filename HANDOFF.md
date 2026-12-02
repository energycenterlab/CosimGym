# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-12-01/02, `eclab-cloud1`)

Phase **R2** of `docs/changes_reports/scenario_manager_refactor_plan.md`: fixes F-06, F-07, F-08, F-20..F-25. No S1, no R3.

## Current progress

Branch `ScenarioManager-refactoring`. R2 **implemented and verified, ticked in the plan (Esito in Italian), NOT committed**.

- pytest (`--ignore=tests/regression_suite.py`): 538 passed, 5 skipped (baseline 523 + 15 new).
- Regression suite: 46 passed / 0 FAILED / 3 xfail, run BEFORE moving pv_batt_DQN/SAC into COMBOS; those two re-run alone: PASS. Full suite NOT re-run with them in COMBOS (expect 48 / 0 / 3 xfail: sync_delay_probe, simple_test_rlagent, Adelaide_test).
- Golden `GOLDEN_SLOW=1` after the F-06 block change: 116 passed, `scenario_manager_golden.json` untouched.

### Hunk map for `git add -p` (one commit per fix)
- F-24, F-20, F-07, F-08, F-25 all touch `src/core/ScenarioManager.py` (metadata `with open`; `cleanup_duration` + guarded delete + key deletion; `sys.exit(128+signum)`; `main()` exit 1; `_override_keys`).
- F-23, F-06: `src/core/orchestration/brokers.py` (argv without `''`, `broker_logger` before try; zmq port blocks).
- F-21, F-22, F-25: `federate_launching.py` (stdio closed, `sys.executable`, spawn key no TTL). F-25: `catalog_prep.py` (no TTL, `override_keys`).
- Docs: `developer_guide.md` §9 (Redis key lifecycle, new), `KNOWN_ISSUES.md` (§2 deleted; §18, §19 added), `federation.md` (zmq port block), plan.

### `tests/` diff
- NEW `tests/test_scenario_manager_r2.py` (15 tests, all fail on HEAD).
- `tests/regression_suite.py`: `KNOWN_FAIL` lost pv_batt_DQN/SAC; both added to `COMBOS` ("2 zmq brokers + RL DQN/SAC").
- **Three existing assertions changed (user-approved)** in `tests/test_scenario_manager_r1b_freeze.py`: F-22 `cmd[0] == sys.executable`; F-23 no-address argv has no `''` (test renamed); F-23 external-host test now `cmd[-2:] == ['--name=f1.broker','--local_interface=0.0.0.0']` (renamed).

- **F-06 deviation**: plan's "keep sockets open until spawn" not done; blocks not probed against foreign processes (KNOWN_ISSUES §20).
- Walkthrough says cores at `broker_port+10+n`, measured `+5`: added a note, not verified further.

## What worked
- Measuring with `ss` + a spaced-port experiment showed a zmq broker owns `[P, P+4+n]`; `port+1` alone was insufficient (pv_batt still failed).

## What did not work
- Pair-only `port+1` reservation (the first F-06 attempt): preflight passed but `pv_batt_*` still failed with a zmq pull-socket bind error; core ports sit above the pair.
- Running from `src/` breaks federates (relative `mappings.yaml`); run from repo root with `PYTHONPATH=src`.

## Gaps / notes
- **F-08 gap**: `start_scenario` swallows all exceptions, so failed runs still exit 0 (KNOWN_ISSUES §18); not fixed (out of scope).
- `verify_distributed_demo.py` calls `run_scenario` without try/except: a `SystemExit(1)` now propagates.
- Pre-F-25 leftover Redis keys had a 1 h TTL and have expired (scan returned 0). The purge command in developer_guide §9 was not dry-run.
- graphify not rebuilt (docs changed: developer_guide, KNOWN_ISSUES, federation.md).

## Next steps
1. Author reviews and commits per fix (nothing committed by Claude).
2. Optionally re-run the full suite (expect 48 / 0 / 3 xfail).
3. Then R3 / S1 per the plan.
