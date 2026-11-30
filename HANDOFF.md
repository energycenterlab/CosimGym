# HANDOFF

State of the last session, for the next one. Rewritten every session — do not append.
Rules that govern this file live in `CLAUDE.md` → **Working Rules**. Read that first.

## Goal (session 2026-11-27/30, cloud container without HELICS/conda: planning only)

Plan, without touching `src/`, two pieces of work to be implemented in later sessions on `eclab-cloud1`:
1. modularize `ScenarioManager` without changing behavior, then
2. make co-simulation sequencing deterministic and physically correct (`same_step` = delay 0, `next_step` = exactly
   1 tick), with automatic cycle breaking, manual offsets for experts and `scheme: sequential | parallel`.

Input: the author's code-review artifact «Review CosimGym» (claude.ai, 2026-11-27, analysed `8d31c19`), discussed point
by point with the author. All design decisions are recorded in the two plans.

## Current progress

Branch **`ScenarioManager-refactoring`**, created from `origin/main@7143710` (includes the merged EnergyPlus model;
`src/core` and `src/utils` identical to `8d31c19`). Docs only, committed and pushed:

- `docs/changes_reports/scenario_manager_refactor_plan.md` — phases R0, R1a, R1b, R2, R3 (dead-code cleanup and
  optimizations D-1…D-6 / O-1…O-7, proposed with evidence: the author approves items at the start of R3).
- `docs/changes_reports/synchronization_semantics_plan.md` — phases S0–S10 with checklist and decisions. S10 (last of
  both plans): recreate and update the author's «Review CosimGym» artifact
  (`https://claude.ai/artifact/QZrzMW5kfyyHg68wCZo7cb`) in place, re-verified against the code.
- `docs/future_and_TODOs/synchronization_causality_plan.md` — rewritten as type-3 with only out-of-scope future work
  (iterative loops, event-driven, feedthrough metadata, RL phase metadata, planner UX). Its old content (F-05 fix,
  auto-relax) is superseded by the semantics plan.
- `docs/future_and_TODOs/algebraic_loop_federate_plan.md` — header and references updated.
- `docs/KNOWN_ISSUES.md` — new §16 (`next_step` delays two ticks on feedback edges), §17 (silent sync config
  errors); §4 extended (Adelaide dangling subscription target); §8 pointer updated.

Implementation order: **R0 (+S0) → R1a → R1b → S1 → … → S9 → S10**; R2 and R3 any time after R1b, before S10.
Author decisions taken after the first draft: no legacy flag for the old two-tick delay; `auto_offset` block removed
(`offset_step` moves to `synchronization`).
Each session reads both plans, ticks the checklist inside the plan and rewrites this file.

## What worked

- Static validation of the cycle-breaking heuristic on all 114 scenarios (YAML graphs + RL edges rebuilt like
  `_get_rl_pubsubs`): with the "RL federate first" rule it reproduces every hand-written `next_step` (table in the
  semantics plan). The script lived in the cloud scratchpad and is **not** in the repo; S2 re-creates it as a corpus
  unit test.

## What did not work / corrections (do not retry)

- A first validation pass ignored RL edges and concluded "RL edges are not in the dependency graph": **wrong**.
  `_create_RL_federation` adds `rl_federation` before `_setup_classic_scenario`, so they are in the graph.
- Without the "RL first" rule the heuristic breaks the action edge instead of the observation edge in 35/43 RL
  scenarios: keep the rule.

## Next steps

1. Author: review the two plans (no open decision left except the R3 item approvals).
2. First implementation session on `eclab-cloud1`: `git fetch origin && git checkout ScenarioManager-refactoring`,
   then R0 + S0.
3. Still open from the EnergyPlus-model session (not touched here): numerical FMU vs `eplus_model` comparison on BUI0
   with two identical scenarios (needs the FMU's `meteo_frassinetto_TMY.epw` in `resources/`); decide the
   `burn_in_days` default; exercise `skip_sizing`, PythonPlugin, `To:Variable`.
4. Older open items: KNOWN_ISSUES §5 still says the reset refactor is "nearly done" (its plan is DONE); `CLAUDE.md`
   says "~32 scenarios" in the suite (it has more); machine-specific `python:` paths in RUN_CLOUD scenarios;
   `/media/space` in `scripts/scaling_study/plot_*.py`.
5. graphify graph of `docs/` is stale (plans, KNOWN_ISSUES and EnergyPlus docs changed): rebuild only if the author asks.

## Uncommitted / in-flight state

None on `ScenarioManager-refactoring`. Nothing in `src/` or `tests/` was changed.
