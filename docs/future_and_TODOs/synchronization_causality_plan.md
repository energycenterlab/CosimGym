# Synchronization & Causality — future work

Status: type-3 (future/TODO). Rewritten 2026-11-30.

The bug fix and the generalized sequencing that this file used to describe (scenario default causality, cycle
auto-relaxation, per-edge delay, mesh support) are now an approved implementation plan:
**`docs/changes_reports/synchronization_semantics_plan.md`** (with `scenario_manager_refactor_plan.md` as its
prerequisite). The old overview of how synchronization works today was dropped here: it described `next_step` as a
one-tick delay, while the code actually gives two ticks on feedback edges (fixed in S1 of synchronization_semantics_plan.md). The current behavior
and its defects are described in the plan's «Contesto» section.

What stays here is everything deliberately **out of scope** for that plan.

---

## 1. Iterative coupling of algebraic loops (`synchronization.loops: iterate`)

Strong coupling inside same-step cycles via HELICS iterative time requests, instead of breaking them with a one-tick
delay. Design sketch: `algebraic_loop_federate_plan.md`.

Requirements found while planning (2026-11-30):

- Only the SCCs iterate; the rest of the scenario stays sequential. Proposed YAML:
  `synchronization: {loops: delay | iterate, iteration: {max_iterations, tolerance}}` (`delay` = today's
  `cycles: auto_break`). `FedTimingConfig.int_max_iterations` already exists and is unused.
- Every model inside an iterating loop must be able to **roll back** to the start of the step on each iteration:
  `BaseModel` needs `get_state()` / `set_state()` (today only `init_state` deep copies exist). FMUs need
  `canGetAndSetFMUstate="true"` in `modelDescription.xml`; EnergyPlus FMUs very likely do not support it (to verify).
  The planner must therefore know which models are iterable (catalog metadata) and refuse `iterate` otherwise.
- RL federates cannot iterate (an action is one decision per step).

## 2. Event-driven execution (`timing.mode: event`)

Federates woken by input updates instead of a fixed period (HELICS: request a far time and get granted early on input
change; `uninterruptible: false`). Prerequisite: `ts` and `date_time` must follow the granted time (S4 of the plan only added a one-off warning when
HELICS grants earlier than requested; a probe over six scenarios never saw an early grant), since they currently
assume a fixed step. Needs a definition of what `real_period`, storage rows and resets mean for an event federate.

## 3. Direct-feedthrough metadata in the catalog

Optional per-output flag in `catalog.yaml` (FMI concept): an output without direct feedthrough depends only on the
model state, so a cycle through it needs no delay at all if the model can publish it before reading inputs. Two uses:
(a) a more physical tie-breaker for the cycle-breaking heuristic (break at state outputs); (b) delay-free cycles with a
split step (`publish_state_outputs()` before `step()`), which changes the `BaseModel` contract.

## 4. RL observation phase metadata (`phase: pre_action | post_action`)

Advisory metadata on `ObservationSpec` so the intent of each observation is explicit: `pre_action` = part of `s_t`,
`post_action` = consequence of the action, part of `s_{t+1}` and of the reward. Storage already separates
`observations_before_action` / `observations_after_action` (`RL_Federate.update_storage`). Validation cross-check
idea: `post_action` observations should be on edges the planner orders after the agent. Revisit after S6 of the plan
(RL alignment) — it may become unnecessary.

## 5. Planner UX extras

- Dry-run command that prints the `execution_plan` without starting brokers or federates (needs no Redis/HELICS).
- Dashboard view of the `execution_plan` (stages per tick, edges with delay, broken cycles).
- Unsupported multi-rate case of the plan: a `next_step` edge that must use staging while the producer is faster than
  the consumer is refused at planning time (the right value is overwritten before it is read). Possible fix: a
  per-input history buffer fed by HELICS update times, or a message endpoint instead of a value input.
- Cost of `scheme: sequential` vs `parallel` on large graphs: S5 measured `benchmark_scale_local` (no difference within noise, ~29-32 s); a real scaling run with `scripts/scaling_study/` is still open.
