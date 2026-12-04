# Synchronization & Causality

CosimGym provides two independent synchronization mechanisms that together ensure federates exchange data in the correct order at every simulation step and start from a consistent state.

---

## The problem: ordering in a co-simulation

When multiple federates advance time simultaneously, the HELICS broker grants them time as soon as they request it. Without explicit ordering, a federate could step and call its model with stale or empty inputs because its upstream neighbor hasn't published yet. Two problems can arise:

1. **Sequential data chain** — A feeds B feeds C. If all three request time at once, B may step before A publishes.
2. **Algebraic loop** — A subscribes to B and B subscribes to A. Both need each other's output at the same logical step: an unresolvable circular dependency.

These two problems require different solutions.

---

## Mechanism 1 — Automatic time-offset sequencing (`auto_offset`)

This is the primary mechanism for correct ordering. It runs **before any federate process is spawned**, as part of `ScenarioManager._scenario_setup_timing_vars()`.

### How it works

**Step 1 — Build the dependency graph**

`_build_federate_dependency_graph()` reads every federate's `subscribes` list and constructs a directed graph where an edge `A → B` means "B subscribes to A's output". Before this, every subscription's causality is resolved once (explicit `causality` > `synchronization.default_subscription_causality` > `same_step`) and written back into the config (`causality`, plus `causality_origin: declared|default`). The `same_step` arcs form the ordering constraints; each `next_step` arc then adds one more constraint (see *Handling feedback loops*).

Two checks run here and raise a `ValueError` at launch (a silent fallback would hide the link from every later check):

- **Every subscription target must resolve to exactly one federate.** A target such as `building_fmu.0/Indoor Temp.` when no federate is named `building_fmu` (targets are `<federate_name>.<instance>/<key>`), or a federate name shared by several federations (publication keys are global, so rename one), is reported with the consumer, the subscription key and the reason (`no federate with that name` / `ambiguous`). Every offending target is listed in one message.
- **Every `real_period` must be a multiple of the smallest one** in the scenario (e.g. 60 s and 900 s are fine, 400 s and 900 s are not): each federate must take a whole number of ticks per step. The error lists the federates that are not.

**Step 2 — Detect Strongly Connected Components (Tarjan's algorithm)**

`_compute_sccs()` finds groups of federates with mutual `same_step` dependencies. A group of more than one node is an algebraic loop that cannot be resolved by offsets. What happens next is set by `synchronization.cycles` (see *Handling feedback loops*): `auto_break` (default) turns the arcs that close the loop into `next_step`, `error` raises a `RuntimeError` at launch describing the cycle.

**Step 3 — Topological sort**

Once cycles are confirmed absent, Kahn's algorithm assigns a **stage** to each federate (or SCC):

The stage is the longest path in the ordering graph. A `next_step` arc `p → c` whose producer already runs before the consumer (a path `p ⇝ c` exists) is **staged**; otherwise the consumer is ordered *before* the producer.

- Stage 0 — no upstream dependencies (sources: weather readers, CSV loaders)
- Stage 1 — depends on stage-0 output
- Stage 2 — depends on stage-1 output
- …

**Step 4 — Assign fractional HELICS time offsets**

```
time_offset = stage × offset_step     (default offset_step = 0.1)
```

Stage 0 → offset `0.0`, stage 1 → offset `0.1`, stage 2 → offset `0.2`, etc.

These values are written into each federate's `timing_configs.time_offset` (with `time_offset_source: auto|manual` and `stage`) before the config is serialized to Redis. HELICS then enforces them: a federate with offset `0.1` is only granted time `t=1.1` after the stage-0 federate has already been granted and completed `t=1.0`. This correct sequencing is maintained at **every tick** for the entire simulation, without any manual intervention.

One safety guard applies: if `offset_step × max_stage ≥ 1.0`, the offsets would span a full time tick (illegal in HELICS). The engine auto-clamps: `offset_step = 0.9 / max_stage`.

### YAML configuration

```yaml
synchronization:
  scheme: sequential                 # sequential (default, Gauss-Seidel) | parallel (Jacobi), see "Scheme: parallel"
  auto_offset:
    offset_step: 0.1           # fractional HELICS time units per dependency stage
  cycles: auto_break                 # auto_break (default): break same_step cycles, WARNING per arc | error: raise RuntimeError
```

The former keys `auto_offset.enabled` and `auto_offset.override_existing_offsets` no longer exist; old YAMLs that still carry them load, but the keys are ignored (remove them).

### Manual offsets (expert mode, "all or none")

Declare `timing_configs.time_offset` to choose the execution order yourself. The rule is applied per **connected group**: the federates linked by any subscription (`same_step` or `next_step`, inside or across federations, RL included).

| Group | Result |
|---|---|
| every federate declares `time_offset` | **manual**: offsets kept as written, `time_offset_source: manual`, validated (below) |
| none declares it | **automatic** (above) |
| only some declare it | one WARNING listing the federates; **all** offsets of the group are replaced by automatic ones (`time_offset_source: auto`) |
| a federate with no subscription link at all | judged alone: keeps its declared offset |

Validation of a manual group, per subscription:
- `same_step` needs the producer strictly first (`offset_producer < offset_consumer`). Otherwise the run stops with a `RuntimeError` listing every violating arc, even with `cycles: auto_break` (it is not a cycle you can break, it is a wrong order).
- `next_step` is valid at any offsets. At equal offsets HELICS already gives delay 1 and the arc is not staged.
- In a manual `same_step` cycle `cycles: auto_break` breaks the arcs that go against the offsets (`offset_producer >= offset_consumer`, `causality_origin: auto_break`), not the arc the heuristic would choose; `cycles: error` raises and suggests that arc.

See `src/scenarios/sync_manual_offsets_test.yaml`.

---

## Mechanism 2 — Startup input synchronization (`startup_sync`)

This is a one-shot check that runs inside each federate **once**, after the HELICS barrier. Its purpose is narrow: confirm that the federate's input buffer is populated and valid before the first `_step()` call.

It does **not** use time offsets, does not retry, and has no effect on the ordering of subsequent steps. Those are handled entirely by the offset mechanism above.

### Execution order at startup

```
helicsFederateEnterInitializingMode()  ← federate registered, nothing delivered yet
_publish_init_state()                  ← every federate pushes its declared init_state onto the bus
helicsFederateEnterExecutingMode()     ← HELICS barrier: published values are delivered to every peer
_enforce_startup_input_sync()          ← one-shot input validity check
                                          ↓
                                       while ts < stop_time:   ← normal simulation loop begins
```

Publishing **before** `EnterExecutingMode` is what makes the check viable: HELICS delivers values published in initializing mode at the barrier, whereas a value published after it only arrives with the next time grant (the check would read the `-1e49` sentinel). Both behaviours are pinned in `tests/test_startup_sync_s7.py`.

### What it checks

`_enforce_startup_input_sync()` calls `_receive_inputs(force_read_all=True)` — bypassing the HELICS `is_updated` flag, since at t=0 that flag may not be propagated yet — then runs two independent checks:

**Missing inputs** — are all required input variable names present in the input buffer?

"Required" is determined in priority order:
1. `startup_sync.required_inputs` explicit list (if set in YAML)
2. The keys declared in `model.state.inputs` (the model's own schema)
3. Fallback: names derived from subscription topic strings

**Invalid inputs** — for present inputs, are the values usable?

| Check | Config flag | What it catches |
|---|---|---|
| Updated flag | `require_updated_inputs: true` | HELICS never flagged the value as updated (stale default) |
| Finite numeric | `require_finite_numeric: true` | Value is `nan`, `inf`, or `-inf` |
| Sentinel value | `invalid_numeric_sentinels: [-1.0e49]` | Value matches a known HELICS uninitialized default |

### Policy enforcement

Each failure type has an independent policy:

- `"error"` (**default**) — raises `RuntimeError`, kills the federate process
- `"warn"` — logs a warning and continues into the simulation loop
- `"ignore"` — logs at INFO level and continues

Both policies default to `"error"`. Any other string is treated as `"error"`.

### YAML configuration

Scenario-level defaults apply to all federates that don't have their own `startup_sync` block:

```yaml
synchronization:
  default_startup_sync:
    enabled: true
    force_read_all_subscriptions: true
    require_updated_inputs: true
    require_finite_numeric: true
    invalid_numeric_sentinels: [-1.0e49]
    missing_inputs_policy: "error"   # "error" (default) | "warn" | "ignore"
    invalid_inputs_policy: "error"
```

Per-federate override (inside any `federate_configs` entry):

```yaml
federate_configs:
  my_federate:
    startup_sync:
      enabled: false    # disable entirely for this federate
```

A per-federate `startup_sync` block does **not** inherit the scenario default: keys it omits take the class defaults (`error`).

The RL agent federate (injected at runtime by `ScenarioManager`) receives a copy of `default_startup_sync` with `required_inputs` set to its full observation list, ensuring it never starts a training episode before all observation sources have published.

**RL actions are not startup requirements.** An input that is fed only by the RL agent (`rl_agent/<action>`) has no value before the agent's first step, so it is left out of the inferred required inputs of the controlled federate (its other inputs stay checked). An explicit `startup_sync.required_inputs` is used as written.

---

## Handling feedback loops: `causality`

A `causality` flag on a subscription controls whether its value is applied at the current tick or deferred one tick. This is the mechanism used to break algebraic loops.

```yaml
subscribes:
  - key: "SOC"
    type: "double"
    targets: ['battery_federate.0/SOC']
    causality: "next_step"   # value received at tick t is applied at tick t+1
```

| Value | Behaviour |
|---|---|
| `same_step` (default) | Delay 0: the producer is ordered before the consumer (offsets) and the consumer sees the value of the same tick |
| `next_step` | Delay exactly 1 tick; breaks cycles |

Each `next_step` arc gets **one** delay mechanism, never both (the planner decides it, `subscription.staged`):

- **order** — the consumer runs before the producer in the tick, so HELICS itself delivers the previous tick's value;
- **staging** — the producer already runs before the consumer (forward arc): the federate holds the value one tick (`BaseFederate._apply_deferred_inputs`).

Equal offsets on a `next_step` arc are left to HELICS (natural delay 1, no staging). A planner WARNING is logged when manual offsets contradict a `same_step` arc, or when a staged producer is faster than its consumer (the consumer then sees its own tick's value). `default_subscription_causality` is honoured since S1.

A scenario with a `same_step` cycle — for example, a controller reading a model output and the model reading the controller action at the same tick — is handled by `synchronization.cycles`:

| Value | Behaviour |
|---|---|
| `auto_break` (default) | The planner picks the arcs to turn into `next_step` and logs one WARNING per arc (`cycle [...]: p->c (vars) treated as next_step (auto_break)`). The arc gets `causality_origin: auto_break`. (Arcs next to an RL federate are set by `reinforcement_learning_config.environment.exchange` and get `causality_origin: rl_enforced`, see [RL Configuration](rl.md#exchange).) |
| `error` | `RuntimeError` at launch naming the cycle and a suggested arc to mark `next_step`. |

Arcs you declared `next_step` yourself are never touched. The choice is a source/sink heuristic (Eades–Lin–Smyth): federates that mostly produce (sources, e.g. weather readers; RL federates always first) are placed first and the arc that goes *back* to them is the one delayed, so the rest of the loop keeps delay 0. Weight of an arc = number of subscribed variables; ties follow YAML order. The heuristic is not guaranteed minimal; to choose yourself, write `causality: "next_step"` on the arc you prefer. The legacy key `validate_causality_cycles` is ignored (removed in a later phase).

Every run writes the result to `execution_plan.json` / `execution_plan.md` next to `execution_metrics.json` (in the scenario log directory): stage and offset of every federate, the arcs that carry a delay (`next_step`, `auto_break`, `rl_enforced`, staged: causality, origin, mechanism) with the counts `arcs_total` / `arcs_same_step` (plain same_step arcs follow from stage/offset and are not listed, to keep the plan cheap at scale), and the broken cycles. The decision is also logged at DEBUG.

---

## Scheme: `parallel`

`synchronization.scheme: parallel` (Jacobi) drops the in-tick order: all federates run at the same HELICS time (every `time_offset` is 0) and **every** subscription becomes `next_step`. At equal time HELICS never delivers the value of the same instant, so each arc naturally has delay exactly 1 tick; nothing is staged by the federate (measured by the scenario `sync_parallel_probe`: 1 tick on every edge). The planner logs at INFO how many `same_step` arcs were converted (their `causality_origin` becomes `parallel`); cycles are not an issue (`cycles` is not used), and the execution plan only records the scheme and the counts `arcs_total` / `arcs_converted_same_step`.

Use it when feedback delay of one tick is acceptable and federates should step concurrently instead of one after the other. Multi-rate: a consumer sees the last value published before its tick (a faster producer: one producer tick old; a slower one: zero-order hold, 1..one slow period). Note this differs from `sequential` `next_step` on a forward arc fast→slow, where the federate stages one extra consumer tick.

Refused at launch (`ValueError` listing the federates): a declared `time_offset`, `flags.wait_for_current_time_update: true` (HELICS would deliver same-instant values, and several such federates deadlock), and `type: rl` federates (agent timing under `parallel` is not supported yet). Unresolved subscription targets and non-multiple `real_period` are errors as in `sequential`. Not to be confused with `parallel_execution` (parallel *model* execution inside a federate).

---

## Summary

| Problem | Solved by | Runs when |
|---|---|---|
| Sequential execution order each tick (or none: `scheme: parallel`) | `auto_offset` (HELICS fractional time offsets via topological sort) | Baked into config before launch; active every tick |
| Algebraic loops (A→B→A, same step) | `synchronization.cycles` (`auto_break` / `error`) or an explicit `causality: "next_step"` | Resolved at launch; result in `execution_plan.json` |
| Valid initial inputs before step 0 | `startup_sync` | Once per federate, before the simulation loop |
