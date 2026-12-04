"""Timing and synchronization planning: startup-sync defaults, causality cycle check, automatic
time offsets, per-federate timing and the RL reset ticks.

Extracted verbatim from ``ScenarioManager`` (refactor R1a, no behavior change). It receives what it uses
(``config``, ``logger``, run window, an ``engine_of`` lookup for the catalog) instead of the whole manager and
mutates the same ``ScenarioConfig`` it is given. Import direction is one-way: this module imports ``rl_setup``.
"""
import json
import logging
import math
from collections import deque
from datetime import timedelta
from fractions import Fraction
from math import gcd

from utils.config_dataclasses import StartupSyncConfig
from core.orchestration.rl_setup import RLScenarioBuilder


def reset_in_federate_ticks(values, agent_period, real_period, federate, rolling_window_unit=None):
    """Convert RL lengths from agent steps to the ticks of a federate with *real_period*.

    Raises ValueError naming the federate when a length is not a whole number of its steps,
    or when ``rolling_window`` is not a multiple of *rolling_window_unit* seconds (an
    EnergyPlus FMU can only be restarted at midnight, so its unit is one day).
    """
    out = {}
    for key, steps in values.items():
        seconds = steps * agent_period
        if seconds % real_period:
            raise ValueError(
                f"RL {key}={steps} agent steps ({seconds}s, agent period {agent_period}s) is not a whole "
                f"number of steps of federate '{federate}' (real_period={real_period}s): choose a {key} "
                f"whose duration is a multiple of {real_period}s."
            )
        if key == 'rolling_window' and rolling_window_unit and seconds % rolling_window_unit:
            raise ValueError(
                f"RL rolling_window={steps} agent steps ({seconds}s) must be a multiple of {rolling_window_unit}s "
                f"for federate '{federate}': its model is an EnergyPlus FMU, which can only restart at midnight."
            )
        out[key] = int(seconds // real_period)
    return out


def reset_schedule(agent, federates, phases, reset_mode='full'):
    """S6b: where the RL reset windows fall, per federate and in its own ticks (pure, exact ``Fraction`` arithmetic).

    ``agent`` = (real_period, offset); ``federates`` = {name: (real_period, offset, reachable_from_the_action)};
    ``phases`` = [(label, n_episodes, episode_length_in_agent_steps)] in run order (train, then test).

    The agent grants are g_p = p*Pa + oa (p >= 1). Episode e reads s_0 at its first grant and the terminal state at
    first + L; ``reset()`` then costs W agent periods (a *window*, (g_last, g_last + W*Pa]) with W*Pa = lcm of every
    real_period, so every federate has a whole number of ticks in it. Federate tick j happens at j*P + o. In a window:
    - an action-reachable federate freezes every tick (model not stepped, ``init_state`` published), also at start-up
      for the ticks before the first read (*window 0*);
    - any other federate freezes all but its last ``n0`` ticks, ``n0`` = its ticks before the first read; those step
      normally, so after a reset its model clock sits exactly where it sat at start-up. A frozen tick also publishes
      ``init_state`` (a federate slower than the window has no normal tick before the first read).
    Models reset at the start of ``from_tick``. Episodes are cut by ``reset.mode``: ``none`` has no window.
    Raises ValueError when an episode is not a whole number of ticks of some federate.
    """
    def lcm(values):
        den = 1
        for v in values:
            den = den * v.denominator // gcd(den, v.denominator)
        return Fraction(math.lcm(*(int(v * den) for v in values)), den)

    pa, oa = Fraction(agent[0]), Fraction(agent[1])
    feds = {n: (Fraction(p), Fraction(o), bool(r)) for n, (p, o, r) in federates.items()}
    windowed = reset_mode != 'none'
    if windowed:
        for n, (p, _, _) in feds.items():
            for label, _, length in phases:
                if (length * pa) % p:
                    raise ValueError(f"RL {label} episode_length={length} agent steps ({length * pa}s) is not a whole number of "
                                     f"ticks of federate '{n}' (real_period={p}s): the reset window must start and end on its tick "
                                     f"grid; choose an episode_length whose duration is a multiple of {p}s.")
    w = int(lcm([pa, *(p for p, _, _ in feds.values())]) / pa) if windowed else 0
    g = lambda p: p * pa + oa  # noqa: E731  (agent grant p)
    up_to = lambda p, o, t: max(0, (t - o) // p)  # noqa: E731  ticks j >= 1 with j*p + o <= t

    episodes, cur = [], 1
    for label, n, length in phases:
        for _ in range(n):
            episodes.append({'phase': label, 'length': length, 'first_grant': cur, 'last_grant': cur + length})
            cur += length + w
    last_grant = episodes[-1]['last_grant']
    first_read = g(1)
    out = {}
    for name, (p, o, reachable) in feds.items():
        n0 = int(up_to(p, o, first_read))
        windows = []
        for e in range(len(episodes) - 1) if windowed else ():
            t0, t1 = g(episodes[e]['last_grant']), g(episodes[e + 1]['first_grant'])
            a, b = int(up_to(p, o, t0)) + 1, int(up_to(p, o, t1))
            k = b - a + 1
            normal = 0 if reachable else n0
            if normal > k or (normal and (b - n0) * p != t1 - first_read):
                raise ValueError(f"RL reset window of federate '{name}' cannot replay its start-up ticks: its offset/real_period "
                                 f"put {n0} ticks before the first agent read but {k} in the window.")
            windows.append({'after_episode': e, 'next_phase': episodes[e + 1]['phase'], 'from_tick': a,
                            'frozen': k - normal, 'normal': normal, 'start': t0, 'end': t1})
        out[name] = {'startup_frozen': n0 if reachable else 0, 'startup_normal': 0 if reachable else n0,
                     'windows': windows, 'time_stop': int(up_to(p, o, g(last_grant)))}
    return {'window_periods': w, 'grants': last_grant, 'episodes': episodes, 'federates': out,
            'agent_time_stop': last_grant, 'duration': last_grant * pa}


def _jsonable(x):
    """Fractions -> float (times in seconds), recursively."""
    if isinstance(x, Fraction):
        return float(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _name(node):
    return f"{node[0]}.{node[1]}"


def write_execution_plan(plan, directory):
    """Write ``execution_plan.json`` and its readable twin ``execution_plan.md`` (a run output, not a repo doc)."""
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'execution_plan.json').write_text(json.dumps(plan, indent=2))
    lines = [f"# Execution plan\n\nscheme `{plan['scheme']}`, cycles `{plan['cycles_policy']}`, "
             f"min real_period {plan['min_real_period']} s, offset_step {plan['offset_step']}\n",
             "## Stages (run order inside one tick)\n", "| stage | federate | real_period | time_period | offset | source |", "|---|---|---|---|---|---|"]
    for name, f in sorted(plan['federates'].items(), key=lambda kv: (kv[1]['stage'] or 0, kv[0])):
        lines.append(f"| {f['stage']} | {name} | {f['real_period']} | {f['time_period']} | {f['time_offset']} | {f['time_offset_source']} |")
    delayed = [a for a in plan['arcs'] if a['expected_delay']]
    if plan['scheme'] == 'parallel':
        lines += [f"\n## Arcs\n\nAll {plan['arcs_total']} arcs are next_step (delay 1 tick, delivered naturally by HELICS); "
                  f"{plan['arcs_converted_same_step']} of them were declared same_step.\n"]
        delayed = []
    else:
        lines += [f"\n## Arcs with delay ({len(delayed)} of {plan['arcs_total']}; {plan['arcs_same_step']} plain same_step arcs not listed)\n", "| producer -> consumer | variables | origin | mechanism |", "|---|---|---|---|"]
    lines += [f"| {a['producer']} -> {a['consumer']} | {', '.join(a['variables'])} | {a['causality_origin']} | {a['mechanism']} |"
              for a in delayed[:200]]
    if len(delayed) > 200:
        lines.append(f"\n... {len(delayed) - 200} more in execution_plan.json")
    lines.append(f"\n## Cycles broken ({len(plan['cycles'])})\n")
    for cyc in plan['cycles']:
        lines += [f"### {' -> '.join(cyc['members'])}\n", "| node | internal in | external in | out | delta |", "|---|---|---|---|---|"]
        lines += [f"| {r['node']} | {r['in_internal']} | {r['in_external']} | {r['out']} | {r['delta']} |" for r in cyc['table']]
        lines.append("\nchoices: " + ", ".join(f"{c['node']} ({c['reason']})" for c in cyc['choices']))
        lines += [f"- broken: {b['producer']} -> {b['consumer']} ({', '.join(b['variables'])})" for b in cyc['broken']]
        lines.append("")
    if plan['warnings']:
        lines += ["## Warnings\n"] + [f"- {w}" for w in plan['warnings']]
    (directory / 'execution_plan.md').write_text("\n".join(lines) + "\n")


class SyncPlanner:
    def __init__(self, config, logger, start_time, end_time, engine_of=None):
        self.config = config
        self.logger = logger
        self.start_time = start_time
        self.end_time = end_time
        self._engine_of = engine_of  # federate -> fmu_engine; needs the catalog in Redis, so injected by the manager
        self.duration_time = None
        self.min_real_period = None
        self.execution_plan = None
        self._cycle_weight = 'variables'  # 'arcs' only for tests: where counting variables or arcs diverges
        self._cycles = []  # one record per broken SCC, for the execution plan
        self._warnings = []
        self._converted = 0
        self._offset_step = None
        self._rl_entries = set()  # S6: plants that receive an action (cycles are broken behind them)
        self._rl_report = None  # S6: per RL observation kind/latency, for the execution plan
        self._reset_plan = None  # S6b: reset-window schedule (None without an RL run)
        self._manual = None  # nodes whose component declares every time_offset (S3); None = not classified yet

    def _warn(self, message):
        self.logger.warning(message)
        self._warnings.append(message)

    def rl_builder(self):
        return RLScenarioBuilder(self.config, self.logger, self._normalize_subscription_causality,
                                 self.start_time, self.end_time)

    def _get_total_scenario_duration(self):
        duration_time = (self.end_time - self.start_time).total_seconds()
        return duration_time

    def _iter_federates(self):
        for federation_name, federation_conf in self.config.federations.items():
            for federate_name, federate_conf in federation_conf.federate_configs.items():
                yield federation_name, federate_name, federate_conf

    def _apply_startup_sync_defaults(self):
        default_sync = self.config.synchronization.default_startup_sync if self.config.synchronization else StartupSyncConfig()
        for _, _, federate_conf in self._iter_federates():
            if federate_conf.startup_sync is not None:
                continue
            federate_conf.startup_sync = StartupSyncConfig(
                enabled=default_sync.enabled,
                force_read_all_subscriptions=default_sync.force_read_all_subscriptions,
                require_updated_inputs=default_sync.require_updated_inputs,
                require_finite_numeric=default_sync.require_finite_numeric,
                invalid_numeric_sentinels=list(default_sync.invalid_numeric_sentinels) if default_sync.invalid_numeric_sentinels else None,
                missing_inputs_policy=default_sync.missing_inputs_policy,
                invalid_inputs_policy=default_sync.invalid_inputs_policy,
                required_inputs=list(default_sync.required_inputs) if default_sync.required_inputs else None,
            )

    def _flatten_targets(self, targets):
        if targets is None:
            return []
        if isinstance(targets, list):
            return [t for t in targets if t]
        if isinstance(targets, dict):
            flat = []
            for _, value in targets.items():
                if isinstance(value, list):
                    flat.extend([t for t in value if t])
                elif value:
                    flat.append(value)
            return flat
        return [targets]

    def _resolve_target_federate_node(self, current_federation_name, target, nodes, name_lookup):
        if not target:
            return None
        endpoint = str(target).split('/')[0]
        parts = endpoint.split('.')

        # Explicit federation-qualified target: federation.federate.instance
        if len(parts) >= 3 and parts[0] in self.config.federations:
            candidate = (parts[0], parts[1])
            if candidate in nodes:
                return candidate

        # Same-federation form: federate.instance
        if len(parts) >= 2:
            local_candidate = (current_federation_name, parts[0])
            if local_candidate in nodes:
                return local_candidate

            # Fallback: unique federate name across all federations
            matches = name_lookup.get(parts[0], [])
            if len(matches) == 1:
                return matches[0]

        # Cross-federation short form: federate
        if len(parts) == 1:
            matches = name_lookup.get(parts[0], [])
            if len(matches) == 1:
                return matches[0]

        return None

    def _normalize_subscription_causality(self, raw_value):
        default_causality = (
            self.config.synchronization.default_subscription_causality
            if self.config.synchronization
            else "same_step"
        )
        causality = (raw_value or default_causality or "same_step").lower()
        if causality not in {"same_step", "next_step"}:
            self.logger.warning(
                f"Unknown subscription causality '{raw_value}'. Falling back to '{default_causality}'."
            )
            causality = default_causality.lower()
            if causality not in {"same_step", "next_step"}:
                causality = "same_step"
        return causality

    def _federate_nodes(self):
        nodes = {
            (federation_name, federate_name)
            for federation_name, federation_conf in self.config.federations.items()
            for federate_name in federation_conf.federate_configs.keys()
        }
        name_lookup = {}
        for node in nodes:
            name_lookup.setdefault(node[1], []).append(node)
        return nodes, name_lookup

    @staticmethod
    def _why_unresolved(target, name_lookup):
        matches = name_lookup.get(str(target).split('/')[0].split('.')[0], [])
        if len(matches) > 1:
            return "ambiguous: federates " + ", ".join(f"{f}.{n}" for f, n in sorted(matches)) + "; publication keys are global, so federate names must be unique across federations: rename one"
        return "no federate with that name"

    def _subscription_arcs(self, nodes, name_lookup):
        """Yield (sub, producer, consumer, causality) per resolvable target, in YAML order (deterministic).

        Raises ValueError (after the last arc) listing every target that resolves to no federate or to several."""
        unresolved = []
        for federation_name, federation_conf in self.config.federations.items():
            for federate_name, federate_conf in federation_conf.federate_configs.items():
                consumer = (federation_name, federate_name)
                for sub in federate_conf.connections.subscribes:
                    causality = self._normalize_subscription_causality(getattr(sub, "causality", None))
                    for target in self._flatten_targets(sub.targets):
                        producer = self._resolve_target_federate_node(federation_name, target, nodes, name_lookup)
                        if producer is None:
                            unresolved.append((consumer, sub.key, target))
                        elif producer != consumer:
                            yield sub, producer, consumer, causality
        if unresolved:  # raised once the whole YAML was walked, so every bad target is listed
            lines = [f"  - {c[0]}.{c[1]}: subscription '{key}' -> '{t}' ({self._why_unresolved(t, name_lookup)})"
                     for c, key, t in unresolved]
            raise ValueError("Subscription targets that do not resolve to a federate (targets are "
                             "'<federate_name>.<instance>/<key>'):\n" + "\n".join(lines))

    def _build_federate_dependency_graph(self, include_next_step=True, arcs=None):
        nodes, name_lookup = self._federate_nodes()
        adjacency = {node: set() for node in nodes}
        indegree = {node: 0 for node in nodes}
        edge_causality = {}
        for _, producer, consumer, causality in (arcs if arcs is not None else self._subscription_arcs(nodes, name_lookup)):
            if causality == "next_step" and not include_next_step:
                continue
            edge_causality.setdefault((producer, consumer), set()).add(causality)
            if consumer not in adjacency[producer]:
                adjacency[producer].add(consumer)
                indegree[consumer] += 1

        return nodes, adjacency, indegree, edge_causality

    def _resolve_causalities(self):
        """Step 1: every subscription gets its concrete causality once (explicit > scenario default > same_step)."""
        for _, _, federate_conf in self._iter_federates():
            for sub in federate_conf.connections.subscribes:
                sub.causality_origin = 'default' if sub.causality is None else 'declared'
                sub.causality = self._normalize_subscription_causality(sub.causality)

    @staticmethod
    def _reaches(adjacency, start, goal):
        seen, stack = {start}, [start]
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            for nxt in adjacency[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    def _order_graph(self, arcs, adjacency):
        """Step 4: G' = the same_step arcs plus, per next_step arc p->c, the arc that gives it delay 1.

        If p already runs before c (a path p~>c exists) HELICS would deliver the value of tick k, so that arc is
        staged by the federate (p->c added: the order stays). Otherwise c runs first (c->p added): HELICS itself
        delivers the value of tick k-1. Adding c->p cannot close a cycle because no path p~>c exists.
        """
        order = {n: set(out) for n, out in adjacency.items()}
        seen = set()
        for _, p, c, causality in arcs:
            if causality != "next_step" or (p, c) in seen:
                continue
            seen.add((p, c))
            if self._reaches(order, p, c):
                order[p].add(c)
            else:
                order[c].add(p)
        return order

    def _classify_components(self, arcs):
        """S3, all or none: a weakly connected component (all arcs, any federation) whose federates ALL declare
        ``time_offset`` is manual (offsets kept and validated); a partly declared one gets a WARNING and automatic
        offsets for every member. Cached; returns the set of manual nodes."""
        if self._manual is not None:
            return self._manual
        explicit = {(fn, n): f.timing_configs.time_offset_explicit for fn, n, f in self._iter_federates()}
        parent = {n: n for n in explicit}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for _, p, c, _ in arcs:
            parent[find(p)] = find(c)
        groups = {}
        for node in explicit:  # YAML order
            groups.setdefault(find(node), []).append(node)
        self._manual = set()
        for members in groups.values():
            declared = [m for m in members if explicit[m]]
            if len(declared) == len(members):
                self._manual.update(members)
            elif declared:
                self._warn(
                    f"time_offset is declared by {[m[1] for m in declared]} but not by "
                    f"{[m[1] for m in members if not explicit[m]]}, which are connected: manual offsets need all or "
                    f"none in a connected group, so automatic offsets are used for the whole group.")
        return self._manual

    def _assign_mechanisms(self, arcs):
        """Step 6: derive staged/not-staged per subscription from the final offsets (auto or manual alike).
        A same_step arc whose producer does not run strictly first is an error (manual offsets) or a planner bug."""
        timing = {(fn, n): f.timing_configs for fn, n, f in self._iter_federates()}
        warned, violations = set(), []
        for sub, p, c, causality in arcs:
            off_p, off_c = timing[p].time_offset or 0.0, timing[c].time_offset or 0.0
            if causality == "same_step":
                if off_p >= off_c and (p, c) not in warned:
                    warned.add((p, c))
                    violations.append(f"{p[1]}->{c[1]} ({sub.key}): {off_p} >= {off_c}")
                continue
            if off_p < off_c:  # producer runs first: HELICS gives tick k, the federate must hold it one tick
                sub.staged = True
                if timing[p].real_period < timing[c].real_period and (p, c, 'f') not in warned:
                    warned.add((p, c, 'f'))
                    self._warn(
                        f"next_step subscription {p[1]}->{c[1]} is staged but {p[1]} is faster "
                        f"(real_period {timing[p].real_period}s < {timing[c].real_period}s): "
                        f"{c[1]} sees the value of its own tick, not the last one before it.")
        if violations:
            raise RuntimeError(
                "same_step subscriptions need the producer to run strictly before the consumer, but the offsets "
                f"say otherwise (producer->consumer: offsets): {'; '.join(violations)}. Fix the time_offset values, "
                "mark the subscription next_step, or drop time_offset from the whole connected group to get automatic offsets.")

    def _plan_parallel(self):
        """S5, scheme parallel (Jacobi): every arc is next_step, every offset 0, nothing staged. At equal time HELICS
        never delivers the value of the same instant, so each arc naturally has delay 1. Skips cycles/order/offsets.
        Settings that would break that guarantee are errors. Returns the arcs, all next_step."""
        problems = []
        for what, bad in (
                ("time_offset declared (parallel needs all offsets 0)", lambda f: f.timing_configs.time_offset_explicit),
                ("flags.wait_for_current_time_update is true (HELICS delivers same-instant values; several federates with it deadlock)",
                 lambda f: f.flags and f.flags.wait_for_current_time_update),
                ("type rl (the agent loop would take 2 ticks under parallel: docs/future_and_TODOs/rl_parallel_hybrid_plan.md)", lambda f: getattr(f, 'type', None) == 'rl')):
            names = [f"{fn}.{n}" for fn, n, f in self._iter_federates() if bad(f)]
            if names:
                problems.append(f"{what}: {', '.join(names)}")
        if problems:
            raise ValueError("synchronization.scheme: parallel cannot be used with: " + "; ".join(problems) +
                             ". Fix them or use scheme: sequential.")
        nodes, name_lookup = self._federate_nodes()
        arcs = list(self._subscription_arcs(nodes, name_lookup))  # still raises on unresolved targets (F-66)
        self._converted = sum(1 for *_, causality in arcs if causality == 'same_step')
        for sub, *_ in arcs:
            if sub.causality == 'same_step':
                sub.causality, sub.causality_origin = 'next_step', 'parallel'
        for _, _, f in self._iter_federates():
            t = f.timing_configs
            t.time_offset, t.stage, t.time_offset_source = 0.0, 0, 'auto'
        self.logger.info(f"scheme parallel: {self._converted} of {len(arcs)} arcs were same_step and are now next_step "
                         f"(delay 1 tick); all time offsets are 0.")
        return [(sub, p, c, 'next_step') for sub, p, c, _ in arcs]

    def _rl_nodes(self):
        return [(fn, n) for fn, n, f in self._iter_federates() if getattr(f, 'type', None) == 'rl']

    def _exchange(self):
        rl = self.config.reinforcement_learning_config
        return rl.environment.exchange if rl else 'auto'

    def _enforce_rl_exchange(self):
        """S6, ``exchange: auto``: make the arcs next to the agent give an action->observation latency of one agent
        tick. Action arcs (agent -> plant) become same_step; response observations (producer reachable from the
        agent) become next_step; context observations are left as declared. ``manual`` keeps the YAML as written."""
        rl = self._rl_nodes()
        self._rl_entries = set()
        if not rl:
            return
        nodes, name_lookup = self._federate_nodes()
        arcs = list(self._subscription_arcs(nodes, name_lookup))
        out = {}
        for _, p, c, _ in arcs:
            out.setdefault(p, set()).add(c)
        reach, stack = set(), list(rl)
        while stack:
            for nxt in out.get(stack.pop(), ()):
                if nxt not in reach:
                    reach.add(nxt)
                    stack.append(nxt)
        auto = self._exchange() == 'auto'
        for sub, p, c, causality in arcs:
            if p in rl and c not in rl:
                want = 'same_step'
                if auto:
                    self._rl_entries.add(c)
            elif c in rl and p not in rl and p in reach:
                want = 'next_step'
            else:
                continue
            if auto and causality != want:
                self.logger.info(f"exchange auto: {c[1]}.{sub.key} ({p[1]} -> {c[1]}) {causality} -> {want} "
                                 f"(action -> observation must take one agent tick)")
                sub.causality, sub.causality_origin = want, 'rl_enforced'

    def _validate_rl_latency(self, arcs):
        """S6, both exchange modes: every response observation must see the action one agent tick later (0-1 BFS over
        the final arcs: same_step costs 0, next_step 1). Also its producer must be at least as fast as the agent.
        Context observations are only reported. Raises one ValueError listing every violation."""
        rl = self._rl_nodes()
        if not rl:
            return
        out = {}
        for sub, p, c, causality in arcs:
            out.setdefault(p, []).append((c, 1 if causality == 'next_step' else 0, sub, causality))
        report, problems = [], []
        for r in rl:
            dist, parent, queue = {r: 0}, {}, deque([r])
            while queue:
                v = queue.popleft()
                for c, w, sub, causality in out.get(v, ()):
                    if c not in dist or dist[v] + w < dist[c]:
                        dist[c], parent[c] = dist[v] + w, (v, sub, causality)
                        queue.appendleft(c) if w == 0 else queue.append(c)
            period = self.config.federations[r[0]].federate_configs[r[1]].timing_configs.real_period
            seen = set()
            for sub, p, c, causality in arcs:
                if c != r or p == r or (p, sub.key) in seen:
                    continue
                seen.add((p, sub.key))
                if p not in dist:
                    report.append({'key': sub.key, 'producer': _name(p), 'kind': 'context', 'action_latency': None})
                    continue
                d = dist[p] + (1 if causality == 'next_step' else 0)
                report.append({'key': sub.key, 'producer': _name(p), 'kind': 'response', 'action_latency': d})
                hops, v = [], p
                while v != r:
                    prev, hop_sub, hop_c = parent[v]
                    hops.append(f"{_name(prev)} -> {_name(v)} ({hop_sub.key}, {hop_c}, {hop_sub.causality_origin})")
                    v = prev
                path = " ; ".join(reversed(hops)) or "direct"
                if d != 1:
                    problems.append(f"{_name(r)}.{sub.key} (from {_name(p)}): action->observation takes {d} agent ticks, must be 1 "
                                    f"[action path: {path}; observation arc {causality}]")
                prod_period = self.config.federations[p[0]].federate_configs[p[1]].timing_configs.real_period
                if prod_period > period:
                    problems.append(f"{_name(r)}.{sub.key}: producer {_name(p)} has real_period {prod_period}s, slower than the "
                                    f"agent ({period}s), so it cannot answer every action")
        self._rl_report = report
        if problems:
            hint = ("exchange: auto already rewrites the arcs next to the agent; what is left is a delay no wiring can remove "
                    "(a declared next_step between plants, or a plant slower than the agent): make that arc same_step, "
                    "give the plant the agent's period, or see KNOWN_ISSUES (RL intrinsic delays)"
                    if self._exchange() == 'auto' else
                    "exchange: manual keeps your causalities: make the action arc same_step and the observation arc next_step, "
                    "or set environment.exchange: auto")
            raise ValueError("RL exchange would break the MDP transitions:\n  - " + "\n  - ".join(problems) + "\n" + hint)

    def _is_rl(self, node):
        return getattr(self.config.federations[node[0]].federate_configs[node[1]], 'type', None) == 'rl'

    def _cycle_order(self, members, weight, external, key):
        """Eades-Lin-Smyth order of one SCC: rl federates first, then sources to the front, sinks to the back, and
        the node with the largest delta when neither exists. Returns (order, choices, table)."""
        out = {v: {} for v in members}
        inn = {v: {} for v in members}
        for (p, c), w in weight.items():
            out[p][c] = w
            inn[c][p] = w
        table = [{'node': _name(v), 'in_internal': sum(inn[v].values()), 'in_external': external.get(v, 0),
                  'out': sum(out[v].values()),
                  'delta': sum(out[v].values()) - sum(inn[v].values()) - external.get(v, 0)} for v in sorted(members, key=key)]
        head = sorted((v for v in members if self._is_rl(v)), key=key)
        choices = [{'node': _name(v), 'reason': 'rl-first'} for v in head]
        entries = sorted((v for v in members if v in self._rl_entries), key=key)  # S6: loops close behind the action
        head += entries
        choices += [{'node': _name(v), 'reason': 'rl-entry'} for v in entries]
        tail = []
        rest = set(members) - set(head)

        def take(v, reason):
            rest.discard(v)
            choices.append({'node': _name(v), 'reason': reason})

        while rest:
            moved = True
            while moved:  # shortcut: O(|SCC|^2) rescans, SCCs are a handful of federates; bucket queues if one grows large
                moved = False
                for v in sorted(rest, key=key):
                    if v in rest and not any(c in rest for c in out[v]):
                        tail.insert(0, v)
                        take(v, 'sink')
                        moved = True
                for v in sorted(rest, key=key):
                    if v in rest and not any(p in rest for p in inn[v]):
                        head.append(v)
                        take(v, 'source')
                        moved = True
            if not rest:
                break
            delta = {v: sum(w for c, w in out[v].items() if c in rest) - sum(w for p, w in inn[v].items() if p in rest)
                        - external.get(v, 0) for v in rest}
            best = max(delta.values())
            tied = [v for v in rest if delta[v] == best]
            v = min(tied, key=key)
            head.append(v)
            take(v, 'max-delta' if len(tied) == 1 else 'tie:yaml-order')
        return head + tail, choices, table

    def _validate_causality_cycles(self, arcs=None):
        """Step 3. Every same_step SCC with more than one federate: ``cycles: error`` raises (naming the arcs the
        heuristic would break), ``auto_break`` turns those arcs into next_step. Returns the arcs, refreshed."""
        nodes, name_lookup = self._federate_nodes()
        if arcs is None:
            arcs = list(self._subscription_arcs(nodes, name_lookup))
        self._cycles = []
        manual = self._classify_components(arcs)
        _, adjacency, _, _ = self._build_federate_dependency_graph(include_next_step=False, arcs=arcs)
        sccs = [comp for comp in self._compute_sccs(nodes, adjacency) if len(comp) > 1]
        if not sccs:
            return arcs

        yaml_index = {(fn, n): i for i, (fn, n, _) in enumerate(self._iter_federates())}
        key = lambda v: (yaml_index[v], v)  # noqa: E731  YAML order first, then (federation, name)
        comp_of = {v: i for i, comp in enumerate(sccs) for v in comp}
        weight = [{} for _ in sccs]
        external = [{} for _ in sccs]
        seen = set()
        for _, p, c, causality in arcs:
            if causality != 'same_step' or c not in comp_of:
                continue
            if self._cycle_weight == 'arcs':
                if (p, c) in seen:
                    continue
                seen.add((p, c))
            i = comp_of[c]
            if comp_of.get(p) == i:
                weight[i][(p, c)] = weight[i].get((p, c), 0) + 1
            else:
                external[i][c] = external[i].get(c, 0) + 1

        broken, found = set(), []
        offset = {(fn, n): f.timing_configs.time_offset or 0.0 for fn, n, f in self._iter_federates()}
        for i, comp in enumerate(sccs):
            if comp[0] in manual:  # S3: the manual order wins; an arc that cannot run producer-first closes the cycle
                order = sorted(comp, key=lambda v: (offset[v], key(v)))
                choices, table = [{'node': _name(v), 'reason': 'manual-offset'} for v in order], []
                closing = {pc for pc in weight[i] if offset[pc[0]] >= offset[pc[1]]}
            else:
                order, choices, table = self._cycle_order(comp, weight[i], external[i], key)
                pos = {v: k for k, v in enumerate(order)}
                closing = {pc for pc in weight[i] if pos[pc[0]] > pos[pc[1]]}
            broken |= closing
            found.append((order, choices, table, closing))

        variables = {}
        for sub, p, c, causality in arcs:
            if causality == 'same_step' and (p, c) in broken:
                variables.setdefault((p, c), []).append(sub.key)

        if self.config.synchronization.cycles == 'error':
            suggestion = ", ".join(f"{p[1]}->{c[1]} ({'/'.join(v)})" for (p, c), v in sorted(variables.items()))
            raise RuntimeError(
                "Detected same_step dependency cycles that cannot be resolved with non-iterative HELICS time requests: "
                f"{[sorted(comp) for comp in sccs]}. Mark at least one subscription in each cycle as causality='next_step' "
                f"(suggested: {suggestion}) or set synchronization.cycles: auto_break.")

        touched, new_arcs, mixed = {}, [], set()
        for sub, p, c, causality in arcs:
            if causality == 'same_step' and (p, c) in broken:
                touched[id(sub)] = sub
        for sub, p, c, causality in arcs:
            if id(sub) in touched:
                if (p, c) not in broken and causality == 'same_step' and id(sub) not in mixed:
                    mixed.add(id(sub))
                    self._warn(f"subscription '{sub.key}' of {c[1]} also lists {p[1]}, which is not part of a cycle: "
                               f"the whole subscription becomes next_step.")
                causality = 'next_step'
            new_arcs.append((sub, p, c, causality))
        for sub in touched.values():
            sub.causality, sub.causality_origin = 'next_step', 'auto_break'

        _, adjacency, _, _ = self._build_federate_dependency_graph(include_next_step=False, arcs=new_arcs)
        if any(len(comp) > 1 for comp in self._compute_sccs(nodes, adjacency)):
            raise RuntimeError("auto_break left a same_step cycle: planner bug.")  # defensive, the order is a topological one

        debug = self.logger.isEnabledFor(logging.DEBUG)
        for order, choices, table, closing in found:
            names = [p[1] for p in order]
            record = {'members': [_name(v) for v in order], 'table': table, 'choices': choices,
                      'broken': [{'producer': _name(p), 'consumer': _name(c), 'variables': variables[(p, c)]}
                                 for p, c in sorted(closing)]}
            self._cycles.append(record)
            if debug:
                self.logger.debug(f"cycle {names}: node | internal in | external in | out | delta")
                for r in table:
                    self.logger.debug(f"  {r['node']} | {r['in_internal']} | {r['in_external']} | {r['out']} | {r['delta']}")
                self.logger.debug("  choices: " + ", ".join(f"{c['node']} ({c['reason']})" for c in choices))
            for p, c in sorted(closing):
                self._warn(f"cycle {names}: {p[1]}->{c[1]} ({', '.join(variables[(p, c)])}) treated as next_step (auto_break)")
        return new_arcs

    def _rl_schedule_report(self):
        p = self._reset_plan
        if not p:
            return {}
        return {'schedule': _jsonable({k: p[k] for k in ('window_periods', 'grants', 'episodes', 'federates', 'duration')})}

    def _build_execution_plan(self, arcs):
        # Only the arcs that carry information are listed (delay 1 or staged); plain same_step/order arcs follow from
        # stage/offset and are only counted: the plan costs O(federates + delayed arcs), not O(arcs).
        merged, plain = {}, 0
        parallel = self.config.synchronization.scheme == 'parallel'
        for sub, p, c, causality in ([] if parallel else arcs):  # parallel: one mechanism for all arcs, only counted
            if causality == 'same_step' and not sub.staged:
                plain += 1
                continue
            merged.setdefault((p, c, causality, sub.causality_origin, bool(sub.staged)), []).append(sub.key)
        federates = {}
        for fn, n, f in self._iter_federates():
            tc = f.timing_configs
            federates[f"{fn}.{n}"] = {'real_period': tc.real_period, 'time_period': tc.time_period, 'stage': tc.stage,
                                      'time_offset': tc.time_offset, 'time_offset_source': tc.time_offset_source}
        return {
            'scheme': self.config.synchronization.scheme, 'cycles_policy': self.config.synchronization.cycles,
            'min_real_period': self.min_real_period, 'offset_step': self._offset_step,
            'federates': federates,
            'arcs_total': len(arcs), 'arcs_same_step': plain,  # `arcs` below = the rest
            'arcs': [{'producer': _name(p), 'consumer': _name(c), 'variables': keys, 'causality': causality,
                      'causality_origin': origin, 'mechanism': 'staging' if staged else 'order',
                      'expected_delay': 1 if causality == 'next_step' else 0}
                     for (p, c, causality, origin, staged), keys in merged.items()],
            'cycles': self._cycles, 'warnings': self._warnings,
            **({'rl': {'exchange': self._exchange(), 'observations': self._rl_report, **self._rl_schedule_report()}} if self._rl_report is not None else {}),
            **({'arcs_converted_same_step': self._converted} if parallel else {}),
        }

    def _compute_sccs(self, nodes, adjacency):
        index = 0
        stack = []
        on_stack = set()
        indices = {}
        lowlinks = {}
        sccs = []

        def strongconnect(node):
            nonlocal index
            indices[node] = index
            lowlinks[node] = index
            index += 1
            stack.append(node)
            on_stack.add(node)

            for nxt in adjacency.get(node, []):
                if nxt not in indices:
                    strongconnect(nxt)
                    lowlinks[node] = min(lowlinks[node], lowlinks[nxt])
                elif nxt in on_stack:
                    lowlinks[node] = min(lowlinks[node], indices[nxt])

            if lowlinks[node] == indices[node]:
                component = []
                while True:
                    popped = stack.pop()
                    on_stack.remove(popped)
                    component.append(popped)
                    if popped == node:
                        break
                sccs.append(component)

        for node in sorted(nodes):
            if node not in indices:
                strongconnect(node)

        return sccs

    def _apply_auto_time_offsets(self, arcs=None):
        nodes, name_lookup = self._federate_nodes()
        if not nodes:
            return
        if arcs is None:
            arcs = list(self._subscription_arcs(nodes, name_lookup))  # resolved once, shared by the three passes
        manual = self._classify_components(arcs)

        _, same_adjacency, _, _ = self._build_federate_dependency_graph(include_next_step=False, arcs=arcs)
        adjacency = self._order_graph(arcs, same_adjacency)

        sccs = self._compute_sccs(nodes, adjacency)
        node_to_comp = {}
        for comp_idx, comp_nodes in enumerate(sccs):
            for node in comp_nodes:
                node_to_comp[node] = comp_idx

        comp_adjacency = {idx: set() for idx in range(len(sccs))}
        comp_indegree = {idx: 0 for idx in range(len(sccs))}
        for src_node, dst_nodes in adjacency.items():
            src_comp = node_to_comp[src_node]
            for dst_node in dst_nodes:
                dst_comp = node_to_comp[dst_node]
                if src_comp == dst_comp:
                    continue
                if dst_comp not in comp_adjacency[src_comp]:
                    comp_adjacency[src_comp].add(dst_comp)
                    comp_indegree[dst_comp] += 1

        comp_order = {}
        comp_span = {}
        for comp_idx, comp_nodes in enumerate(sccs):
            if len(comp_nodes) == 1:
                comp_order[comp_idx] = comp_nodes
                comp_span[comp_idx] = 1
                continue

            def _cycle_sort_key(node):
                fed_cfg = self.config.federations[node[0]].federate_configs[node[1]]
                timing = fed_cfg.timing_configs
                explicit = 0 if timing.time_offset_explicit else 1
                return (timing.time_offset, explicit, node[0], node[1])

            ordered_cycle = sorted(comp_nodes, key=_cycle_sort_key)
            comp_order[comp_idx] = ordered_cycle
            comp_span[comp_idx] = len(ordered_cycle)
            self.logger.warning(
                f"Detected synchronization cycle among federates: {ordered_cycle}. "
                "Applying deterministic in-cycle ordering to assign offsets."
            )

        queue = deque(sorted([idx for idx, deg in comp_indegree.items() if deg == 0]))
        comp_stage = {idx: 0 for idx in range(len(sccs))}
        processed = 0
        while queue:
            comp_idx = queue.popleft()
            processed += 1
            comp_end_stage = comp_stage[comp_idx] + comp_span[comp_idx] - 1
            for nxt_idx in sorted(comp_adjacency[comp_idx]):
                comp_stage[nxt_idx] = max(comp_stage[nxt_idx], comp_end_stage + 1)
                comp_indegree[nxt_idx] -= 1
                if comp_indegree[nxt_idx] == 0:
                    queue.append(nxt_idx)

        if processed != len(sccs):
            self.logger.warning("Unexpected component-graph cycle during auto offset sequencing. Offsets left unchanged.")
            return

        node_stage = {}
        for comp_idx, ordered_nodes in comp_order.items():
            base_stage = comp_stage[comp_idx]
            for idx, node in enumerate(ordered_nodes):
                node_stage[node] = base_stage + idx

        max_stage = max((st for n, st in node_stage.items() if n not in manual), default=0)  # manual offsets do not count
        offset_step = self.config.synchronization.auto_offset.offset_step
        if max_stage > 0 and offset_step * max_stage >= 1.0:
            adjusted = 0.9 / max_stage
            self._warn(
                f"Auto offset step {offset_step} is too large for max stage {max_stage}. "
                f"Clamping step to {adjusted:.6f}."
            )
            offset_step = adjusted

        applied_offsets = {}
        for federation_name, federate_name, federate_conf in self._iter_federates():
            node = (federation_name, federate_name)
            old_offset = federate_conf.timing_configs.time_offset

            if node in manual:
                federate_conf.timing_configs.time_offset_source = 'manual'
                applied_offsets[node] = old_offset
                continue

            stage = node_stage.get(node, 0)
            federate_conf.timing_configs.stage = stage
            new_offset = round(stage * offset_step, 10)
            federate_conf.timing_configs.time_offset = new_offset
            federate_conf.timing_configs.time_offset_source = 'auto'
            applied_offsets[node] = new_offset

        self._offset_step = offset_step
        self.logger.info(f"Auto time-offset sequencing applied: {applied_offsets}")
        self._assign_mechanisms(arcs)

    def _scenario_setup_timing_vars(self):
    
        
        # get the modified total scenario duration
        self.duration_time = self._get_total_scenario_duration()
        
        # Calculate total duration and number of steps
        freq_list = [fed.timing_configs.real_period for federation in self.config.federations.values() for _, fed in federation.federate_configs.items()]
        self.min_real_period = min(freq_list) if freq_list else 60 # default to 60s if not specified but should be specified
        bad = [f"{fn}.{n} (real_period={fed.timing_configs.real_period}s)"
               for fn, federation in self.config.federations.items() for n, fed in federation.federate_configs.items()
               if fed.timing_configs.real_period % self.min_real_period]
        if bad:
            raise ValueError(f"real_period must be a multiple of the smallest real_period ({self.min_real_period}s) so that "
                             f"every federate steps a whole number of ticks; not a multiple: {', '.join(bad)}.")

        # Apply synchronization defaults/policies before final timing assignment.
        self._apply_startup_sync_defaults()
        self._resolve_causalities()
        self._manual = None
        if self.config.synchronization.scheme == 'parallel':
            arcs = self._plan_parallel()
        else:
            self._enforce_rl_exchange()
            arcs = self._validate_causality_cycles()
            self._apply_auto_time_offsets(arcs)
            self._validate_rl_latency(arcs)

        self._reset_plan = self._plan_rl_reset_windows(arcs)  # S6b: may stretch the run by the reset windows
        if self._reset_plan:
            self.duration_time = float(self._reset_plan['duration'])
            self.end_time = self.start_time + timedelta(seconds=self.duration_time)
            self.config.end_time = self.end_time.isoformat()

        # set timing configs for all federates
        for federation_name, federation in self.config.federations.items():
            for _, federate in federation.federate_configs.items():
                federate.timing_configs.start_time = self.start_time.isoformat()
                federate.timing_configs.end_time = self.end_time.isoformat()
                federate.timing_configs.time_period = int(federate.timing_configs.real_period / self.min_real_period) # convert minutes to seconds
                if federate.timing_configs.time_delta is None:
                    federate.timing_configs.time_delta = float(federate.timing_configs.time_period)
                n_steps = int(self.duration_time / federate.timing_configs.real_period)
                federate.timing_configs.time_stop = n_steps
        if self._reset_plan:
            for fed_name, fed in self._reset_plan['federates'].items():
                fn, n = fed_name.split('.', 1)
                self.config.federations[fn].federate_configs[n].timing_configs.time_stop = fed['time_stop']
            fn, n = self._reset_plan['agent_node']
            self.config.federations[fn].federate_configs[n].timing_configs.time_stop = self._reset_plan['agent_time_stop']

        self._assign_federate_rl_configs()
        self._attach_reset_schedule()
        self.execution_plan = self._build_execution_plan(arcs)

    def _plan_rl_reset_windows(self, arcs):
        """S6b: the reset-window schedule of the run (``reset_schedule``), or None when no RL phase runs online/test.

        Phases: train (online/mixed only) then test, each ``episodes`` x ``episode_length`` agent steps. Reachable =
        downstream of the agent in the final arcs (unobserved intermediates included). The result also goes to every
        federate's ``rl_config['reset_schedule']`` and to ``execution_plan['rl']['schedule']``."""
        rl_task, rl_nodes = self.config.reinforcement_learning_config, self._rl_nodes()
        if not rl_task or len(rl_nodes) != 1:
            return None
        run, reset = rl_task.run, rl_task.environment.reset
        phases = []
        if run.train is not None and run.mode != 'offline':
            phases.append(('train', run.train.episodes, run.train.episode_length))
        if run.test is not None:
            phases.append(('test', run.test.episodes, run.test.episode_length))
        if not phases:
            return None
        if reset.mode != 'none' and reset.period not in (None, run.train.episode_length if run.train else reset.period):
            raise ValueError(f"reset.period={reset.period} differs from run.train.episode_length={run.train.episode_length}: an RL "
                             f"episode ends where the environment resets, so reset.period must be left unset or equal to it.")
        if reset.force_defaults:
            self._warn("reset.force_defaults: true is ignored by the exact reset window (the first observation of an episode is "
                       "the model's own init_state); drop it from the scenario.")
        agent = rl_nodes[0]
        out_arcs = {}
        for _, p, c, _ in arcs:
            out_arcs.setdefault(p, set()).add(c)
        reach, stack = set(), [agent]
        while stack:
            for nxt in out_arcs.get(stack.pop(), ()):
                if nxt not in reach:
                    reach.add(nxt)
                    stack.append(nxt)

        def timing(node):
            t = self.config.federations[node[0]].federate_configs[node[1]].timing_configs
            return t.real_period, Fraction(str(round(t.time_offset or 0.0, 10)))
        feds = {f"{fn}.{n}": (*timing((fn, n)), (fn, n) in reach) for fn, n, _ in self._iter_federates() if (fn, n) != agent}
        plan = reset_schedule(timing(agent), feds, phases, reset.mode)
        plan['agent_node'] = agent
        return plan

    def _attach_reset_schedule(self):
        """Give each federate its own windows (JSON-able) in ``rl_config['reset_schedule']``."""
        if not self._reset_plan:
            return
        for name, fed in self._reset_plan['federates'].items():
            fn, n = name.split('.', 1)
            federate = self.config.federations[fn].federate_configs[n]
            federate.rl_config = {**(federate.rl_config or {'mode': 'test'}), 'reset_schedule': _jsonable(fed)}
        # the agent cannot compute W (lcm of every federate's period), so it gets just that
        fn, n = self._reset_plan['agent_node']
        agent = self.config.federations[fn].federate_configs[n]
        agent.rl_config = {'reset_schedule': {'window_periods': self._reset_plan['window_periods']}}

    def _assign_federate_rl_configs(self):
        """Give every physical federate the episode/reset facts in its own ticks.

        The YAML counts reset and episode lengths in agent steps (``rl_period``
        seconds each). A federate with another ``real_period`` must reset at the
        same simulated instant, so each value is converted to seconds and then to
        the federate's ticks; it is an error if that is not a whole number. Only
        online training resets anything, so other scenarios are left alone.
        """
        rl_task = self.config.reinforcement_learning_config
        # offline: no online loop, nothing to align (docs/future_and_TODOs/rl_offline_training_plan.md)
        if not rl_task or rl_task.run.train is None or rl_task.run.mode == 'offline':
            return
        train, reset = rl_task.run.train, rl_task.environment.reset
        rl = self.rl_builder()
        agent_period = rl._get_rl_period(rl._get_rl_controlled_models())
        values = {'episode_length': train.episode_length}
        if reset.mode != 'none':
            values['reset_period'] = reset.period or train.episode_length
        if reset.mode == 'rolling':
            values['rolling_window'] = reset.rolling_window
        for federation_name, federation in self.config.federations.items():
            if federation_name == 'rl_federation':
                continue
            for fed_name, federate in federation.federate_configs.items():
                unit = 86400 if self._engine_of(federate) == 'energyplus' else None
                ticks = reset_in_federate_ticks(values, agent_period, federate.timing_configs.real_period,
                                                f'{federation_name}.{fed_name}', rolling_window_unit=unit)
                federate.rl_config = {'mode': 'train', 'reset_type': reset.mode,
                                      'n_episodes': train.episodes, **ticks}
