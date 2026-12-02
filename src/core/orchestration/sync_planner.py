"""Timing and synchronization planning: startup-sync defaults, causality cycle check, automatic
time offsets, per-federate timing and the RL reset ticks.

Extracted verbatim from ``ScenarioManager`` (refactor R1a, no behavior change). It receives what it uses
(``config``, ``logger``, run window, an ``engine_of`` lookup for the catalog) instead of the whole manager and
mutates the same ``ScenarioConfig`` it is given. Import direction is one-way: this module imports ``rl_setup``.
"""
from collections import deque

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


class SyncPlanner:
    def __init__(self, config, logger, start_time, end_time, engine_of=None):
        self.config = config
        self.logger = logger
        self.start_time = start_time
        self.end_time = end_time
        self._engine_of = engine_of  # federate -> fmu_engine; needs the catalog in Redis, so injected by the manager
        self.duration_time = None
        self.min_real_period = None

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

    def _subscription_arcs(self, nodes, name_lookup):
        """Yield (sub, producer, consumer, causality) per resolvable target, in YAML order (deterministic)."""
        for federation_name, federation_conf in self.config.federations.items():
            for federate_name, federate_conf in federation_conf.federate_configs.items():
                consumer = (federation_name, federate_name)
                for sub in federate_conf.connections.subscribes:
                    causality = self._normalize_subscription_causality(getattr(sub, "causality", None))
                    for target in self._flatten_targets(sub.targets):
                        producer = self._resolve_target_federate_node(federation_name, target, nodes, name_lookup)
                        if producer is not None and producer != consumer:
                            yield sub, producer, consumer, causality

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

    def _assign_mechanisms(self, arcs):
        """Step 6: derive staged/not-staged per subscription from the final offsets (auto or manual alike)."""
        timing = {(fn, n): f.timing_configs for fn, n, f in self._iter_federates()}
        warned = set()
        for sub, p, c, causality in arcs:
            off_p, off_c = timing[p].time_offset or 0.0, timing[c].time_offset or 0.0
            if causality == "same_step":
                if off_p >= off_c and (p, c, 's') not in warned:
                    warned.add((p, c, 's'))
                    self.logger.warning(
                        f"same_step subscription {p[1]}->{c[1]} needs {p[1]} to run first but the offsets are "
                        f"{off_p} >= {off_c}: the value arrives one tick late.")
                continue
            if off_p < off_c:  # producer runs first: HELICS gives tick k, the federate must hold it one tick
                sub.staged = True
                if timing[p].real_period < timing[c].real_period and (p, c, 'f') not in warned:
                    warned.add((p, c, 'f'))
                    self.logger.warning(
                        f"next_step subscription {p[1]}->{c[1]} is staged but {p[1]} is faster "
                        f"(real_period {timing[p].real_period}s < {timing[c].real_period}s): "
                        f"{c[1]} sees the value of its own tick, not the last one before it.")

    def _validate_causality_cycles(self):
        sync_cfg = self.config.synchronization if self.config.synchronization else None
        if not sync_cfg or not sync_cfg.validate_causality_cycles:
            return

        nodes, adjacency, _, _ = self._build_federate_dependency_graph(include_next_step=False)
        if not nodes:
            return

        sccs = self._compute_sccs(nodes, adjacency)
        problematic = [sorted(comp) for comp in sccs if len(comp) > 1]
        if not problematic:
            return

        message = (
            "Detected same_step dependency cycles that cannot be resolved with non-iterative HELICS time requests: "
            f"{problematic}. Mark at least one subscription in each cycle as causality='next_step' "
            "or switch to iterative HELICS execution for that loop."
        )
        raise RuntimeError(message)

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

    def _apply_auto_time_offsets(self):
        sync_cfg = self.config.synchronization.auto_offset if self.config.synchronization else None
        nodes, name_lookup = self._federate_nodes()
        if not nodes:
            return
        arcs = list(self._subscription_arcs(nodes, name_lookup))  # resolved once, shared by the three passes
        if not sync_cfg or not sync_cfg.enabled:
            self.logger.info("Auto time-offset sequencing disabled by scenario synchronization policy.")
            for _, _, f in self._iter_federates():
                if f.timing_configs.time_offset_explicit:
                    f.timing_configs.time_offset_source = 'manual'
            self._assign_mechanisms(arcs)
            return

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

        max_stage = max(node_stage.values()) if node_stage else 0
        offset_step = sync_cfg.offset_step
        if max_stage > 0 and offset_step * max_stage >= 1.0:
            adjusted = 0.9 / max_stage
            self.logger.warning(
                f"Auto offset step {offset_step} is too large for max stage {max_stage}. "
                f"Clamping step to {adjusted:.6f}."
            )
            offset_step = adjusted

        applied_offsets = {}
        for federation_name, federate_name, federate_conf in self._iter_federates():
            node = (federation_name, federate_name)
            stage = node_stage.get(node, 0)
            old_offset = federate_conf.timing_configs.time_offset
            has_explicit = federate_conf.timing_configs.time_offset_explicit
            federate_conf.timing_configs.stage = stage

            if has_explicit and not sync_cfg.override_existing_offsets:
                federate_conf.timing_configs.time_offset_source = 'manual'
                applied_offsets[node] = old_offset
                continue

            new_offset = round(stage * offset_step, 10)
            federate_conf.timing_configs.time_offset = new_offset
            federate_conf.timing_configs.time_offset_source = 'auto'
            applied_offsets[node] = new_offset

        self.logger.info(f"Auto time-offset sequencing applied: {applied_offsets}")
        self._assign_mechanisms(arcs)

    def _scenario_setup_timing_vars(self):
    
        
        # get the modified total scenario duration
        self.duration_time = self._get_total_scenario_duration()
        
        # Calculate total duration and number of steps
        freq_list = [fed.timing_configs.real_period for federation in self.config.federations.values() for _, fed in federation.federate_configs.items()]
        self.min_real_period = min(freq_list) if freq_list else 60 # default to 60s if not specified but should be specified

        # Apply synchronization defaults/policies before final timing assignment.
        self._apply_startup_sync_defaults()
        self._resolve_causalities()
        self._validate_causality_cycles()
        self._apply_auto_time_offsets()

        # set timing configs for all federates
        for federation_name, federation in self.config.federations.items():
            for _, federate in federation.federate_configs.items():
                federate.timing_configs.start_time = self.start_time.isoformat()
                federate.timing_configs.end_time = self.end_time.isoformat()
                # TODO: converting to int will only accept model frequency that are divisors of the minimum real period, we should add some error handling for this
                federate.timing_configs.time_period = int(federate.timing_configs.real_period / self.min_real_period) # convert minutes to seconds
                if federate.timing_configs.time_delta is None:
                    federate.timing_configs.time_delta = float(federate.timing_configs.time_period)
                n_steps = int(self.duration_time / federate.timing_configs.real_period)
                federate.timing_configs.time_stop = n_steps

        self._assign_federate_rl_configs()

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
