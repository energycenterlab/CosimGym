"""
brokers.py

HELICS broker wiring and processes, extracted from ScenarioManager (R1b): port probing, the
scenario-wide protocol / port / core-name normalization, and starting the hierarchy and
per-federation ``helics_broker`` processes. ``BrokerSupervisor`` owns ``broker_processes`` and
the hierarchy broker config; ScenarioManager reads them through it.
"""

import logging
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections import deque
from typing import Dict

from utils.config_dataclasses import BrokerConfig
from utils.ports import helics_port_range
from core.orchestration.federate_launching import has_remote_federates


class BrokerSupervisor:
    # How long a freshly spawned broker gets to start accepting connections
    # before startup is declared failed (see _wait_for_broker_listening).
    BROKER_STARTUP_TIMEOUT_S = 15

    # Broker hosts that mean "this machine only". A broker advertised on any other
    # address must bind all interfaces to be reachable (see _broker_binds_externally).
    LOOPBACK_HOSTS = frozenset({'localhost', '127.0.0.1', '::1'})

    def __init__(self, config, logger, logger_system, run_metrics):
        self.config = config
        self.logger = logger
        self.logger_system = logger_system
        self.run_metrics = run_metrics
        self.broker_processes = []
        self._hierarchy_broker_config = None  # Set by _normalize_broker_and_core_configs when >1 federation

    def _get_n_available_tcp_ports(self, n, exclude_ports=None):
        exclude_ports = set(exclude_ports or [])
        available_ports = []

        _helics_lo, _helics_hi = helics_port_range()
        for port in range(_helics_lo, _helics_hi):
            if len(available_ports) >= n:
                break
            if port in exclude_ports:
                continue
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(('', port))  # Try to bind specific port
                    available_ports.append(port)
                except OSError:
                    pass  # Port is in use, skip

        return available_ports
    
    def _broker_binds_externally(self, broker_conf):
        """True if this broker must accept connections from other machines.

        Keyed on the advertised host rather than on `_has_remote_federates()` so an
        explicit LAN `broker_config.host` in the YAML is honored too. Loopback-advertised
        brokers keep binding loopback only — an all-local scenario must not start
        listening on every interface just because this code path grew a remote mode.
        """
        return bool(broker_conf.host) and broker_conf.host not in self.LOOPBACK_HOSTS

    def _port_is_free(self, port):
        """True if a broker could bind `port` on this machine right now.

        Probing by bind rather than by connecting keeps the check passive: it never
        opens a TCP connection to a broker's zmq socket, so it cannot be mistaken for
        a malformed peer.

        SO_REUSEADDR matters — it makes this probe agree with what the broker itself
        can do. A broker that just exited leaves its federate connections in TIME_WAIT
        for up to a minute; a plain bind() reports those ports as taken even though no
        process is listening, so back-to-back runs of the same scenario would fail on a
        port the broker would have bound fine. With SO_REUSEADDR, TIME_WAIT is ignored
        (as the broker ignores it) while a live listener still fails the bind — which is
        the only case worth reporting.
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(('', port))
                return True
            except OSError:
                return False

    def _broker_ports(self, broker_conf):
        """The two ports a broker binds itself: the advertised one, plus zmq's paired reply socket.
        (A zmq broker's *cores* take further ports above these: see `_normalize_broker_and_core_configs`.)"""
        ports = [broker_conf.port]
        if broker_conf.core_type == 'zmq':
            ports.append(broker_conf.port + 1)
        return ports

    def _assert_broker_ports_free(self, broker_conf, label):
        """Fail before spawning a broker whose ports are already taken.

        Most often an orphaned broker from an earlier run: it keeps holding the port,
        the new broker dies on bind, and every federate then times out against nothing.
        Naming the real problem here beats debugging it from five federate timeouts.
        """
        taken = [str(p) for p in self._broker_ports(broker_conf) if not self._port_is_free(p)]
        if taken:
            raise RuntimeError(
                f"{label}: port(s) {', '.join(taken)} already in use — most likely an orphaned broker "
                f"from an earlier run. Find it with:  ps -eo pid,args | grep -F helics_broker"
            )

    def _wait_for_broker_listening(self, broker_process, broker_conf, label):
        """Block until the broker is really accepting connections, or raise.

        A brief sleep is not enough: a broker that cannot bind stays alive for several
        seconds before giving up, so a short check sees a live process and reports
        success — then every federate burns its full connection timeout against a broker
        that was already dead, and the only real error sits in the broker log. Waiting
        for the ports to actually be occupied surfaces the failure here instead.
        """
        ports = self._broker_ports(broker_conf)
        deadline = time.time() + self.BROKER_STARTUP_TIMEOUT_S
        while time.time() < deadline:
            if broker_process.poll() is not None:
                _, stderr = broker_process.communicate()
                raise RuntimeError(
                    f"{label} exited during startup with code {broker_process.returncode}: "
                    f"{stderr.decode(errors='replace').strip() or '(no stderr output)'}"
                )
            if all(not self._port_is_free(p) for p in ports):
                return
            time.sleep(0.1)
        raise RuntimeError(
            f"{label} did not start listening on port(s) {', '.join(str(p) for p in ports)} "
            f"within {self.BROKER_STARTUP_TIMEOUT_S}s"
        )

    def _normalize_broker_and_core_configs(self):
        """
        Resolve a fully-specified, internally-consistent broker/core/protocol
        wiring for the whole scenario, supporting two authoring styles:

          1. Explicit  - the YAML specifies broker_config (core_type/port/host/
             federates) and/or per-federate core_name/core_type/broker_address.
             Those values are kept and cross-checked for consistency.
          2. Minimal   - some or all of the above are omitted. Sensible defaults
             are filled in (protocol defaults to "tcp", ports/addresses are
             auto-assigned, federate counts are derived, core names are
             generated, broker addresses are derived from the federation broker).

        HELICS constraints this enforces:
          - Every broker and every federate core in the scenario must speak the
            same wire protocol (core_type), including the hierarchy broker that
            ties multiple federations together.
          - Each federate must point at its own federation's broker address.
          - Each federate's core_name must be globally unique.
          - A federation broker's `federates` count must match the number of
            federates that will actually connect to it.
          - When more than one federation exists, a top-level hierarchy broker
            is required so federations can see each other (e.g. the RL case).
        """
        federations = self.config.federations
        n_federations = len(federations)

        # ------------------------------------------------------------------
        # 1. Resolve a single scenario-wide protocol (core_type).
        #    HELICS brokers/cores cannot mix protocols, so rather than letting
        #    each federation disagree we pick one value (first explicit one
        #    found, defaulting to "tcp") and apply it everywhere.
        # ------------------------------------------------------------------
        explicit_core_types = {
            federation_conf.broker_config.core_type
            for federation_conf in federations.values()
            if federation_conf.broker_config and federation_conf.broker_config.core_type
        }
        if len(explicit_core_types) > 1:
            raise ValueError(
                f"Inconsistent broker core_type across federations: {sorted(explicit_core_types)}. "
                "HELICS requires every broker and federate core in a scenario to use the same protocol."
            )
        core_type = next(iter(explicit_core_types), 'tcp')
        self.logger.info(f"Resolved scenario-wide HELICS protocol (core_type): '{core_type}'")

        # Distributed scenarios on a non-single-socket protocol are a footgun worth naming
        # up front: with `zmq`/`tcp` every federate core binds its OWN inbound listener
        # (broker_port + 10 + n) and the broker dials back into it, so each remote must be
        # directly reachable from the manager on those ports. That fails outright when the
        # remotes sit behind NAT — the core advertises the private address it bound, the
        # broker's reply is unroutable, and the only symptom is every remote federate dying
        # with "core is unable to register and has timed out" long after a *successful* TCP
        # connect. The `_ss` (single-socket) variants carry all traffic over the core's own
        # outbound connection, need no inbound listener, and are NAT-proof.
        if has_remote_federates(self.config) and not core_type.endswith('_ss'):
            self.logger.warning(
                f"Scenario has remote federates but core_type is '{core_type}'. Each remote "
                f"federate core will bind its own port and the broker must reach it directly — "
                f"this cannot work if the remotes are behind NAT, and needs the core port range "
                f"open inbound on every remote otherwise. Prefer core_type: '{core_type}_ss' "
                f"(single socket, outbound-only) for distributed runs. "
                f"See docs/user_guide/distributed_deployment.md."
            )

        # ------------------------------------------------------------------
        # 2. Reserve user-specified ports and pre-allocate enough free ones for
        #    every broker that needs one (including the hierarchy broker).
        # ------------------------------------------------------------------
        # A zmq broker owns a whole block of ports, not just its advertised one (see
        # _zmq_block): reserve the block of every broker, so neither an auto-assigned port nor
        # the cores of a neighbouring broker can land inside it. tcp brokers need one port.
        paired = core_type == 'zmq'

        def _block(port, n_children):
            return set(range(port, port + 5 + n_children)) if paired else {port}

        reserved_ports = set()
        for federation_conf in federations.values():
            if federation_conf.broker_config and federation_conf.broker_config.port:
                reserved_ports |= _block(federation_conf.broker_config.port, len(federation_conf.federate_configs))
        n_to_assign = sum(
            1 for federation_conf in federations.values()
            if not (federation_conf.broker_config and federation_conf.broker_config.port)
        )
        if n_federations > 1:
            n_to_assign += 1  # hierarchy (main) broker
        # With blocks every taken port can make its neighbours unusable: scan for many more.
        n_to_scan = 2 * n_to_assign * (5 + max(len(f.federate_configs) for f in federations.values())) + len(reserved_ports) if paired else n_to_assign
        auto_ports = deque(self._get_n_available_tcp_ports(n_to_scan, exclude_ports=reserved_ports))

        def _next_free_port(n_children):
            while True:
                try:
                    port = auto_ports.popleft()
                except IndexError:
                    raise RuntimeError("Could not find enough free local TCP ports to assign to HELICS brokers.")
                block = _block(port, n_children)
                if block & reserved_ports:
                    continue  # overlaps a port already taken
                reserved_ports.update(block)
                return port

        # ------------------------------------------------------------------
        # 3. Normalize each federation's broker and propagate protocol, broker
        #    address and a unique core name down to every federate it owns.
        #    Brokers always run on the manager machine (placement rule: only
        #    federates go remote). When ≥1 federate has `host:`, the broker's
        #    default listen address becomes `deployment.manager_address`
        #    (a LAN-reachable IP) instead of loopback, so remote federate
        #    cores can dial in; an explicit YAML `broker_config.host` still
        #    wins either way. Advertising the LAN address alone is NOT
        #    enough to make the broker reachable: the zmq core still binds
        #    its receive sockets to 127.0.0.1 by default regardless of the
        #    advertised address, so `--local_interface=0.0.0.0` must be
        #    passed explicitly whenever the broker's host isn't loopback
        #    (see _broker_binds_externally).
        # ------------------------------------------------------------------
        default_broker_host = (
            self.config.deployment.manager_address
            if self.config.deployment and has_remote_federates(self.config)
            else '127.0.0.1'
        )
        seen_core_names: Dict[str, str] = {}
        for federation_name, federation_conf in federations.items():
            broker_conf = federation_conf.broker_config

            broker_conf.core_type = core_type
            broker_conf.host = broker_conf.host or default_broker_host
            if not broker_conf.port:
                broker_conf.port = _next_free_port(len(federation_conf.federate_configs))
            broker_conf.address = f'{broker_conf.host}:{broker_conf.port}'

            n_federates = len(federation_conf.federate_configs)
            if broker_conf.federates is None:
                broker_conf.federates = n_federates
            elif broker_conf.federates != n_federates:
                raise ValueError(
                    f"Federation '{federation_name}': broker_config.federates={broker_conf.federates} "
                    f"does not match the {n_federates} federate(s) configured under federate_configs."
                )

            for federate_name, federate_conf in federation_conf.federate_configs.items():
                qualified_name = f'{federation_name}.{federate_name}'

                if federate_conf.core_type and federate_conf.core_type != core_type:
                    self.logger.warning(
                        f"Federate '{qualified_name}' requested core_type '{federate_conf.core_type}' "
                        f"but the scenario protocol is '{core_type}'. Overriding it for consistency "
                        "(HELICS requires a single protocol for every broker/core in a scenario)."
                    )
                federate_conf.core_type = core_type

                # Every HELICS federate needs its OWN core, so core_name must be globally
                # unique across the scenario. Rather than require the YAML to get this right
                # (or fail on a wrong/duplicate value), assign a unique short human-readable
                # name automatically: keep the YAML value only if it is free, otherwise fall
                # back to the (already-unique-per-federation) federate name, then qualify with
                # the federation, then suffix. This never raises.
                requested = federate_conf.core_name
                candidates = []
                if requested:
                    candidates.append(requested)
                candidates.append(federate_name)
                candidates.append(f'{federation_name}_{federate_name}')
                core_name = next((c for c in candidates if c not in seen_core_names), None)
                if core_name is None:
                    base = f'{federation_name}_{federate_name}'
                    i = 2
                    while f'{base}_{i}' in seen_core_names:
                        i += 1
                    core_name = f'{base}_{i}'
                if requested and core_name != requested:
                    self.logger.info(
                        f"Federate '{qualified_name}': core_name '{requested}' already in use "
                        f"by '{seen_core_names[requested]}'; assigned unique core_name "
                        f"'{core_name}' instead."
                    )
                federate_conf.core_name = core_name
                seen_core_names[core_name] = qualified_name

                # Each federate connects to its own federation's broker.
                federate_conf.broker_address = broker_conf.address

        # ------------------------------------------------------------------
        # 4. Multiple federations need a hierarchy (main) broker above the
        #    per-federation brokers so they can see each other (only a 2-level
        #    hierarchy is supported for now).
        # ------------------------------------------------------------------
        self._hierarchy_broker_config = None
        if n_federations > 1:
            if self.config.multi_computer:
                # TODO: localhost addresses won't be reachable from remote brokers;
                # the hierarchy broker needs the host's public IP/hostname instead,
                # and host:port combinations need their own validation.
                self.logger.error("Broker hierarchy for multi-computer scenarios is not implemented yet.")
            else:
                main_port = _next_free_port(n_federations)
                self._hierarchy_broker_config = BrokerConfig(
                    core_type=core_type,
                    port=main_port,
                    log_level=self.config.log_level,
                    host=default_broker_host,
                    address=f'{default_broker_host}:{main_port}',
                    sub_brokers=n_federations,
                )
                # Bare host:port, NO '{core_type}://' scheme: the single-socket cores
                # (zmq_ss/tcp_ss) are HELICS coreTypes, not URI schemes, so a
                # 'zmq_ss://host:port' broker_address is malformed — the sub_broker never
                # connects to the main broker and never binds its own port, hanging the
                # whole run. helics_broker accepts a bare 'host:port' for every core_type
                # (same form the federates already use for their broker_address).
                main_broker_address = f'{default_broker_host}:{main_port}'
                for federation_conf in federations.values():
                    federation_conf.broker_config.broker_address = main_broker_address

        self.logger.debug(
            "Normalized broker/core configuration: "
            f"protocol={core_type}, federations={ {name: fc.broker_config.address for name, fc in federations.items()} }, "
            f"hierarchy_broker={self._hierarchy_broker_config.address if self._hierarchy_broker_config else None}"
        )

    def _start_local_hierarchy_broker(self, broker_conf):
        """Start a hierarchy broker for multi-federation coordination."""
        self.logger.info("Starting local hierarchy broker...")
        self._start_broker(
            broker_conf, logger_name='main', broker_name='main.broker', label='Hierarchy broker',
            log_file_name='main_broker_process.log', start_log='Starting hierarchy broker cmd',
            build_cmd=lambda: [
                'helics_broker',
                f'--sub_brokers={broker_conf.sub_brokers}',
                f'--port={broker_conf.port}',
                f'--loglevel={broker_conf.log_level.to_helics_level()}',
                f'--coreType={broker_conf.core_type}',
                '--name=main.broker'
            ])

    def _start_local_federation_broker(self, broker_conf, federation_name):
        """Start HELICS broker for a federation with logging support."""
        self._start_broker(
            broker_conf, logger_name=federation_name, broker_name=f"{federation_name}.broker",
            label=f"Broker for federation '{federation_name}'",
            log_file_name=f"broker_{federation_name}_process.log",
            start_log=f"Starting broker for federation {federation_name} cmd",
            build_cmd=lambda: [
                'helics_broker',
                f'--federates={broker_conf.federates}',
                f'--port={broker_conf.port}',
                f'--loglevel={broker_conf.log_level.to_helics_level()}',
                f'--coreType={broker_conf.core_type}',
                f'--name={federation_name}.broker',
                *([f'--broker_address={broker_conf.broker_address}'] if broker_conf.broker_address else [])
            ])

    def _start_broker(self, broker_conf, logger_name, broker_name, label, log_file_name, start_log, build_cmd):
        """Shared spawn path of the hierarchy and per-federation brokers (only the command line,
        names and log labels differ)."""
        # Outside the try: the except below logs through broker_logger, so it must be bound first.
        broker_logger = self._broker_cmd_logger_set(logger_name)
        try:
            broker_cmd = build_cmd()
            if self._broker_binds_externally(broker_conf):
                # The zmq core binds its receive sockets to 127.0.0.1 by default no
                # matter what host is advertised, so remote federates time out against
                # a socket that never accepted them. Bind all interfaces explicitly.
                broker_cmd.append('--local_interface=0.0.0.0')

            broker_logger.info(f"Broker command: {' '.join(broker_cmd)}")
            self.logger.info(f"{start_log}: {' '.join(broker_cmd)}")
            self._assert_broker_ports_free(broker_conf, label)
            broker_log_file = self.logger_system.scenario_log_dir / "brokers" / log_file_name

            # Create environment with log file path TODO: for multiple brokers we need to create multiple env vars
            env = os.environ.copy()
            env['BROKER_LOG_FILE'] = str(broker_log_file)
            env['BROKER_NAME'] = broker_name

            broker_process = subprocess.Popen(
                broker_cmd,
                preexec_fn=os.setsid,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env
            )

            # Registered before the readiness wait can raise, so a broker that spawned
            # but failed to bind is still tracked for cleanup rather than orphaned.
            self.broker_processes.append(broker_process)
            try:
                self._wait_for_broker_listening(broker_process, broker_conf, label)
            except RuntimeError as e:
                self.logger.error(str(e))
                broker_logger.error(str(e))
                raise

            success_msg = f"Broker started and listening with PID: {broker_process.pid}"
            self.logger.info(success_msg)
            broker_logger.info(success_msg)
            self.run_metrics.metrics['process_counts']['brokers_started'] += 1
            self._start_broker_log_reader(broker_process, broker_logger)

        except Exception as e:
            self.logger.error(f"Exception during broker startup: {str(e)}")
            broker_logger.error(f"Exception during broker startup: {str(e)}")
            raise

    def _start_broker_log_reader(self, process: subprocess.Popen, broker_logger: logging.Logger):
        """Spawn daemon threads that drain broker stdout/stderr into broker_logger."""
        def _drain(stream, log_fn):
            try:
                for raw in stream:
                    line = raw.decode('utf-8', errors='replace').rstrip()
                    if line:
                        log_fn(f"[HELICS] {line}")
            except Exception:
                pass

        threading.Thread(target=_drain, args=(process.stdout, broker_logger.debug), daemon=True).start()
        threading.Thread(target=_drain, args=(process.stderr, broker_logger.warning), daemon=True).start()

    def _broker_cmd_logger_set(self, subsystem_name):
        broker_logger = self.logger_system.get_broker_logger(
            broker_name=f"{subsystem_name}_broker",
            federation_name=subsystem_name
        )
        broker_path = shutil.which('helics_broker')
        if not broker_path:
            error_msg = "helics_broker executable not found"
            self.logger.error(error_msg)
            broker_logger.error(error_msg)
            raise RuntimeError(f"{error_msg}. Please ensure HELICS is installed and in your PATH.")
        return broker_logger

    def stop_all_brokers(self):
        """
        Stop all broker processes specifically.
        Useful for debugging or partial shutdowns.
        """
        self.logger.info("Stopping all broker processes...")
        for i, process in enumerate(self.broker_processes):
            if process and process.poll() is None:
                try:
                    self.logger.info(f"Stopping broker {i} (PID: {process.pid})")
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                    try:
                        process.wait(timeout=3)
                        self.logger.info(f"Broker {i} stopped gracefully")
                    except subprocess.TimeoutExpired:
                        self.logger.warning(f"Force killing broker {i}")
                        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    self.logger.warning(f"Broker {i} already terminated")
