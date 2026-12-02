"""
federate_launching.py

Federate spawning, monitoring and remote execution extracted from ScenarioManager (R1b).
``FederateLauncher`` owns ``federate_processes``, ``remote_executors``, ``_pending_remote_federates``
and ``_spawn_keys``; the manager's cleanup reads them through it, so every process stays visible.
"""

import hashlib
import os
import sys
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List

from core.remote_executor import RemoteExecutor


def has_remote_federates(config) -> bool:
    """True if any federate in the scenario sets `host:` (distributed SSH spawning).
    TODO : what if a user set host but put the local one as host? should we check if the host is not localhost or just give a rule to be respected?
    """
    return any(
        getattr(fed, 'host', None)
        for federation in config.federations.values()
        for fed in federation.federate_configs.values()
    )


class FederateLauncher:
    # How long to let brokers exit on their own after the last federate is gone,
    # before cleanup terminates them (see _monitor_processes).
    BROKER_SHUTDOWN_GRACE_S = 30

    def __init__(self, config, logger, logger_system, run_metrics, brokers, scenario_name, simulation_id):
        self.config = config
        self.logger = logger
        self.logger_system = logger_system
        self.run_metrics = run_metrics
        self.brokers = brokers
        self.scenario_name = scenario_name
        self.simulation_id = simulation_id
        self.federate_processes: List[subprocess.Popen] = []

        # Remote execution: alias -> RemoteExecutor, populated by _setup_remote_execution
        # only when the scenario has ≥1 federate with a `host:` key. Empty dict = fully
        # local scenario, everything remote-related is a no-op.
        self.remote_executors: Dict[str, RemoteExecutor] = {}

        # alias -> [federate spec, ...] collected by _create_remote_federate and started in
        # one batch per machine by _spawn_remote_batches. Federates on a machine can span
        # federations, so the batch can only be built once every federation is set up.
        self._pending_remote_federates: Dict[str, List[dict]] = {}
        # Redis keys holding those per-machine lists, deleted on cleanup.
        self._spawn_keys: List[str] = []

        # Set by set_redis once the manager has uploaded the scenario config.
        self.redis_client = None
        self.redis_url = None
        self.redis_key = None
        self._redis_port = None
        self._redis_db = None

    def set_redis(self, redis_client, redis_url, redis_key, redis_port, redis_db):
        """Connection details the spawn paths need (see ScenarioManager._upload_config_on_redis)."""
        self.redis_client = redis_client
        self.redis_url = redis_url
        self.redis_key = redis_key
        self._redis_port = redis_port
        self._redis_db = redis_db

    def _has_remote_federates(self) -> bool:
        return has_remote_federates(self.config)

    def _setup_remote_execution(self):
        """Preflight-verify and deploy code to every remote machine used by ≥1 federate.

        Must run before any broker starts: a machine that fails preflight aborts the
        whole scenario before any local process (broker or federate) has been spawned.
        No-op when the scenario has no `host:`-tagged federates — `self.remote_executors`
        stays empty and every later remote-dispatch check short-circuits to the existing
        local code path, unchanged.
        """
        if not self._has_remote_federates():
            return

        deployment = self.config.deployment
        # SSH ControlPath must stay short: OpenSSH's unix_listener() appends a ~17-char
        # random suffix to ControlPath before binding an AF_UNIX socket (sun_path cap is
        # 108 bytes total). Building this under scenario_log_dir (logs/<scenario_name>/
        # <timestamp>/ssh_control/cm-<alias>) let the scenario name (which often embeds
        # federate count N) push the base path past the limit at high N — the socket bind
        # then fails with "too long for Unix domain socket". Use a short, fixed-width
        # temp-dir path instead, keyed by a short hash of scenario_name+timestamp so
        # concurrent runs (and re-runs of the same scenario) never collide.
        run_hash = hashlib.sha1(
            f'{self.logger_system.scenario_name}_{self.logger_system.run_timestamp}'.encode()
        ).hexdigest()[:8]
        control_dir = os.path.join(tempfile.gettempdir(), 'cosim-ssh', run_hash)
        project_root = str(Path(__file__).resolve().parents[3])

        used_aliases = {
            fed.host
            for federation in self.config.federations.values()
            for fed in federation.federate_configs.values()
            if getattr(fed, 'host', None)
        }

        try:
            for alias in used_aliases:
                machine_conf = deployment.machines[alias]
                executor = RemoteExecutor(
                    machine_alias=alias,
                    machine_conf=machine_conf,
                    manager_address=deployment.manager_address,
                    logger=self.logger,
                    control_dir=control_dir,
                )
                self.logger.info(f"Opening ssh control master for remote machine '{alias}' ({machine_conf.host})...")
                executor.open_master()
                self.remote_executors[alias] = executor

            scenario_log_dir_rel = str(self.logger_system.scenario_log_dir)
            for alias, executor in self.remote_executors.items():
                self.logger.info(f"Running preflight checks on remote machine '{alias}'...")
                executor.verify()
                self.logger.info(f"Deploying code to remote machine '{alias}'...")
                executor.deploy(project_root)

                # federate_launcher.py's FileHandler doesn't create parent dirs (matches
                # local behavior, where FederationLogger pre-creates them) — the remote
                # federates/ subdir must exist before any federate on this machine spawns.
                machine_conf = deployment.machines[alias]
                remote_federates_dir = os.path.join(machine_conf.workdir, scenario_log_dir_rel, 'federates')
                rc, _, err = executor.run(['mkdir', '-p', remote_federates_dir], timeout=10)
                if rc != 0:
                    raise RuntimeError(f"[{alias}] failed to create remote federate log dir: {err.strip()}")
        except Exception:
            # Any single machine's preflight/deploy failure aborts the whole scenario.
            # Close whatever control masters were already opened so we don't leak sockets.
            for executor in self.remote_executors.values():
                executor.close()
            self.remote_executors = {}
            raise

        self.logger.info(f"Remote execution ready: {len(self.remote_executors)} machine(s) verified and deployed.")

    def _setup_local_federation(self, federation_name, federation_conf):
        """
        Set up the federation by starting broker and all federates.
        
        This method orchestrates the federation startup process:
        1. Starts the HELICS broker
        2. Creates and starts all configured federates
        """
        self.logger.info(f"Setting up federation: {federation_name}...")

        # Start broker for this federation (each federation has a broker)
        if self.run_metrics.perf_enabled:
            _t0 = time.time()
        self.brokers._start_local_federation_broker(federation_conf.broker_config, federation_name)
        if self.run_metrics.perf_enabled:
            self.run_metrics.perf['broker_setup_s'] += time.time() - _t0

        # Start all federates of one federation
        for federate_name, federate_config in federation_conf.federate_configs.items():
            if self.run_metrics.perf_enabled:
                _t0 = time.time()
            self._create_federate(federate_name, federate_config, federation_name)
            if self.run_metrics.perf_enabled:
                self.run_metrics.perf['federate_spawn_s'] += time.time() - _t0


        self.logger.info("All federates started. Monitoring execution...")

    def _build_federate_args(self, federate_name, federate_config, federation_name, redis_url, log_file):
        """Build the federate_launcher.py CLI arg list, shared by the local and remote spawn paths.

        Args:
            redis_url: Redis URL this federate should use (see `_redis_url_for`).
            log_file: path (local or remote) for the federate's own file logger.

        Returns:
            List[str]: args only, WITHOUT the leading interpreter/script tokens — the
            local path prepends `['python', <local launcher path>]`, the remote path
            prepends the remote python invocation + `'src/core/federate_launcher.py'`.
        """
        return [
            '--name', federate_name,
            '--scenario_name', self.scenario_name,
            '--federation_name', federation_name,
            '--type', federate_config.type,
            '--simid', self.simulation_id,
            '--redis-url', redis_url,
            '--redis-key', self.redis_key,
            '--log-file', log_file,
            '--log-level', federate_config.log_level.value,
        ]

    def _redis_url_for(self, federate_config) -> str:
        """Redis URL a federate should use: manager_address for a remote federate (Redis always
        runs on the manager machine, alongside the manager itself), else the manager's own
        `self.redis_url` unchanged."""
        if getattr(federate_config, 'host', None):
            return f'redis://{self.config.deployment.manager_address}:{self._redis_port}/{self._redis_db}'
        return self.redis_url

    def _create_federate(self, federate_name, federate_config, federation_name):
        """Create and start one federate, dispatching to local Popen or remote ssh spawn.

        Both paths append their process handle to `self.federate_processes`, so
        `_monitor_processes`/`_emergency_cleanup` need no branching of their own.
        """
        host_alias = getattr(federate_config, 'host', None)
        if host_alias:
            return self._create_remote_federate(federate_name, federate_config, federation_name, host_alias)
        return self._create_local_federate(federate_name, federate_config, federation_name)

    def _create_local_federate(self, federate_name, federate_config, federation_name):
        """
        Create and start a federate subprocess with logging support.
        Uses Redis for configuration distribution.

        Args:
            federate_config: Configuration object for the federate

        Returns:
            subprocess.Popen: The created federate process
        """

        try:
            # Path to Federate class script depending on the type of federate
            federate_launcher = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'federate_launcher.py')

            # Create log file path for this federate (this will be used by the subprocess)
            federate_log_file = self.logger_system.scenario_log_dir / "federates" / f"federate_{federate_name}.log"

            args = self._build_federate_args(
                federate_name, federate_config, federation_name,
                redis_url=self.redis_url,
                log_file=str(federate_log_file),
            )
            cmd = [sys.executable, federate_launcher] + args

            self.logger.info(f"Creating local federate: {federate_name} (type: {federate_config.type})")

            # Capture subprocess stdout/stderr to a file so uncaught exceptions / tracebacks
            # (which bypass the federate's own logger) are visible instead of being lost in an
            # undrained PIPE. Separate from the federate's logger file to avoid handler clashes.
            stdio_path = self.logger_system.scenario_log_dir / "federates" / f"federate_{federate_name}.stdio.log"
            # The child inherits its own copy of the fd, so the manager's can be closed right after the spawn.
            with open(stdio_path, 'wb') as stdio_file:
                # Create subprocess in new process group for proper cleanup
                process = subprocess.Popen(
                    cmd,
                    preexec_fn=os.setsid,  # Create new process group
                    stdout=stdio_file,
                    stderr=subprocess.STDOUT
                )
            success_msg = f"Federate process started with PID: {process.pid}"
            self.logger.info(success_msg)

            self.federate_processes.append(process)
            self.run_metrics.metrics['process_counts']['federates_started'] += 1
            return process

        except Exception as e:
            error_msg = f"Exception during Local Federate Creation: {str(e)}"
            self.logger.error(error_msg)
            raise

    def _create_remote_federate(self, federate_name, federate_config, federation_name, host_alias):
        """Queue a federate to be started on a remote machine; does NOT spawn it yet.

        Remote federates are started per machine, in one batch, by `_spawn_remote_batches`
        once every federation has been set up — so this only records the spec. Federates on
        a machine can come from different federations, and one ssh session must cover all of
        them, which is why the spawn cannot happen here.

        Mirrors `_create_local_federate`'s log layout on the remote filesystem: since
        `logger_system.scenario_log_dir` is already relative to the project root
        (e.g. `logs/<scenario>/<run_timestamp>`), the identical relative path resolved
        against the machine's `workdir` gives the remote log location — `T5`'s rsync-back
        then merges it into the same local directory tree with no path translation needed.
        """
        try:
            machine_conf = self.config.deployment.machines[host_alias]
            scenario_log_dir_rel = str(self.logger_system.scenario_log_dir)

            remote_log_file = os.path.join(
                machine_conf.workdir, scenario_log_dir_rel, 'federates', f'federate_{federate_name}.log'
            )
            remote_stdio_file = os.path.join(
                machine_conf.workdir, scenario_log_dir_rel, 'federates', f'federate_{federate_name}.stdio.log'
            )

            args = self._build_federate_args(
                federate_name, federate_config, federation_name,
                redis_url=self._redis_url_for(federate_config),
                log_file=remote_log_file,
            )

            self.logger.info(
                f"Queuing remote federate: {federate_name} (type: {federate_config.type}) on '{host_alias}'"
            )
            self._pending_remote_federates.setdefault(host_alias, []).append({
                'name': federate_name,
                'args': ['src/core/federate_launcher.py'] + args,
                'stdio': remote_stdio_file,
            })

        except Exception as e:
            error_msg = f"Exception during Remote Federate Creation ('{host_alias}'): {str(e)}"
            self.logger.error(error_msg)
            raise

    def _spawn_remote_batches(self):
        """Start one supervisor per remote machine, each covering all that machine's federates.

        Publishes every machine's federate list to Redis and opens a single ssh session per
        machine running `remote_spawner.py`, which reads that list and supervises the
        federates locally. One session per machine (rather than per federate) is what keeps
        the manager's cost O(machines) and stays clear of sshd's per-connection session cap —
        see `remote_spawner`'s module docstring.

        The returned ssh child is the handle for the *whole machine*: it exits non-zero as
        soon as any federate on that machine fails, so `_monitor_processes` still fails the
        run fast. `_cosim_weight`/`_cosim_label` carry how many federates the handle stands
        for, so the counters stay in federates rather than in ssh children.
        """
        for alias, specs in self._pending_remote_federates.items():
            executor = self.remote_executors[alias]
            machine_conf = self.config.deployment.machines[alias]

            spawn_key = f"cosim:spawn:{self.simulation_id}:{alias}"
            if not self.redis_client.set_json(spawn_key, {'federates': specs}):
                raise RuntimeError(f"[{alias}] failed to publish federate list to Redis at {spawn_key}")
            self._spawn_keys.append(spawn_key)

            supervisor_log = os.path.join(
                machine_conf.workdir, str(self.logger_system.scenario_log_dir),
                'federates', f'_spawner_{alias}.log'
            )
            process = executor.spawn_many(
                spawn_key,
                redis_url=f'redis://{self.config.deployment.manager_address}:{self._redis_port}/{self._redis_db}',
                remote_log_file=supervisor_log,
            )
            process._cosim_weight = len(specs)
            process._cosim_label = f"Remote machine '{alias}' ({len(specs)} federates)"

            self.logger.info(
                f"Remote supervisor started on '{alias}' for {len(specs)} federate(s) "
                f"(ssh child PID: {process.pid})"
            )
            self.federate_processes.append(process)
            self.run_metrics.metrics['process_counts']['federates_started'] += len(specs)









    def _monitor_processes(self):
        """Poll until every federate exits, then wait briefly for the brokers to follow.

        Only the federates are waited on unconditionally: they are the simulation, and a
        broker exits on its own once every federate has disconnected. Waiting on brokers
        with the same `while` hangs forever in the failure case — if the federates all die
        before registering (unreachable broker, bad config), the broker goes on waiting for
        federates that will never arrive and nothing ever exits. So once no federate is
        left, give the brokers a grace period to shut down cleanly and let
        `_emergency_cleanup` terminate whatever is still standing.
        """
        active_federates = list(self.federate_processes)
        active_brokers = list(self.brokers.broker_processes)
        self.logger.info(f"Monitoring {len(active_federates)} federates, {len(active_brokers)} brokers")

        while active_federates:
            time.sleep(1)
            active_federates = self._collect_completed(
                active_federates, 'Federate', 'federates_completed', 'federates_failed')
            active_brokers = self._collect_completed(
                active_brokers, 'Broker', 'brokers_completed', 'brokers_failed')

            # A HELICS federation is all-or-nothing: every declared federate must join for
            # it to form. Once one has died the survivors can never proceed — they block
            # inside HELICS waiting for a peer that will never arrive, exit on their own
            # never, and waiting on them hangs the run forever (which is how brokers and
            # federates got orphaned by hand-killed managers). Stop waiting and let cleanup
            # terminate them, so the run fails fast with its logs collected.
            failed = self.run_metrics.metrics['process_counts']['federates_failed']
            if failed and active_federates:
                self.logger.error(
                    f"{failed} federate(s) failed — the federation can no longer form. "
                    f"Abandoning {len(active_federates)} federate(s) still blocked in HELICS; "
                    "cleanup will terminate them."
                )
                break

        deadline = time.time() + self.BROKER_SHUTDOWN_GRACE_S
        while active_brokers and time.time() < deadline:
            time.sleep(1)
            active_brokers = self._collect_completed(
                active_brokers, 'Broker', 'brokers_completed', 'brokers_failed')

        if active_brokers:
            self.logger.warning(
                f"{len(active_brokers)} broker(s) still alive {self.BROKER_SHUTDOWN_GRACE_S}s after the last "
                "federate exited; cleanup will terminate them."
            )
        self.logger.info("Monitoring finished: no federates left running")
        self.run_metrics.log_execution_summary()

    def _collect_completed(self, processes, label, count_key, fail_key):
        """Remove finished processes, log result, update counters. Returns still-running list.

        A remote machine's handle is one ssh child standing for all that machine's federates,
        so counters advance by `_cosim_weight` (set in `_spawn_remote_batches`) rather than by
        one per process — keeping the totals in federates. `_cosim_label` names what actually
        finished; without it a batch would report as a single anonymous "Federate".
        """
        still_running = []
        for p in processes:
            weight = getattr(p, '_cosim_weight', 1)
            name = getattr(p, '_cosim_label', label)
            if p.poll() is None:
                still_running.append(p)
            elif p.returncode == 0:
                self.logger.info(f"✓ {name} completed")
                self.run_metrics.metrics['process_counts'][count_key] += weight
            else:
                self.logger.error(f"✗ {name} failed with code {p.returncode}")
                self.run_metrics.metrics['process_counts'][fail_key] += weight
        return still_running

    def _collect_remote_results(self):
        """rsync results + logs back from every remote machine after the run.

        Called on the success path once `_monitor_processes` returns (all federate
        ssh children — hence the remote federates — have exited, so `sink: json` is
        fully written and `sink: parquet` is finalized). Every remote federate wrote
        distinct files under the *same* relative `results/<scenario>/<sim_id>/` and
        `logs/<scenario>/<run_timestamp>/` layout the manager uses, so merging each
        machine's tree into the manager's local dirs is collision-free (no `--delete`
        on collect — `RemoteExecutor.collect`).

        A collection failure is logged (ERROR + manual-rsync hint) but never raised:
        a run whose results are sitting valid on a remote disk must not be reported
        as failed just because the copy-back hiccuped.

        Results and logs are collected independently. A run whose federates died early
        never created a remote results dir, and sharing one try/except let that expected
        rsync failure skip the log collection that follows — stranding the remote logs on
        the remote box in exactly the case they are needed to explain the failure.
        """
        if not self.remote_executors:
            return

        sim_id = self.simulation_id[-15:]
        repo_root = Path(__file__).resolve().parents[3]
        scenario_log_dir_rel = str(self.logger_system.scenario_log_dir)

        local_results = str(repo_root / "results" / self.scenario_name / sim_id)
        local_logs = str(repo_root / scenario_log_dir_rel)

        for alias, executor in self.remote_executors.items():
            machine_conf = self.config.deployment.machines[alias]
            remote_results = os.path.join(machine_conf.workdir, "results", self.scenario_name, sim_id)
            remote_logs = os.path.join(machine_conf.workdir, scenario_log_dir_rel)
            self.logger.info(f"Collecting results + logs back from remote machine '{alias}'...")
            for what, remote_dir, local_dir in (
                ('results', remote_results, local_results),
                ('logs', remote_logs, local_logs),
            ):
                try:
                    executor.collect(remote_dir, local_dir)
                except Exception as e:
                    target = f"{machine_conf.user}@{machine_conf.host}" if machine_conf.user else machine_conf.host
                    self.logger.error(
                        f"[{alias}] failed to collect remote {what}: {e}. "
                        f"Manually retrieve with: rsync -az {target}:{remote_dir}/ {local_dir}/"
                    )

    def _cleanup_remote_execution(self):
        """Remote-machine teardown for `_emergency_cleanup`. Never raises.

        Belt-and-suspenders: the `-tt` pty in `RemoteExecutor.spawn` already
        propagates SIGHUP to the remote federate when the local ssh child is killed,
        but a `pkill -f <simulation_id>` guarantees no orphaned `federate_launcher`
        survives on a remote box (`simulation_id` is unique per run → the pattern
        only ever matches this run's federates). Then every ssh ControlMaster socket
        is closed. Each step is wrapped so an ssh failure during teardown can never
        turn a clean run into a crash, nor mask the original error on a failing one.
        """
        if not self.remote_executors:
            return

        control_dirs = set()
        for alias, executor in self.remote_executors.items():
            try:
                # rc=1 (no match) is fine — we ignore the return code.
                executor.run(['pkill', '-f', self.simulation_id], timeout=10)
            except Exception as e:
                self.logger.warning(f"[{alias}] remote federate sweep failed during cleanup: {e}")
            try:
                executor.close()
            except Exception as e:
                self.logger.warning(f"[{alias}] closing ssh control master failed during cleanup: {e}")
            control_dirs.add(executor.control_dir)

        # The ssh ControlPath dir lives under the system temp dir (see
        # _setup_remote_execution), not under the scenario's logs/ tree — remove it here
        # so it doesn't linger once every control socket in it is closed.
        for control_dir in control_dirs:
            shutil.rmtree(control_dir, ignore_errors=True)

        self.remote_executors = {}
