"""
ScenarioManager.py

Orchestrates HELICS federations, managing the lifecycle of brokers and federate processes.

Author: Pietro Rando Mazzarino
Email: pietro.randomazzarino@polito.it
Organization: EC-Lab Politecnico di Torino
created: 2026-03-17

"""

import time
import subprocess
import signal
import sys
import os
from pathlib import Path
import shutil
import atexit
import threading
import logging
import json
import pprint
from collections import deque
from datetime import datetime, timedelta
from typing import List, Dict, Any
from utils.config_dataclasses import BrokerConfig, FederationConfig, FederateConfig, RLFederateConfig, FedTimingConfig, FedFlags, FedConnections, MemoryConfig, FedPublication, FedSubscription, StartupSyncConfig
from utils.config_reader import read_scenario_config
from utils.logging_config import FederationLogger
from utils.redis_client import RedisClient
from utils.ports import redis_port as default_redis_port
from core.orchestration.run_metrics import RunMetrics
from core.orchestration.brokers import BrokerSupervisor
from core.orchestration.federate_launching import FederateLauncher, has_remote_federates  # noqa: F401
from core.orchestration.catalog_prep import CatalogPrep
from core.orchestration.sync_planner import SyncPlanner, reset_in_federate_ticks  # noqa: F401  (re-export)

pp = pprint.PrettyPrinter(indent=4)








class ScenarioManager:
    """
    Manages HELICS federation lifecycle including broker and federate processes.
    
    This class handles:
    - Starting and stopping HELICS broker
    - Managing federate subprocesses
    - Graceful shutdown and emergency cleanup
    - Process monitoring and error handling
    """

    def __init__(self, config_path):
        """
        Initialize the ScenarioManager with configuration.
        
        Args:
            config_path (str): Path to the scenario configuration file
            
        Raises:
            ValueError: If federation configuration is invalid
        """
        
        # READING comnfiguration and setting up internal data structures
        self.config = read_scenario_config(config_path)
        self.scenario_name = self.config.name


        # setting up logging system & metrics tracking
        self._logging_sys_setup()
        self.simulation_id = self.logger_system.simulation_id # this id is useful for logs and results correlation, we set it here after the logging system is set up to ensure it's available for all logs and metadata storage

        # scenario timings will be initialized during scenario setup
        self.start_time = datetime.fromisoformat(self.config.start_time)
        self.end_time = datetime.fromisoformat(self.config.end_time)
        self.duration_time = None


        # Cleanup management
        self._cleanup_done = False
        self._cleanup_lock = threading.Lock()

        # Redis client & key (will be initialized during scenario setup)
        self.redis_client = None
        self.redis_key = None
        self.redis_url = None
        self.dynamic_catalog_index_key = None
        self._override_keys = []  # dynamic catalog override keys, deleted in _emergency_cleanup

        # Collaborators (R1b). Each owns its state; the properties below expose it under the
        # old names so _emergency_cleanup still sees every process and metric.
        # D3 perf instrumentation (COSIM_PERF_LOG=1) lives in RunMetrics.
        self.run_metrics = RunMetrics(self.logger, self.logger_system, self.scenario_name, self.simulation_id)
        self.brokers = BrokerSupervisor(self.config, self.logger, self.logger_system, self.run_metrics)
        self.launcher = FederateLauncher(self.config, self.logger, self.logger_system, self.run_metrics,
                                         self.brokers, self.scenario_name, self.simulation_id)

        # register various graceful and emergency cleanups
        atexit.register(self._emergency_cleanup)  # Register cleanup function to run on exit
        signal.signal(signal.SIGINT, self._signal_handler) # Register signal handlers for graceful shutdown
        signal.signal(signal.SIGTERM, self._signal_handler) # Register signal handlers for graceful shutdown
        
        # Mark initialization as complete
        self.run_metrics.metrics['initialization_end'] = datetime.now()
        initialization_duration = (self.metrics['initialization_end'] - self.metrics['initialization_start']).total_seconds()
        self.metrics['phase_durations']['initialization_duration'] = initialization_duration
        self.logger.info(f"ScenarioManager initialization completed in {initialization_duration:.3f} seconds")

    def _logging_sys_setup(self):
        # Initialize logging system    
        self.logger_system = FederationLogger(self.scenario_name)
        self.logger = self.logger_system.setup_manager_logger(self.config.log_level)
        # Log initialization
        self.logger.info(f"Initializing ScenarioManager for scenario: {self.scenario_name}")
        self.logger.info(f"Log directory: {self.logger_system.scenario_log_dir}")
    
    # ---- read-only views of collaborator state (mutate through them, never assign) ----
    metrics = property(lambda self: self.run_metrics.metrics)
    broker_processes = property(lambda self: self.brokers.broker_processes)
    _hierarchy_broker_config = property(lambda self: self.brokers._hierarchy_broker_config)
    federate_processes = property(lambda self: self.launcher.federate_processes)
    remote_executors = property(lambda self: self.launcher.remote_executors)
    _pending_remote_federates = property(lambda self: self.launcher._pending_remote_federates)
    _spawn_keys = property(lambda self: self.launcher._spawn_keys)
    _perf_enabled = property(lambda self: self.run_metrics.perf_enabled)
    _perf = property(lambda self: self.run_metrics.perf)
    _perf_failure_reason = property(lambda self: self.run_metrics.perf_failure_reason)

    def _write_perf_log(self):
        self.run_metrics.write_perf_log(getattr(self, '_results_dir', None))

    def _log_execution_summary(self):
        self.run_metrics.log_execution_summary()

    def get_execution_metrics(self):
        """Return copy of current metrics dict."""
        return self.run_metrics.get_execution_metrics()

    def stop_all_brokers(self):
        self.brokers.stop_all_brokers()

    def _cleanup_remote_execution(self):
        self.launcher._cleanup_remote_execution()

    def _monitor_processes(self):
        self.launcher._monitor_processes()

    def _collect_remote_results(self):
        self.launcher._collect_remote_results()

    def _has_remote_federates(self) -> bool:
        return has_remote_federates(self.config)

    def _catalog_prep(self):
        return CatalogPrep(self.config, self.logger, self.redis_client, self.simulation_id, self.dynamic_catalog_index_key)

    def _upload_config_on_redis(self):
        self._setup_redis_client()
        # Push full scenario configuration:
        self.redis_key = f"cosim:config:{self.simulation_id}"
        redis_host = os.getenv('REDIS_HOST', 'localhost')
        redis_port = default_redis_port()
        redis_db = int(os.getenv('REDIS_DB', '0'))
        self.redis_url = os.getenv('REDIS_URL', f'redis://{redis_host}:{redis_port}/{redis_db}')
        # Remote federates reach Redis at manager_address on the same port/db the manager uses.
        self.launcher.set_redis(self.redis_client, self.redis_url, self.redis_key, redis_port, redis_db)
        self._catalog_prep()._upload_config(self.redis_key)

    def _enrich_dynamic_catalog_metadata(self):
        prep = self._catalog_prep()
        prep._enrich_dynamic_catalog_metadata()
        self.dynamic_catalog_index_key = prep.dynamic_catalog_index_key
        self._override_keys = prep.override_keys

    def _assert_catalog_ready(self):
        self._catalog_prep()._assert_catalog_ready()

    def _signal_handler(self, signum, frame):
        """
        Handle signals for graceful shutdown.
        
        Args:
            signum (int): Signal number received
            frame: Current stack frame (unused)
        """
        # Ignore any further interrupt for the rest of the process's life. A second Ctrl+C
        # used to re-enter this handler mid-cleanup: _emergency_cleanup saw _cleanup_done
        # and returned at once, then sys.exit raised SystemExit *inside the first cleanup's
        # kill loop*, abandoning every process it had not reached yet (measured: 83-124
        # orphaned federates out of 201). Cleanup is the last thing this process does, so
        # there is nothing left worth interrupting.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        print(f"\nReceived signal {signum}. Shutting down scenario (further interrupts ignored)...")
        self._emergency_cleanup()
        sys.exit(128 + signum)

    def _emergency_cleanup(self, success= False):
        """
        Emergency cleanup function - terminates all subprocesses.
        
        This function is called on exit, signal reception, or exceptions.
        It ensures all federate and broker processes are properly terminated
        and temporary files are cleaned up.
        
        Uses a lock to ensure cleanup runs only once.
        """
        with self._cleanup_lock:
            if self._cleanup_done:
                return
                
            self._cleanup_done = True
            self.metrics['cleanup_start'] = datetime.now()
            self.logger.info("Emergency cleanup: Terminating all subprocesses...")
        
        # Kill all federate processes
        for process in getattr(self, 'federate_processes', []):
            if process and process.poll() is None:  # Still running
                try:
                    if hasattr(process, 'pid'):
                        self.logger.info(f"Terminating federate process PID: {process.pid}")
                        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                        
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            self.logger.warning(f"Force killing federate process PID: {process.pid}")
                            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except (ProcessLookupError, OSError, AttributeError):
                    pass
        
        # Kill all broker processes
        for process in getattr(self, 'broker_processes', []):
            if process and process.poll() is None:  # Still running
                try:
                    self.logger.info(f"Terminating broker process PID: {process.pid}")
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                    
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.logger.warning(f"Force killing broker process PID: {process.pid}")
                        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass

        # Distributed SSH: sweep any lingering remote federates and close ssh
        # control masters. Wrapped internally so teardown never raises.
        self._cleanup_remote_execution()

        self.metrics['cleanup_end'] = datetime.now()
        
        # Calculate cleanup phase duration
        if 'cleanup_start' in self.metrics and self.metrics['cleanup_start']:
            cleanup_delta = (self.metrics['cleanup_end'] - self.metrics['cleanup_start']).total_seconds()
            self.metrics['phase_durations']['cleanup_duration'] = cleanup_delta
        
        # Calculate total duration
        if self.metrics['simulation_start']:
            end_time = self.metrics['cleanup_end']
            self.metrics['total_duration'] = (end_time - self.metrics['simulation_start']).total_seconds()
        
        # Delete every Redis key this run created (none carries a TTL): the config, the
        # per-machine federate lists (_spawn_remote_batches) and the dynamic catalog overrides.
        run_keys = [self.redis_key, *getattr(self, '_spawn_keys', []),
                    *getattr(self, '_override_keys', []), self.dynamic_catalog_index_key]
        if self.redis_client:
            for key in filter(None, run_keys):
                try:
                    self.redis_client.delete(key)
                except Exception as e:
                    self.logger.warning(f"Could not delete redis key {key}: {e}")

        # D3 perf: written before the prune check below so a perf.json documenting a
        # total failure (setup never got past broker/federate spawn) isn't itself pruned
        # away as "nothing but metadata.json" — its presence is exactly why the folder
        # is worth keeping in that case.
        self._write_perf_log()

        self._prune_empty_results_folder()

        if success:
            self.logger.info("Scenario execution completed successfully.")
            print("Scenario execution completed successfully.")
            print("Cleanup completed")
        else:
            self.logger.warning("Scenario execution did not complete successfully.")
            print("Scenario execution did NOT complete successfully.")
            print("Emergency cleanup completed")


        self._log_execution_summary()
        
        paths = self.logger_system.get_log_paths()
        print("\n=== LOGS AVAILABLE ===")
        print(f"Log directory: {paths['scenario_log_dir']}")
        print(f"Manager logs: {paths['manager_logs']}")
        print(f"Broker logs: {paths['broker_logs']}")
        print(f"Federate logs: {paths['federate_logs']}")

    def _setup_redis_client(self):
        """Initialize Redis client for configuration distribution."""
        try:
            redis_host = os.getenv('REDIS_HOST', 'localhost')
            redis_port = default_redis_port()
            redis_db = int(os.getenv('REDIS_DB', '0'))

            self.redis_client = RedisClient(
                host=redis_host,
                port=redis_port,
                db=redis_db,
                logger=self.logger
            )
            self.logger.info(f"✓ Redis client initialized at {redis_host}:{redis_port}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Redis client: {e}")
            self.logger.error("Redis is required for configuration distribution. Please ensure Redis is running.")
            raise RuntimeError(f"Redis initialization failed: {e}")
        
    def start_scenario(self):
        """
        Run scenario with proper subprocess management.
        
        This method sets up the federation and monitors all processes until completion
        or until an error occurs. Cleanup is always performed regardless of outcome.
        """
        self.metrics['simulation_start'] = datetime.now()
        self._simulation_start_real_time = time.time()

        # Assigned before the try so the finally's _emergency_cleanup(success=...) is
        # always bound — e.g. a SIGINT during setup triggers the signal handler's
        # sys.exit (SystemExit, caught by neither except below), which still unwinds
        # through finally.
        success = False

        try:
            # setting up scenario (scenario config, federations, brokers federates)
            self._setup_scenario()

            # Monitor federation
            self._monitor_processes() # TODO: better understand the monitoring part

            # Distributed SSH: pull each remote federate's results + logs back to the
            # manager before the run is declared complete. No-op for local scenarios.
            # Runs before the exit-code verdict below on purpose: a failed run is
            # exactly when the remote logs are needed to diagnose it.
            self._collect_remote_results()

            self.metrics['simulation_end'] = datetime.now()
            duration = (self.metrics['simulation_end'] - self.metrics['simulation_start']).total_seconds()
            self.metrics['phase_durations']['simulation_duration'] = duration

            # _monitor_processes returning means every federate exited — not that any
            # of them succeeded. Without this check a run where all federates died on
            # startup still reported "completed successfully".
            failed = self.metrics['process_counts']['federates_failed']
            if failed:
                started = self.metrics['process_counts']['federates_started']
                if self._perf_enabled:
                    self.run_metrics.perf_failure_reason = f"federate_failed:{failed}/{started}"
                raise RuntimeError(
                    f"{failed}/{started} federate(s) exited with a non-zero code — see the per-federate "
                    f"logs under {self.logger_system.scenario_log_dir}/federates/"
                )

            self.logger.info(f"Simulation completed in {duration:.3f} seconds")
            success = True

        except KeyboardInterrupt:
            self.logger.warning("\nKeyboard interrupt received. Shutting down...")
            if self._perf_enabled and not self._perf_failure_reason:
                self.run_metrics.perf_failure_reason = "keyboard_interrupt"
            success = False
        except Exception as e:
            self.logger.error(f"Scenario error: {e}")
            if self._perf_enabled and not self._perf_failure_reason:
                self.run_metrics.perf_failure_reason = f"{type(e).__name__}: {e}"[:200]
            success = False
        finally:
            # Always cleanup (but only once due to lock mechanism)
            self.logger.info("Scenario execution finished. Performing cleanup...")
            self._emergency_cleanup(success=success)

    def _setup_scenario(self):
        """
        Set up the scenario by initializing all federations. 
        """
        self.metrics['setup_start'] = datetime.now()
        self.logger.info("Setting up scenario...")

        # check RL task presence
        if self.config.reinforcement_learning_config:
            self.logger.info("Reinforcement Learning task detected in scenario configuration")
            #  this opens to 4 training possibilities :
            # 2. Training Online 
            # 3. Training Offline 
            # 4. Training Offline + Training Online 
            # All of these possibilities could be folowed by a testing part

            _run = self.config.reinforcement_learning_config.run
            if _run.train is not None:
                if _run.mode == "online":
                    self.logger.info("Setting up Online TRAINING!")
                    # modify config file adding rl agent as a federate in a new federation
                    self._modify_config_for_online_training()

                # TODO: offline training logic
                elif _run.mode == "offline":
                    self.logger.info("Starting Offline TRAINING!")
                    # do offline learning
                    self._offline_learning()

                # TODO mixed training logic
                elif _run.mode == "mixed":
                    self.logger.info("Starting Mixed training loop (Offline + Online)...")
                    # do offline learning
                    self._offline_learning
                    # prepare config for online training
                    self._modify_config_for_online_training()

                else:
                    self.logger.warning(f"Unknown run mode specified: {_run.mode}. Proceeding without training.")

            # ******************+TESTING PART****************** TODO
            if _run.test is not None:
                self.logger.info("Setting up TESTING !")
                self._modify_config_for_testing() # TODO: this method should modify the config in a way that the trained agent is loaded and ready to be tested in the co-simulation execution, we can have different testing modalities here as well (e.g. deterministic, stochastic, with or without rendering, etc.)
                
            

            # run normal scenario setup with new config file
            self._setup_classic_scenario() # this will start the co-simulation with the new config that includes the RL agent as a federate, the RL agent will then start its online training loop and interact with the environment during the co-simulation execution

        # THIS is the setup section for normal co-simulation (plain no RL or other sovrastructures) 
        else:
            self.logger.info("No Reinforcement Learning task detected in scenario configuration, proceeding with standard setup")
            self._setup_classic_scenario()

        


        # metrics and logging
        self.metrics['setup_end'] = datetime.now()
        setup_duration = (self.metrics['setup_end'] - self.metrics['setup_start']).total_seconds()
        self.metrics['phase_durations']['setup_duration'] = setup_duration
        self.logger.info(f"Scenario setup completed in {setup_duration:.3f} seconds")
    
    def _prune_empty_results_folder(self):
        """Drop this run's results dir if nothing but the metadata stub ever landed in it.

        `_setup_results_folder` creates the directory and writes `metadata.json` during
        setup, before a single federate runs — so every failed run used to leave behind a
        results directory containing only that stub, and a scenario debugged over N attempts
        accumulated N of them. Only ever removes a directory holding nothing but
        `metadata.json`: any real result file makes this a no-op. Never raises — cleanup
        must not fail over housekeeping.
        """
        results_dir = getattr(self, '_results_dir', None)
        if not results_dir or not os.path.isdir(results_dir):
            return
        try:
            leftovers = [
                os.path.join(root, f)
                for root, _dirs, files in os.walk(results_dir) for f in files
            ]
            if all(os.path.basename(f) == 'metadata.json' for f in leftovers):
                shutil.rmtree(results_dir, ignore_errors=True)
                self.logger.info(f"Removed empty results folder (run produced no results): {results_dir}")
        except Exception as e:
            self.logger.debug(f"Could not prune results folder {results_dir}: {e}")

    def _setup_results_folder(self):
        repo_root = Path(__file__).resolve().parents[2]
        results_dir = str(repo_root / "results")
        sim_id = self.simulation_id[-15:]
        scenario_results_dir = os.path.join(results_dir, self.scenario_name, sim_id)
        os.makedirs(scenario_results_dir, exist_ok=True)
        # Remembered so cleanup can drop this directory again if the run never wrote any
        # results into it (see _prune_empty_results_folder).
        self._results_dir = scenario_results_dir
        # scenario_metadata = {} to be filled
        # TODO enrich medatada
        scenario_metadata = {
            "scenario_name": self.scenario_name,
            "simulation_id": self.simulation_id,
            "start_date": self.start_time.isoformat(),
            "end_date": self.end_time.isoformat(),
            "duration_seconds": self.duration_time,
        }
        with open(os.path.join(scenario_results_dir, 'metadata.json'), 'w') as f:
            json.dump(scenario_metadata, f, indent=4)
        for federation_name, federation_conf in self.config.federations.items():
            federation_result_dir = os.path.join(scenario_results_dir, federation_name)
            os.makedirs(federation_result_dir, exist_ok=True)
        
    def _rl_builder(self):
        return self._sync_planner().rl_builder()

    def _offline_learning(self):
        self._rl_builder()._offline_learning()

    def _create_RL_federation(self):
        self._rl_builder()._create_RL_federation()

    def _modify_config_for_testing(self):
        rl = self._rl_builder()
        rl._modify_config_for_testing()
        self.end_time = rl.end_time

    def _modify_config_for_online_training(self):
        rl = self._rl_builder()
        rl._modify_config_for_online_training()
        self.end_time = rl.end_time

    def _setup_classic_scenario(self):
        # Set up of timings, Synchronization variables
        self._scenario_setup_timing_vars()
        # Initialize all federation and start the processes Spawn
        # This also automatically starts the co-simulation
        # 2 options - local or multi computer
        self._setup_results_folder()
        # Distributed SSH spawning: verify + deploy to remote machines before any
        # broker/federate process starts locally. No-op for fully local scenarios.
        self.launcher._setup_remote_execution()
        # if self.config.multi_computer and self.config.multi_computer_config:
        #     self._setup_multi_computer_scenario() # TODO:  OLD replaced in remote execution multi computer must be implemented
        #else:
        # Resolve broker/core/protocol settings for every federation and propagate
        # them to each federate's core, so the YAML can be minimal (defaults filled
        # in) or fully explicit (validated for consistency) without ever producing
        # a broken HELICS wiring (mismatched protocols, missing broker addresses,
        # clashing ports/core names, wrong federate counts, ...).
        self.brokers._normalize_broker_and_core_configs()
        # Automatically add a main (hierarchy) broker when there is more than one
        # federation, so federations can talk to each other (e.g. the RL case).
        # (for now with this method only 2 level hierarchy is supported)
        if self._hierarchy_broker_config is not None:
            if self._perf_enabled:
                _t0 = time.time()
            self.brokers._start_local_hierarchy_broker(self._hierarchy_broker_config)
            if self._perf_enabled:
                self._perf['broker_setup_s'] += time.time() - _t0
        # uploading config for all federates
        self._upload_config_on_redis()
        self._enrich_dynamic_catalog_metadata()
        self._assert_catalog_ready()
        for federation_name, federation in self.config.federations.items():
            self.launcher._setup_local_federation(federation_name, federation)
        # Remote federates were only queued (by _create_federate ->
        # _create_remote_federate) above: this is where they actually spawn, one ssh
        # supervisor per machine, since a machine's federates can span federations.
        # No-op when the scenario is fully local.
        if self._perf_enabled:
            _t0 = time.time()
        self.launcher._spawn_remote_batches()
        if self._perf_enabled:
            self._perf['federate_spawn_s'] += time.time() - _t0

    def _setup_multi_computer_scenario(self):
        """
        Set up scenario for multi-computer execution.
        TODO: this is a placeholder for the multi-computer setup logic, which may involve SSH connections, remote command execution, and distributed configuration management.
        """
        self.logger.info("Setting up multi-computer scenario...")
   
    def _sync_planner(self):
        return SyncPlanner(self.config, self.logger, self.start_time, self.end_time, engine_of=self._federate_engine)

    def _scenario_setup_timing_vars(self):
        planner = self._sync_planner()
        try:
            planner._scenario_setup_timing_vars()
        finally:  # the planner sets these before it can raise (cycle check)
            self.duration_time = planner.duration_time
            self.min_real_period = planner.min_real_period

    def _federate_engine(self, federate):
        """``user_defined.fmu_engine`` of the federate's model (scenario over catalog), '' if none."""
        mc = getattr(federate, 'model_configs', None)
        if mc is None or getattr(mc, 'instantiation', None) is None:
            return ''
        name = mc.instantiation.model_name
        if self.redis_client is None:  # timing setup runs before the main Redis connection
            self._setup_redis_client()
        catalog_index = self.redis_client.get_json("catalog:index") or {}
        category = next((c for c, names in catalog_index.items() if name in names), None)
        doc = self.redis_client.get_json(f"catalog:{category}:{name}") or {} if category else {}
        engine = (mc.user_defined or {}).get('fmu_engine', (doc.get('user_defined') or {}).get('fmu_engine'))
        return str(engine or '').lower()

    def stop_federation(self):
        """
        Manually stop the federation.
        
        This method can be called to explicitly stop the federation
        and cleanup all resources.
        """
        print("Stopping federation...")
        self._emergency_cleanup()

    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures cleanup."""
        self._emergency_cleanup()
        return False  # Don't suppress exceptions

    def debug_cleanup(self):
        """
        Explicit cleanup method for debugging sessions.
        Call this manually if needed during debugging.
        """
        print("Debug cleanup requested...")
        self._emergency_cleanup()
        
    def get_running_processes(self):
        """
        Get status of all managed processes for debugging.
        """
        status = {
            'brokers': [],
            'federates': []
        }
        
        # Check all broker processes
        for i, process in enumerate(self.broker_processes):
            status['brokers'].append({
                'index': i,
                'pid': process.pid if process.pid else None,
                'running': process.poll() is None
            })
        
        # Check all federate processes
        for i, process in enumerate(self.federate_processes):
            status['federates'].append({
                'index': i,
                'pid': process.pid if process.pid else None,
                'running': process.poll() is None
            })
        
        return status







def main(scenario_name):
    """Entry point: run the named scenario (from src/scenarios/) end-to-end via ScenarioManager."""
    try:
        print("Scenario Manager - starting SETUP phase")
        with ScenarioManager(scenario_name) as manager:
           
            manager.start_scenario()

            # Debug: Check what's running
            status = manager.get_running_processes()
            print(f"\nCompleted! Final status: {len(status['brokers'])} brokers, {len(status['federates'])} processes") #this is the count of processes not federates it coincide only on local machine

            # Show final metrics
            metrics = manager.get_execution_metrics()
            if metrics.get('total_duration'):
                print(f"Federation completed in {metrics['total_duration']:.3f} seconds")

            # Show phase durations if available
            phase_durations = metrics.get('phase_durations', {})
            if phase_durations:
                print("\nPhase breakdown:")
                for phase, duration in phase_durations.items():
                    if duration:
                        print(f"   {phase}: {duration:.3f}s")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    # All processes (including multiple brokers) are cleaned up automatically
