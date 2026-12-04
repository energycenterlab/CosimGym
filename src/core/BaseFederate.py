"""
BaseFederate.py

Base class for HELICS federates in the Cosim_gym framework, managing communication and simulation steps.

Author: Pietro Rando Mazzarino
Email: pietro.randomazzarino@polito.it
Organization: EC-Lab Politecnico di Torino
created: 2026-03-17

"""
import importlib
import json
import math
import os
import sys
import time
import pprint
from pathlib import Path
# isort: off — numpy must load libstdc++ before helics, see docs/KNOWN_ISSUES.md #7
import numpy as np  # noqa: F401
import helics as h
# isort: on
from abc import ABC, abstractmethod
sys.path.append('src/')
from datetime import datetime, timedelta
from utils.config_dataclasses import FederateConfig, StartupSyncConfig
from models.model_catalog.ModelCatalog import ModelCatalog, ModelMetadata, InterfaceType
from models.model_catalog.RedisCatalog import RedisCatalog
from utils.async_storage import AsyncStorageWriter
from utils.parquet_storage import ParquetStorageWriter
from utils.ports import mqtt_port
from adapters.mqtt_adapter import MqttAdapter
from core.override_registry import OverrideRegistry
from core.reset_timeline import ResetTimeline
from core.parallel_executor import ParallelModelExecutor

RL_AGENT_PREFIX = 'rl_agent/'  # HELICS key prefix of the RL agent federate (rl_setup names it 'rl_agent')
pp = pprint.PrettyPrinter(indent=4)

# TODO make an abstract class for base federate and change the name of this one as simplefederate
class BaseFederate():
    """
    Base class for all HELICS federates.
    
    This class provides the basic structure and lifecycle methods
    that all federates must implement. Concrete federate classes
    should inherit from this class and override the specific methods.
    
    Attributes:
        name (str): The name of the federate
        helics_federate: The HELICS federate instance (initialized in subclasses)
    """
    
    def __init__(self, name: str, config: FederateConfig, logger=None, sim_id=None, federation_name=None):
        """
        Initialize the base federate.
        
        Args:
            name (str): The name of the federate
        """
        self.name = name
        self.config = config
        self.logger = logger
        self.federate = None
        self.meta_data = None
        self.simulation_id = sim_id
        self.federation_name = federation_name
        self.entities = [] # list with dict [{"entity_name": entity_object}]
        self.catalog = RedisCatalog(logger=self.logger)
        
        # connection handles
        self.pubs = []
        self.subs = []
        self.eps = []

        # data exchange structures
        self.inputs = {}
        self.outputs = {}
        self._last_input_meta = {}
        self._deferred_inputs = {}

        # storage buffer — real train/test-partitioned structure is built by
        # initialize_storage() once entities exist; empty until then.
        self.storage = {}
        self.batch_size = self.config.memory_config.batch_size
        self._async_storage_writer = None  # lazily created only when memory_config.sink == 'parquet'
        self._parquet_storage_writer = None

        # lazily created on first use only if config.streaming.stream is enabled
        self._stream_adapter = None

        # D3 perf instrumentation (scaling-study CONTRACT.md): a single cheap env check
        # at this boundary. When disabled, every other perf hook in this class is a
        # no-op `if self._perf_enabled:` guard — no time.time() calls, no list growth,
        # no file writes. This federate is a separate subprocess from ScenarioManager,
        # so it cannot observe per-tick timing directly; instead it records its own
        # tick times/readiness here and writes a JSON fragment (run()) into the same
        # results dir + rsync channel store_local_file() already uses. ScenarioManager
        # collects every federate's fragment post-run and reduces them into one
        # results/<scenario>/<sim_id>/perf.json (see ScenarioManager._write_perf_log).
        self._perf_enabled = os.environ.get('COSIM_PERF_LOG') == '1'
        if self._perf_enabled:
            self._perf_tick_times = []
            self._perf_ready_at = None
            self._perf_first_tick_start = None
            self._perf_last_tick_end = None

        # lazily created on first use only if config.override_enabled is set (M4 digital-twin overrides)
        self._override_registry = None

        # set up (if parallel_execution is enabled in model_configs.instantiation) by
        # _setup_parallel_executor() during initialize(); stays None otherwise.
        self.parallel_executor = None


        # co.simualtion time management
        self.start_time = datetime.fromisoformat(self.config.timing_configs.start_time)
        self.end_time = datetime.fromisoformat(self.config.timing_configs.end_time)
        self.stop_time = self.config.timing_configs.time_stop
        self.time_period = self.config.timing_configs.time_period
        self.real_period = self.config.timing_configs.real_period
        self.offset = self.config.timing_configs.time_offset
        # changing state variables for timing
        self.date_time = self.start_time  # keeps track of simulation evolution with datetime format (real wolrd time)
        self.time_granted = 0.0  # time logic for helics it is granted_time + time_period
        self.ts = 0  # counter of the number of steps done
        self.startup_sync = self.config.startup_sync or StartupSyncConfig()

        self._timeline = None
        # rl specific variables only for normal federates
        if not self.config.rl_task:
            self.mode = self.config.rl_config.get('mode', 'test') #TODO should passs the mode from unique point ScenarioManager
            self.episode_length = self.config.rl_config.get('episode_length', None) if self.config.rl_config else None
            self.n_episodes = self.config.rl_config.get('n_episodes', None) if self.config.rl_config else None
            self.reset_type = self.config.rl_config.get('reset_type', None) if self.config.rl_config else None
            self.reset_length = self.config.rl_config.get('reset_period', None) if self.config.rl_config else None
            self.rolling_window = self.config.rl_config.get('rolling_window', None) if self.config.rl_config else None
            self.episode_count = 0  
            self.reset_count = 0
            sched = (self.config.rl_config or {}).get('reset_schedule')
            # S6b: the planner's reset windows, executed tick by tick (None = legacy tick-count reset below)
            self._timeline = ResetTimeline(sched) if sched and 'windows' in sched else None
            # Resets that fire during training: one every reset_length ticks while the
            # mode is still 'train' (the last one lands on the train/test boundary).
            self.n_resets_train = 0
            if (self.mode == 'train' and self.reset_type not in (None, 'none') and self.reset_length
                    and self.episode_length and self.n_episodes):
                self.n_resets_train = self.n_episodes * self.episode_length // self.reset_length

    def initialize(self):
        """
        Initialize the federate.
        
        This method should be overridden by concrete federate classes
        to implement specific initialization logic, including HELICS
        federate creation and configuration.
        """
        self.logger.info(f'federate {self.name} initialization')
        self.federate = self._register_federate()
        self.entities = self._register_entities()
        self.inputs = {mod['id']:{} for mod in self.entities}
        self.outputs = {mod['id']:{} for mod in self.entities}
        self._deferred_inputs = {mod['id']: {} for mod in self.entities}
        self.pubs, self.subs, self.eps = self._register_connections()
        self.initialize_storage()  # Set up storage structure based on entities and config
        self._setup_parallel_executor()

        self.logger.info(f'federate {self.name} initialized')

    def _setup_parallel_executor(self):
        """Spin up the persistent worker-process pool if the scenario YAML
        opted into parallel_execution for this federate's model instances.
        No-op for federates without model_configs (e.g. RL/interface federates
        that don't declare an instantiation block)."""
        self.parallel_executor = None
        model_configs = self.config.model_configs
        if not model_configs or not model_configs.instantiation.parallel_execution:
            return

        # Digital-twin PARAMETER/OUTPUT overrides (M4) rely on the model copies
        # living in *this* process actually stepping each tick (update_storage()
        # reads model.state.parameters from those copies, and _apply_param_overrides
        # mutates them directly). In parallel mode the real stepping happens inside
        # worker processes on separate model copies, so overrides would silently
        # have no effect. Refuse rather than fail quietly.
        if self.config.override_enabled:
            raise NotImplementedError(
                f"Federate '{self.name}': parallel_execution=True together with "
                "override_enabled=True is not supported — digital-twin param/output "
                "overrides act on the main process's model copies, which never step "
                "when parallel_execution is on."
            )

        if getattr(self.config, 'type', None) == 'rl':

            # TODO : for now OK, need in future to understand how to deal with multi agents from one side and from the other even with single agent how to deal wit multiple parallel execution of the env to speed up experience collection
            raise NotImplementedError(
                f"Federate '{self.name}': parallel_execution is not supported for "
                "type: rl federates (RLFederate drives a single agent/env, not a "
                "shardable pool of stateless-to-parallelize model instances)."
            )

        entity_ids = [entity['id'] for entity in self.entities]
        max_workers = model_configs.instantiation.max_parallel_workers
        self.parallel_executor = ParallelModelExecutor(
            build_spec=self._model_build_spec,
            entity_ids=entity_ids,
            max_workers=max_workers,
            logger=self.logger,
        )
        self.parallel_executor.start()

    def initialize_storage(self):
        '''
        Initialize the storage buffer based on the entities and their inputs/outputs.
        Storage is partitioned by mode (train / test) so that timeseries
        recorded during training are kept separate from testing.
        '''
        self.storage = {
            'train': self._create_storage_partition(),
            'test': self._create_storage_partition(),
        }

    def _create_storage_partition(self):
        """Create one empty storage partition (used for both train and test)."""
        partition = {
            'inputs': {},
            'outputs': {},
            'params': {},
            'time': [],
        }
        memory_items = self.config.memory_config.attrs

        if memory_items == 'all':
            for entity in self.entities:
                entity_id = entity['id']
                partition['inputs'][entity_id] = {var: [] for var in entity['object'].state.inputs.keys()}
                partition['outputs'][entity_id] = {var: [] for var in entity['object'].state.outputs.keys()}
                partition['params'][entity_id] = {var: [] for var in entity['object'].state.parameters.keys()}
        else:
            for entity in self.entities:
                entity_id = entity['id']
                partition['inputs'][entity_id] = {var: [] for var in entity['object'].state.inputs.keys() if var in memory_items}
                partition['outputs'][entity_id] = {var: [] for var in entity['object'].state.outputs.keys() if var in memory_items}
                partition['params'][entity_id] = {var: [] for var in entity['object'].state.parameters.keys() if var in memory_items}

        return partition

    def _register_federate(self):
        """
        Register the federate with HELICS.
        
        This method should be overridden by concrete federate classes
        to implement specific registration logic, including HELICS
        federate registration.
        """
        self.logger.info(f'federate {self.name} registration')
        self.logger.info(f'config: {pp.pformat(self.config)}')
        
        # create fedInfo *****
        fedInfo = h.helicsCreateFederateInfo()
        setattr(fedInfo, 'name', self.name)
        core_name = self.config.core_name if self.config.core_name else self.name+'_core'
        self.logger.debug(f'CORE NAME: {core_name} - CORE TYPE: {self.config.core_type}')
        setattr(fedInfo, 'core_name', core_name)
        setattr(fedInfo, 'core_type', self.config.core_type)

        # set broker informations
        if self.config.broker_address:     
            h.helicsFederateInfoSetBroker(fedInfo, self.config.broker_address)
            self.logger.info(f"Using broker address: {self.config.broker_address}")

            address = self.config.broker_address.split(':')[0]
            port = self.config.broker_address.split(':')[1] 
            h.helicsFederateInfoSetBroker(fedInfo, address)
            h.helicsFederateInfoSetBrokerPort(fedInfo, int(port))
        else:
            self.logger.warning("No broker address specified in config! This works only for single federation with zmq. If nto need to specify a broker address.")
        
        # Set timing configurations if provided
        timing_configs = self.config.timing_configs
        if timing_configs:
            period = float(timing_configs.time_period) if timing_configs.time_period is not None else 1.0
            delta = (
                float(timing_configs.time_delta)
                if getattr(timing_configs, "time_delta", None) is not None
                else period
            )
            offset = float(timing_configs.time_offset) if timing_configs.time_offset is not None else 0.0
            h.helicsFederateInfoSetTimeProperty(fedInfo, h.helics_property_time_period, period)
            h.helicsFederateInfoSetTimeProperty(fedInfo, h.helics_property_time_offset, offset)
            h.helicsFederateInfoSetTimeProperty(fedInfo, h.helics_property_time_delta, delta)
            if getattr(timing_configs, "rt_lag", None) is not None:
                h.helicsFederateInfoSetTimeProperty(fedInfo, h.helics_property_time_rt_lag, float(timing_configs.rt_lag))
            if getattr(timing_configs, "rt_lead", None) is not None:
                h.helicsFederateInfoSetTimeProperty(fedInfo, h.helics_property_time_rt_lead, float(timing_configs.rt_lead))

            self.logger.debug(f'Setting federate timing configs: {pp.pformat(timing_configs)}')
        else:
            self.logger.warning('No timing_configs found in config, using default period of 1.0 seconds')
            setattr(fedInfo, 'period', 1.0)
        
        # create the federate and set timings and flags
        fed = h.helicsCreateCombinationFederate(self.name, fedInfo)

        # Route HELICS internal log messages into our Python logger.
        # helics-python uses cffi: the callback must be wrapped with ffi.callback
        # and kept alive (stored on self) to prevent garbage collection.
        def _helics_log_callback(loglevel, identifier, message, user_data):
            # HELICS levels: 0=no_print,1=error,2=warning,3=summary,4=connections,
            #                5=interfaces,6=timing,7=data,8=debug,9=trace
            # identifier and message arrive as cffi char* — decode them first
            try:
                id_str  = h.ffi.string(identifier).decode('utf-8', errors='replace') if identifier != h.ffi.NULL else ''
                msg_str = h.ffi.string(message).decode('utf-8', errors='replace')    if message    != h.ffi.NULL else ''
            except Exception:
                id_str, msg_str = '', ''
            if loglevel <= 1:
                self.logger.error(f"[HELICS] {id_str}: {msg_str}")
            elif loglevel == 2:
                self.logger.warning(f"[HELICS] {id_str}: {msg_str}")
            elif loglevel == 3:
                self.logger.info(f"[HELICS] {id_str}: {msg_str}")
            else:
                self.logger.debug(f"[HELICS] {id_str}: {msg_str}")

        # Wrap as cffi callback and store on self so it is not garbage-collected
        self._helics_log_cb = h.ffi.callback("void(int, char *, char *, void *)", _helics_log_callback)
        h.helicsFederateSetLoggingCallback(fed, self._helics_log_cb, h.ffi.NULL)
        #  TODO other timings properties make. a general time properties setter (both TIME_ and INT_ ) need to change namings in yaml
        
        # set the flags
        flags = self.config.flags
        if flags:
            for flag_name, flag_value in flags.model_dump().items():
                flag_name = 'HELICS_FLAG_{}'.format(flag_name.upper())
                fed.flag[getattr(h, flag_name)] = flag_value
        else:
            self.logger.warning("Federate Flags in yaml config file are empty!\n")
 
        self.logger.debug(f"Federate class variables: \n{pp.pformat(fed.__dict__)}")

        return fed

    def _register_entities(self):
        model_configs = self.config.model_configs 
        self.logger.debug(f"Model configs: {pp.pformat(model_configs)}")
        model_configs.time_step = self.config.timing_configs.real_period # add the real period to the model configs
        model_configs.time_stop = self.config.timing_configs.time_stop # add the simulation stop time to model configs
        model_configs.start_time = self.config.timing_configs.start_time # add the simulation start time to model configs
        model_configs.end_time = self.config.timing_configs.end_time # add the simulation end time to model configs
        model_configs.real_period = self.config.timing_configs.real_period # add the real period to model configs
        model_configs.initial_span_ticks = self._next_span()
        model_configs.inputs , model_configs.outputs= self.input_output_names() 
        self.logger.debug(f"Updated Model configs: {pp.pformat(model_configs)}")
        
        # Info for Instantiation of model class 
        model_name_catalog = model_configs.instantiation.model_name
        model_metadata=self.catalog.get_model_metadata(model_name_catalog)
        script = model_metadata.module_path
        class_name = model_metadata.class_name
        self.logger.debug(f"Model metadata for '{model_name_catalog}': {pp.pformat(model_metadata)}")
        # inputs, outputs = self.input_output_names()

        # Stash the exact construction recipe (module_path, class_name, metadata,
        # model_configs) so ParallelModelExecutor can rebuild the same model
        # instances from scratch inside worker processes (live model objects are
        # not reliably picklable — they hold a logger).
        self._model_build_spec = (script, class_name, model_metadata, model_configs)

        entities = []
        for i in range(model_configs.instantiation.n_instances):
            # model_name = f"{self.name}.{prefix}-{i}"
            model_name = f'{self.name}.{i}'
            entity={}
            module = importlib.import_module(script)
            model_class = getattr(module, class_name)
            entity['id'] = model_name
            entity['object'] = model_class(model_name, model_metadata, model_configs, self.logger)
            entities.append(entity)

        self.logger.info(f"Registered entities: {pp.pformat(entities)}")
        self._report_simulation_horizons(entities)
        return entities

    def _report_simulation_horizons(self, entities):
        """Log the simulation horizons in play, and warn when they disagree.

        A model that declares ``max_sim_time`` restarts on its own clock, which
        then runs behind federation time. Anything feeding it has to restart at
        the same moment or it drifts out of phase - a schedule model still running
        in February while the building it feeds has restarted in January. Models
        stay in step by declaring the same horizon, so a mismatch inside one
        federate is worth saying out loud.
        """
        horizons = {
            entity['id']: getattr(entity['object'], 'max_sim_time', None)
            for entity in entities
        }
        declared = {h for h in horizons.values() if h}
        if not declared:
            return
        for entity_id, horizon in horizons.items():
            if horizon:
                self.logger.info(
                    f"Model '{entity_id}' declares a {horizon}s simulation horizon "
                    f"and will be restarted every {horizon / self.real_period:.0f} steps"
                )
        if len(declared) > 1 or any(h is None for h in horizons.values()):
            self.logger.warning(
                f"Federate '{self.name}' mixes models with different simulation horizons "
                f"({horizons}). Models that restart on different cycles drift out of phase "
                "with each other: give every time-dependent model in the federation the same "
                "max_sim_time, or none at all."
            )

    def input_output_names(self):
        ''' this small methods returns the list of inputs and outputs names for the models, it only consider pub/sub not endpoints for now'''
        pubs = [p.key for p in self.config.connections.publishes]
        subs = [s.key for s in self.config.connections.subscribes]
        # eps = self.config.get('endpoints', []) TODO understand how to manage eps for input output names
        return subs, pubs
    
    def _register_connections(self):
        pubs=[]
        subs=[]
        eps=[]

        for mod in self.entities:
            pub = self._register_pubs(mod)
            # self.logger.debug(f"Registered publications for {mod['id']}: {pp.pformat(pub)}")
            sub = self._register_subs(mod)
            # self.logger.debug(f"Registered subscriptions for {mod['id']}: {pp.pformat(sub)}")
            ep = self._register_eps(mod)
            # self.logger.debug(f"Registered endpoints for {mod['id']}: {pp.pformat(ep)}")

            pubs.extend(pub)
            subs.extend(sub)
            eps.extend(ep)
        
        self.logger.info(f"All registered publications: {pp.pformat(pubs)}")
        self.logger.info(f"All registered subscriptions: {pp.pformat(subs)}")
        self.logger.info(f"All registered endpoints: {pp.pformat(eps)}")

        return pubs, subs, eps 

    def _register_pubs(self, mod):
        pubs = []
        for pub_var in self.config.connections.publishes:
            pub = {}
            pub['entity_name'] = mod['id']
            pub['topic'] = mod['id'] + f"/{pub_var.key}"
            pub['pubid'] = self.federate.register_global_publication(pub['topic'], kind=pub_var.type, units=pub_var.units)
            pubs.append(pub)
        return pubs
    
    def _register_subs(self, mod):
        subs = []
        for sub_var in self.config.connections.subscribes:
            sub = {}
            sub['entity_name'] = mod['id']
            sub['topic'] = mod['id'] + f"/{sub_var.key}"
            sub['subid'] = self.federate.register_global_input(sub['topic'], kind=sub_var.type, units=sub_var.units)
            sub['causality'] = self._normalize_subscription_causality(getattr(sub_var, 'causality', None))
            sub['staged'] = bool(getattr(sub_var, 'staged', False))  # decided by SyncPlanner, never derived here
            
            assert sub_var.targets, f"Subscription '{sub_var.key}' has no target specified!"
            
            # case in which each model instance receive data from different topics (e.g. multiple model instances or different federates)
            if isinstance(sub_var.targets, dict):
                target_list = sub_var.targets.get(str(mod['id'].split('.')[-1]), [])
            else:
                target_list = sub_var.targets

            if len(target_list) > 1:
                # Get multi_input_handling value with fallback logic
                self.logger.debug(f'sub_var: {sub_var}')
                if hasattr(sub_var, 'multi_input_handling') and sub_var.multi_input_handling:
                    multi_input_handling_config = sub_var.multi_input_handling
                else:   
                    multi_input_handling_config = 'sum'
                    self.logger.warning(f"Multiple targets found for subscription '{sub_var.key}' but no multi_input_handling specified. Defaulting to SUM.")

                
                if isinstance(multi_input_handling_config, dict):
                    instance_id = str(mod['id'].split('.')[-1])
                    if instance_id not in multi_input_handling_config:
                        self.logger.warning(f"Multi input handling method for instance '{instance_id}' not specified. Defaulting to SUM.")
                        multi_input_handling = 'sum'
                    else:
                        multi_input_handling = multi_input_handling_config[instance_id]
                else:
                    multi_input_handling = multi_input_handling_config
                
                # Set the flag for multi input handling
                val = h.helicsGetOptionValue(multi_input_handling)
                h.helicsInputSetOption(sub['subid'], h.HELICS_HANDLE_OPTION_MULTI_INPUT_HANDLING_METHOD, val)

    
            self.logger.debug(f"Subscription '{sub['topic']}' targets: {target_list}")
            for target in target_list:
                # sub['subid'].add_target(target)
                self.logger.debug(f"Adding target '{target}' to subscription '{sub['topic']}'")
                h.helicsInputAddTarget(sub['subid'], target)

            sub['targets'] = list(target_list)
            subs.append(sub)
            self.logger.debug(f"class_variables from subid {sub['subid'].__dict__}")

        return subs
            
    def _register_eps(self, mod):
        return []  # TODO implement endpoint registration

    def run(self):
        """
        Run the main federate logic.
        
        This method should be overridden by concrete federate classes
        to implement the main simulation/computation logic of the federate.
        """
        # Values published before EnterExecutingMode reach every peer at the barrier; published after it they
        # arrive one grant later and the startup sync below would read the HELICS sentinel (-1e49).
        h.helicsFederateEnterInitializingMode(self.federate)
        self._publish_init_state()
        h.helicsFederateEnterExecutingMode(self.federate)
        self.logger.info(f'Federate {self.name} entered executing mode. Start simulation at datetime: {self.start_time} - Stop time: {self.stop_time}')
        self.logger.info(f'Federate will perform a total number of steps: {self.stop_time}, with a realWolrd frequency of: {self.real_period} s and a simulation frequency of {self.time_period}')
        self.time_granted = 0.0
        self.ts = 0

        self._enforce_startup_input_sync()
        # TODO: unclear whether the first time-advance request should target step 0 or step 1 (self.ts starts at 0)

        # D3 perf: this federate is "ready" once startup sync completes, right before the
        # tick loop starts — this is the timestamp ScenarioManager maxes across every
        # federate's fragment to derive setup_s (scenario start -> all federates ready).
        if self._perf_enabled:
            self._perf_ready_at = time.time()

        try:
            while self.ts < self.stop_time:
                if self._perf_enabled:
                    _perf_tick_t0 = time.time()

                self.logger.info('=======================================================================================================================')
                # request time
                self.request_time_advance()

                # get inputs
                self._apply_deferred_inputs()
                self._receive_inputs()

                self._apply_param_overrides() # opt-in digital-twin PARAMETER override (config.override_enabled)

                # update models & do step & get outputs
                if self._timeline is not None:
                    self._tick_models()
                elif self.parallel_executor is not None:
                    # Heavy per-instance step() compute is fanned out to persistent
                    # worker processes; the main process's model copies (self.entities)
                    # are NOT stepped here. update_storage() below still reads
                    # model.state.parameters from those copies for the params partition —
                    # that's fine only because _setup_parallel_executor() refuses
                    # override_enabled, so parameters stay static (never mutated) while
                    # parallel_execution is on.
                    self.outputs = self.parallel_executor.step(self.ts, self.inputs)
                else:
                    for entity in self.entities:
                        model = entity['object']
                        self.outputs[entity['id']] = model._step(self.ts, self.inputs[entity['id']])


                # publish outputs
                if self._timeline is None:
                    self._publish_outputs()


                #self._reset_on_horizon() # NO longer need it is done in the base_model
                self._reset() # check if reset is needed at the end of the step to manage the reset of the federate in case of training, this is because usually after the reset i want to publish the new initial conditions to let other federates receive them and then request time advance to start the new episode with the new initial conditions



                # upate storage
                self.update_storage() # TODO i want the flushing to a be a routine that is not coded here but embeded beacuse this is the method that will be overridden by other types of federates

                self._stream_outbound() # opt-in MQTT mirror of this step's inputs/outputs (config.streaming.stream)

                if (self.mode == 'train' and not (self._timeline and self._timeline.windows)
                        and self.episode_length is not None and self.ts > 0 and self.ts % self.episode_length == 0):
                    self._track_episodes() #TODO track the episodes and manage the end of episode conditions, this should be called at the end of the step after the reset to update the episode count and manage the end of episode conditions like setting a flag in the outputs or something like that, this is for now a simple episode tracking based on the number of steps but in the future it could be more complex and depend on specific conditions on the outputs or inputs

                if self._perf_enabled:
                    _perf_tick_t1 = time.time()
                    self._perf_tick_times.append(_perf_tick_t1 - _perf_tick_t0)
                    if self._perf_first_tick_start is None:
                        self._perf_first_tick_start = _perf_tick_t0
                    self._perf_last_tick_end = _perf_tick_t1

            # flush remaining storage at the end of the simulation
            if self._async_storage_writer is not None:
                self._async_storage_writer.close()  # drain remaining queued rows first (no data loss)
                self._parquet_storage_writer.close()  # finalize (close) the per-mode Parquet file(s)
            self.store_local_file() # TODO store the local file with the storage data, this is for testing purpose and will be substituted by the flushing to the database8
            if self._perf_enabled:
                self._write_perf_fragment(failure_mode=None)
        except Exception as e:
            if self._perf_enabled:
                # Best-effort: write whatever tick data was collected so far, tagged with
                # the failure. D2's own external failure detection is authoritative; this
                # is just so a partial run still leaves a diagnosable fragment behind.
                self._write_perf_fragment(failure_mode=f"{type(e).__name__}: {e}"[:200])
            raise
        finally:
            # Guarantee worker processes are shut down on every exit path: normal
            # completion, an exception propagating out of the loop above, or a
            # KeyboardInterrupt/SIGTERM (also caught by the executor's own signal
            # handlers/atexit — close() is idempotent so calling it again here is safe).
            if self.parallel_executor is not None:
                self.parallel_executor.close()

    def _write_perf_fragment(self, failure_mode):
        """D3 perf instrumentation: write this federate's own tick-timing fragment.

        Written into the same per-federate results dir (`_results_base_dir()`) that
        `store_local_file()` already uses — for distributed federates that directory is
        already rsync'd back to the manager by `ScenarioManager._collect_remote_results`,
        so reusing it means no new transport is needed. ScenarioManager cannot see
        per-tick timing directly (this federate is a separate subprocess), so it globs
        every federate's fragment after the run and reduces them into one perf.json.
        Only ever called when COSIM_PERF_LOG=1; never raises (perf logging must not
        break a simulation run that otherwise completed or failed cleanly).
        """
        try:
            base_dir = self._results_base_dir()
            os.makedirs(base_dir, exist_ok=True)
            fragment = {
                "federate": self.name,
                "federation": self.federation_name,
                "ready_at": self._perf_ready_at,
                "first_tick_start": self._perf_first_tick_start,
                "last_tick_end": self._perf_last_tick_end,
                "n_ticks": len(self._perf_tick_times),
                "tick_times": self._perf_tick_times,
                "failure_mode": failure_mode,
            }
            path = os.path.join(base_dir, f"{self.name}_perf_fragment.json")
            with open(path, 'w') as f:
                json.dump(fragment, f)
            self.logger.info(f"Perf fragment written to {path}")
        except Exception as e:
            if self.logger:
                self.logger.warning(f"Failed to write perf fragment: {e}")

    def _results_base_dir(self) -> str:
        scenario_name = self.simulation_id[:-16]
        sim_id = self.simulation_id[-15:]
        repo_root = Path(__file__).resolve().parents[2]
        return os.path.join(str(repo_root / "results"), scenario_name, sim_id, self.federation_name)

    def store_local_file(self):
        '''Store each mode partition as a separate JSON file (train / test).
        Will be substituted by flushing to database in the future.'''
        sink = self.config.memory_config.sink
        if sink == 'none':
            self.logger.info("memory_config.sink='none' — skipping local file storage")
            return
        if sink == 'parquet':
            # Already written incrementally: update_storage() -> AsyncStorageWriter (S1) ->
            # ParquetStorageWriter.on_batch (S2), finalized in run() just before this call.
            self.logger.info("memory_config.sink='parquet' — storage already flushed via ParquetStorageWriter")
            return
        base_dir = self._results_base_dir()
        os.makedirs(base_dir, exist_ok=True)

        for mode_key, partition in self.storage.items():
            # Skip empty partitions (no timesteps recorded)
            if not partition['time']:
                continue
            filename = f"{self.name}_{mode_key}_storage.json"
            file_path = os.path.join(base_dir, filename)
            with open(file_path, 'w') as f:
                json.dump(partition, f, default=str)
            self.logger.info(f"Storage data ({mode_key}) saved to {file_path}")
    
    _early_grant_warned = False

    def request_time_advance(self, periods=1):
        '''
        Request time advance from HELICS and update time_granted. Thought to be overridenn for special federates that request time in different fashions
        '''
        time_request = self.time_granted + periods * self.time_period
        self.ts += periods
        self.logger.debug(f"Requesting time advance to {time_request} (current granted time: {self.time_granted})")
        time_granted = h.helicsFederateRequestTime(self.federate, time_request)
        if time_granted < time_request - 1e-9 and not self._early_grant_warned:  # later than requested is normal (first grant = offset)
            self._early_grant_warned = True
            self.logger.warning(f"HELICS granted time {time_granted} before the requested {time_request}: ts/date_time advance one step "
                                f"anyway and may drift from HELICS time. Set flags.uninterruptible: true if this federate must only step on its own period.")
        self.date_time = self.date_time + timedelta(seconds=periods * self.real_period)
        self.time_granted = time_granted
        self.logger.info(f'-------------------- Step {self.ts} of {self.stop_time} in MODE: {self.mode} -------------------------')
        self.logger.info(f'Current realworld datetime: {self.date_time} - Current granted time for HELICS: {self.time_granted}')
    
    def _read_subscription_value(self, subid):
        """Read the current HELICS input value based on declared type."""
        if subid.type == "double":
            return subid.double
        if subid.type == "integer":
            return subid.integer
        if subid.type == "complex":
            return subid.complex
        if subid.type == "string":
            return subid.string
        if subid.type == "vector":
            return subid.vector
        if subid.type == "complex vector":
            return subid.complex_vector
        if subid.type == "boolean":
            return subid.boolean
        self.logger.error(f"Unknown HELICS input type '{subid.type}' for subscription '{subid.name}'")
        return None

    def _normalize_subscription_causality(self, raw_value):
        causality = str(raw_value or "same_step").lower()
        if causality not in {"same_step", "next_step"}:
            self.logger.warning(
                f"Unknown subscription causality '{raw_value}' in federate '{self.name}'. "
                "Falling back to 'same_step'."
            )
            return "same_step"
        return causality

    def _required_input_names(self, entity_id):
        if self.startup_sync.required_inputs:
            return list(self.startup_sync.required_inputs)
        entity = next((e for e in self.entities if e['id'] == entity_id), None)
        if entity and hasattr(entity['object'], 'state') and hasattr(entity['object'].state, 'inputs'):
            names = list(entity['object'].state.inputs.keys())
        else:
            names = [sub['subid'].name.split('/')[-1] for sub in self.subs if sub['entity_name'] == entity_id]
        # An RL action has no value before the agent's first step: not a startup requirement.
        actions = {sub['subid'].name.split('/')[-1] for sub in self.subs if sub['entity_name'] == entity_id
                   and sub.get('targets') and all(t.startswith(RL_AGENT_PREFIX) for t in sub['targets'])}
        return [n for n in names if n not in actions]

    def _get_missing_required_inputs(self):
        missing = {}
        for entity in self.entities:
            entity_id = entity['id']
            required_inputs = self._required_input_names(entity_id)
            if not required_inputs:
                continue
            available_inputs = self.inputs.get(entity_id, {})
            missing_inputs = [var for var in required_inputs if var not in available_inputs]
            if missing_inputs:
                missing[entity_id] = missing_inputs
        return missing

    def _get_startup_input_meta(self, entity_id, var_name):
        return self._last_input_meta.get(entity_id, {}).get(var_name, {})

    def _is_numeric_value(self, value):
        return isinstance(value, (int, float, np.number, complex)) and not isinstance(value, bool)

    def _flatten_values(self, value):
        if isinstance(value, np.ndarray):
            return value.flatten().tolist()
        if isinstance(value, (list, tuple)):
            flat = []
            for item in value:
                flat.extend(self._flatten_values(item))
            return flat
        return [value]

    def _has_non_finite_numeric(self, value):
        for item in self._flatten_values(value):
            if not self._is_numeric_value(item):
                continue
            if isinstance(item, complex):
                if not math.isfinite(float(item.real)) or not math.isfinite(float(item.imag)):
                    return True
            else:
                try:
                    if not math.isfinite(float(item)):
                        return True
                except (TypeError, ValueError):
                    return True
        return False

    def _contains_invalid_numeric_sentinel(self, value):
        sentinels = self.startup_sync.invalid_numeric_sentinels or []
        if not sentinels:
            return False
        for item in self._flatten_values(value):
            if not self._is_numeric_value(item) or isinstance(item, complex):
                continue
            try:
                item_f = float(item)
            except (TypeError, ValueError):
                continue
            for sentinel in sentinels:
                try:
                    sentinel_f = float(sentinel)
                except (TypeError, ValueError):
                    continue
                if math.isclose(item_f, sentinel_f, rel_tol=0.0, abs_tol=max(1e-12, abs(sentinel_f) * 1e-12)):
                    return True
        return False

    def _get_invalid_required_inputs(self):
        invalid = {}
        for entity in self.entities:
            entity_id = entity['id']
            required_inputs = self._required_input_names(entity_id)
            if not required_inputs:
                continue

            available_inputs = self.inputs.get(entity_id, {})
            for var_name in required_inputs:
                if var_name not in available_inputs:
                    continue

                reasons = []
                meta = self._get_startup_input_meta(entity_id, var_name)
                if self.startup_sync.require_updated_inputs and not meta.get('updated', False):
                    reasons.append("not_updated")

                value = available_inputs.get(var_name)
                if self.startup_sync.require_finite_numeric and self._has_non_finite_numeric(value):
                    reasons.append("non_finite")

                if self._contains_invalid_numeric_sentinel(value):
                    reasons.append("invalid_sentinel")

                if reasons:
                    invalid.setdefault(entity_id, {})[var_name] = {
                        'value': value,
                        'reasons': reasons,
                    }
        return invalid

    def _apply_startup_sync_policy(self, policy, message):
        resolved_policy = (policy or "error").lower()
        if resolved_policy == "ignore":
            self.logger.info(message)
        elif resolved_policy == "warn":
            self.logger.warning(message)
        else:
            raise RuntimeError(message)

    def _enforce_startup_input_sync(self):
        """Ensure required inputs are available before entering the first model step."""
        if not self.startup_sync.enabled:
            return
        if not self.subs:
            return

        self._receive_inputs(force_read_all=self.startup_sync.force_read_all_subscriptions)
        missing = self._get_missing_required_inputs()
        invalid = self._get_invalid_required_inputs()
        if not missing and not invalid:
            self.logger.info(f"Startup input synchronization complete for federate {self.name}.")
            return

        if missing:
            missing_message = (
                f"Startup input synchronization found missing required inputs for federate {self.name}: {missing}. "
                f"Policy={self.startup_sync.missing_inputs_policy}"
            )
            self._apply_startup_sync_policy(self.startup_sync.missing_inputs_policy, missing_message)

        if invalid:
            invalid_message = (
                f"Startup input synchronization found invalid required inputs for federate {self.name}: {invalid}. "
                f"Policy={self.startup_sync.invalid_inputs_policy}"
            )
            self._apply_startup_sync_policy(self.startup_sync.invalid_inputs_policy, invalid_message)

    def _apply_deferred_inputs(self):
        """Promote inputs the planner marked ``staged`` into the active input view."""
        for entity_id, staged in self._deferred_inputs.items():
            if not staged:
                continue
            for var_name, value in staged.items():
                self.inputs.setdefault(entity_id, {})[var_name] = value
        for entity_id in self._deferred_inputs.keys():
            self._deferred_inputs[entity_id] = {}

    def _clear_deferred_inputs(self):
        """Clear staged next_step inputs (used on episode reset boundaries)."""
        for entity_id in self._deferred_inputs.keys():
            self._deferred_inputs[entity_id] = {}

    def _receive_inputs(self, force_read_all=False):
        '''
        Method to receive inputs from subscriptions and endpoints. Thought to be overridden by special federates
        TODO endpoints
        '''

        call_meta = {}
        for sub in self.subs:
            mod = sub['entity_name']
            var_name = sub['subid'].name.split('/')[-1]
            causality = sub.get('causality', 'same_step')
            is_updated = bool(sub['subid'].is_updated())
            should_read = force_read_all or is_updated
            read_value = None
            if should_read:
                read_value = self._read_subscription_value(sub['subid'])
                if read_value is not None:
                    if not force_read_all and sub.get('staged'):
                        self._deferred_inputs.setdefault(mod, {})[var_name] = read_value
                    else:
                        self.inputs[mod][var_name] = read_value
            # During startup force-read, consider a successfully read value as usable
            # for synchronization checks even if HELICS does not mark it "updated".
            effective_updated = is_updated or (force_read_all and read_value is not None)
            call_meta.setdefault(mod, {})[var_name] = {
                'updated': effective_updated,
                'source_updated': is_updated,
                'causality': causality,
                'value': self.inputs.get(mod, {}).get(var_name),
            }
        self._last_input_meta = call_meta
        
        self.logger.debug(f"Received inputs at time {self.time_granted}: {pp.pformat(self.inputs)}")
                
    def _publish_outputs(self):
        '''
        Method to publish outputs to publications and endpoints. Thought to be overridden by special federates
        '''

        for pub in self.pubs:
            entity_id = pub['entity_name']
            var_name = pub['topic'].split('/')[-1]
            data = self.outputs[entity_id].get(var_name, None)

            if self.config.override_enabled:
                override = self._get_output_override(entity_id, var_name)
                if override is not None:
                    data = override
                    # Keep recorded/observed state consistent with what actually got
                    # published — the digital-twin override IS this step's output.
                    self.outputs[entity_id][var_name] = data

            # self.logger.debug(f" 3333 pub_entity_name:{pub['entity_name']} - pub_var_name: {pub['topic'].split('/')[-1]} - data to publish: {data}")
            if data is not None:
                pub['pubid'].publish(data)
                self.logger.debug(f"Published output on {pub['topic']}: {data}")

    def _get_output_override(self, entity_id, var_name):
        """Opt-in digital-twin OUTPUT override (M4) — None unless a bridge is
        actively targeting this (entity, var) via the shared override registry."""
        if self._override_registry is None:
            self._override_registry = OverrideRegistry(logger=self.logger)
        return self._override_registry.get_override(
            'output', self.simulation_id, self.federation_name, self.name, entity_id, var_name
        )

    def _apply_param_overrides(self):
        """Opt-in digital-twin PARAMETER override (M4) — applied before this
        tick's model step so it takes effect immediately, like a real setpoint change."""
        if not self.config.override_enabled:
            return
        if self._override_registry is None:
            self._override_registry = OverrideRegistry(logger=self.logger)
        for entity in self.entities:
            entity_id = entity['id']
            model = entity['object']
            for param_name in model.state.parameters.keys():
                value = self._override_registry.get_override(
                    'param', self.simulation_id, self.federation_name, self.name, entity_id, param_name
                )
                if value is not None:
                    model.set_parameter(param_name, value)

    def _publish_init_state(self):
        # TODO check that this is not fucking all the normal co-simulation
        # fill the self.outputs dict with initial condition from init state only the one for which there is a pub
        # self.logger.debug(f'OUTPUTS : {self.outputs}. PUBLISHES: {self.config.connections.publishes}')
        for entity in self.entities:
            model = entity['object']
            for var_name, var_value in model.init_state.outputs.items():
                self.outputs[entity['id']][var_name] = var_value
                self.logger.debug(f'Setting initial state for var: {var_name}, var_value: {var_value}')
            
        self._publish_outputs()

    def update_storage(self):
        mode = getattr(self, 'mode', 'test') or 'test'  # default to 'test' if mode not set
        partition = self.storage.get(mode, self.storage['test'])

        # sink='parquet' streams rows to the async writer instead — growing the
        # legacy JSON-shaped partition lists too would double memory for nothing,
        # since store_local_file() never reads them in that mode.
        sink = self.config.memory_config.sink
        json_backed = sink != 'parquet'
        row = None

        if json_backed:
            partition['time'].append(self.date_time)
        else:
            row = {'time': self.date_time, 'mode': mode,
                   'inputs': {}, 'outputs': {}, 'params': {}}

        for entity in self.entities:
            entity_id = entity['id']
            model = entity['object']
            for var_name in partition['inputs'].get(entity_id, {}).keys():
                value = self.inputs[entity_id].get(var_name, None)
                if json_backed:
                    partition['inputs'][entity_id][var_name].append(value)
                else:
                    row['inputs'].setdefault(entity_id, {})[var_name] = value
            for var_name in partition['outputs'].get(entity_id, {}).keys():
                value = self.outputs[entity_id].get(var_name, None)
                if json_backed:
                    partition['outputs'][entity_id][var_name].append(value)
                else:
                    row['outputs'].setdefault(entity_id, {})[var_name] = value
            for var_name in partition['params'].get(entity_id, {}).keys():
                value = model.state.parameters.get(var_name, None)
                if json_backed:
                    partition['params'][entity_id][var_name].append(value)
                else:
                    row['params'].setdefault(entity_id, {})[var_name] = value

        if row is not None:
            self._enqueue_async_storage_row(row)

    def _enqueue_async_storage_row(self, row: dict) -> None:
        """Hands a per-tick row snapshot to the background AsyncStorageWriter
        (S1), which batches rows and hands each batch to a ParquetStorageWriter
        (S2) that flattens them into the dashboard's tidy schema and writes
        them incrementally to `results/.../<federate>_<mode>_storage.parquet`."""
        if self._async_storage_writer is None:
            self._parquet_storage_writer = ParquetStorageWriter(
                base_dir=self._results_base_dir(),
                federate_name=self.name,
                federation_name=self.federation_name,
                logger=self.logger,
            )
            # Bound the queue so a writer thread that falls behind applies
            # backpressure (enqueue() blocks) instead of backlogging rows in
            # memory without limit — unbounded (maxsize=0) defeats the point
            # of a memory-conscious sink under sustained high-throughput load.
            self._async_storage_writer = AsyncStorageWriter(
                batch_size=self.config.memory_config.batch_size,
                on_batch=self._parquet_storage_writer.on_batch,
                maxsize=self.config.memory_config.batch_size * 3,
                logger=self.logger,
            )
            self._async_storage_writer.start()
        self._async_storage_writer.enqueue(row)

    def _stream_outbound(self):
        """Opt-in MQTT mirror of this step's inputs/outputs for live dashboards.
        Non-blocking (MqttAdapter.publish only enqueues); disabled by default."""
        streaming = self.config.streaming
        if not streaming.stream:
            return
        every_n_ticks = max(1, streaming.every_n_ticks)
        if self.ts % every_n_ticks != 0:
            return

        if self._stream_adapter is None:
            self._stream_adapter = MqttAdapter(
                client_id=f"stream_{self.simulation_id}_{self.name}",
                host=os.getenv('MQTT_HOST', 'localhost'),
                port=mqtt_port(),
                logger=self.logger,
            )
            self._stream_adapter.connect()

        prefix = streaming.stream_topic_prefix or f"cosim/{self.simulation_id}/{self.name}"
        wall_time = datetime.now().isoformat()
        for kind, values_by_entity in (('inputs', self.inputs), ('outputs', self.outputs)):
            for entity_id, values in values_by_entity.items():
                for var_name, value in values.items():
                    key = f"{entity_id}/{var_name}"
                    self._stream_adapter.publish(f"{prefix}/{kind}/{key}", {
                        'sim_id': self.simulation_id,
                        'key': key,
                        'value': value,
                        'sim_time': self.time_granted,
                        'wall_time': wall_time,
                    })

    def _tick_models(self):
        """S6b: one tick of the planner's reset schedule (windows, frozen ticks, mode switch), then publish.

        Models reset at the start of the window's ``from_tick`` before the step; a frozen tick does not step the models
        and publishes ``init_state`` (every published key must have a value there). Executes the plan, never reinterprets it.
        """
        planned = self.ts * self.time_period + (self.offset or 0.0)
        if abs(self.time_granted - planned) > 1e-9:
            raise RuntimeError(f"{self.name}: tick {self.ts} granted at {self.time_granted}, planned {planned}. The reset "
                               f"windows assume every federate steps exactly on its period (flags.uninterruptible?).")
        t = self._timeline.tick(self.ts)
        if t.to_test and self.mode != 'test':
            self.mode = 'test'
            self.logger.info("Reset schedule: switching to test mode.")
        if t.reset is not None:
            self._reset_window(t.reset)
        if t.frozen:
            self._publish_frozen_init_state()
        elif self.parallel_executor is not None:
            self.outputs = self.parallel_executor.step(self.ts, self.inputs)
            self._publish_outputs()
        else:
            for entity in self.entities:
                self.outputs[entity['id']] = entity['object']._step(self.ts, self.inputs[entity['id']])
            self._publish_outputs()

    def _reset_window(self, i):
        self.reset_count = self.episode_count = i + 1
        if self.reset_type == 'full':
            target = 0
        elif self.reset_type == 'rolling':
            if self.rolling_window is None:
                raise AssertionError("Rolling window size must be specified for rolling reset type")
            target = self.reset_count * self.rolling_window
        else:
            raise AssertionError(f"Reset window planned but reset_type is {self.reset_type!r}")
        span = self._timeline.span(i)
        self.logger.info(f"Performing {self.reset_type} reset #{self.reset_count} of federate {self.name} (relative tick {target}, span {span})")
        if self.parallel_executor is not None:
            self.parallel_executor.reset(self.reset_type, target, span)
            return
        for entity in self.entities:
            entity['object']._reset(mode=self.reset_type, rel_ts_target=target, span_ticks=span)

    def _publish_frozen_init_state(self):
        for entity in self.entities:
            init = entity['object'].init_state.outputs
            self.outputs[entity['id']].update(init)
            for pub in self.pubs:
                var = pub['topic'].split('/')[-1]
                if pub['entity_name'] == entity['id'] and init.get(var) is None:
                    raise RuntimeError(f"{self.name}: frozen tick {self.ts} must publish '{var}' of {entity['id']} but its "
                                       f"init_state.outputs has no value for it (set one in the scenario's init_state).")
        self._publish_outputs()

    def _next_span(self):
        """Ticks the models must cover from now on: up to the next reset while more
        resets follow in training, otherwise up to the end of the scenario."""
        if getattr(self, '_timeline', None) is not None:
            return self._timeline.span()
        if getattr(self, 'n_resets_train', 0) > getattr(self, 'reset_count', 0):
            return self.reset_length
        return int(self.stop_time - self.ts)

    def _reset(self):
        """Episode reset of this federate's models (RL training only).

        ``full`` rewinds every model to relative tick 0, ``rolling`` moves them to
        the start of the next window; ``none`` (or no RL) does nothing. The model
        horizon restart is separate and lives in ``BaseModel._step``.
        """
        if (getattr(self, '_timeline', None) is not None or self.mode != 'train' or self.reset_type in (None, 'none') or not self.reset_length
                or self.ts <= 0 or self.ts % self.reset_length != 0 or self.ts >= self.stop_time):
            return
        self.reset_count += 1
        if self.reset_type == 'full':
            target = 0
        elif self.reset_type == 'rolling':
            if self.rolling_window is None:
                self.logger.error("Rolling window size must be specified for rolling reset type")
                raise AssertionError("Rolling window size must be specified for rolling reset type")
            target = self.reset_count * self.rolling_window
        else:
            self.logger.warning(f"Unknown reset type '{self.reset_type}' specified. No reset will be performed.")
            return
        self.logger.info(f"Performing {self.reset_type} reset #{self.reset_count} of federate {self.name} (relative tick {target})")
        self._publish_init_state()
        span = self._next_span()
        if self.parallel_executor is not None:
            # The models really step in the workers; the main copies only serve
            # keys/parameters/init_state, so resetting them would just restart
            # a useless FMU instance per episode.
            self.parallel_executor.reset(self.reset_type, target, span)
            return
        for entity in self.entities:
            entity['object']._reset(mode=self.reset_type, rel_ts_target=target, span_ticks=span)

    def _track_episodes(self):
        self.episode_count += 1
        self.logger.debug("TRACKING EPISODE COUNT: {}".format(self.episode_count))
        
        if self.episode_count >= self.n_episodes:
            self.mode = 'test'  # Switch to test mode after reaching the specified number of episodes
            self.logger.info(f"Reached {self.n_episodes} episodes. Switching to test mode.")

    def finalize(self):
        """
        Finalize and cleanup the federate.
        
        This method should be overridden by concrete federate classes
        to implement proper cleanup and finalization logic, including
        HELICS federate finalization.
        """
        self.logger.info(f'federate {self.name} finalizing')
        if self.parallel_executor is not None:
            self.parallel_executor.close()  # idempotent — no-op if run()'s finally already closed it
        status = h.helicsFederateDisconnect(self.federate)
        h.helicsFederateDestroy(self.federate)
        if self._stream_adapter is not None:
            self._stream_adapter.close()
        self.logger.info("Federate finalized\n")
