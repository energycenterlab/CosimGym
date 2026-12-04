"""RL scenario setup: adds the ``rl_federation`` / ``rl_agent`` to the config and sizes the run.

Extracted verbatim from ``ScenarioManager`` (refactor R1a, no behavior change). It receives what it uses
(``config``, ``logger``, the causality normalizer, the run window) instead of the whole manager; it mutates
the same ``ScenarioConfig`` it is given. ``end_time`` is rewritten here and read back by the manager.
"""
from datetime import timedelta

from utils.config_dataclasses import (BrokerConfig, FedFlags, FederationConfig, RLFederateConfig, FedTimingConfig,
                                      FedConnections, FedPublication, FedSubscription, StartupSyncConfig)


class RLScenarioBuilder:
    def __init__(self, config, logger, normalize_causality, start_time, end_time):
        self.config = config
        self.logger = logger
        self._normalize_causality = normalize_causality
        self.start_time = start_time
        self.end_time = end_time

    def _get_rl_period(self, controlled_models):
        periods=[]
        for mod in controlled_models:
            splitted = mod.split('.')
            period = self.config.federations[splitted[0]].federate_configs[splitted[1]].timing_configs.real_period 
            periods.append(int(period))
        
        rl_period = min(periods)
        return rl_period

    def _get_rl_pubsubs(self, rl_task):
        publications = []
        subscriptions = []

        # All observations (state + extra role) are subscribed; role filtering happens in RL_Federate.
        for obs, spec in rl_task.environment.observations.items():
            pubs_model = self.config.federations[obs.split('.')[0]].federate_configs[obs.split('.')[1]].connections.publishes
            for p in pubs_model:
                if p.key==obs.split('.')[-1]:
                    targets = [f'{obs.split(".")[1]}.{obs.split(".")[2]}/{obs.split(".")[3]}']
                    causality = self._normalize_causality(spec.causality)
                    subscriptions.append(
                        FedSubscription(
                            key=obs.split('.')[-1],
                            type=p.type,
                            units=p.units,
                            targets=targets,
                            causality=causality,
                        )
                    )

        for action in rl_task.environment.actions:
            subs_model = self.config.federations[action.split('.')[0]].federate_configs[action.split('.')[1]].connections.subscribes
            for s in subs_model:
                if s.key==action.split('.')[-1]:
                    publications.append(FedPublication(key=action.split('.')[-1], type=s.type, units=s.units))
                    # NOTABENE QUI STO MODIFICANDO LA SUBSCRIPTION DEL MODELLO CONTROLLATO NON DELL'AGENTE
                    s.targets = [f'rl_agent/{action.split(".")[-1]}']  # Assuming the RL agent will publish to a key like 'rl_agent/<action_key>'

        self.logger.debug(f"RL Agent Publications: {publications}")
        self.logger.debug(f"RL Agent Subscriptions: {subscriptions}")
        
        return publications, subscriptions
    
    def _get_rl_controlled_models(self):
        rl_task = self.config.reinforcement_learning_config
        controlled_models = [action.rsplit('.',2)[0] for action in rl_task.environment.actions]
        controlled_models = set(controlled_models)
        return controlled_models

    def _build_rl_reset_observation_defaults(self, rl_task):
        explicit_defaults = {
            obs: spec.reset_default
            for obs, spec in rl_task.environment.observations.items()
            if spec.reset_default is not None
        }
        reset_defaults = dict(explicit_defaults)
        all_obs = list(rl_task.environment.observations)

        for obs_key in all_obs:
            if obs_key in reset_defaults:
                continue
            parts = obs_key.split('.')
            if len(parts) < 4:
                self.logger.warning(f"Cannot derive reset default for malformed observation key '{obs_key}'.")
                reset_defaults[obs_key] = 0.0
                continue

            federation_name = parts[0]
            federate_name = parts[1]
            var_name = parts[-1]
            federation = self.config.federations.get(federation_name)
            if not federation:
                self.logger.warning(f"Cannot derive reset default: unknown federation '{federation_name}' for '{obs_key}'.")
                reset_defaults[obs_key] = 0.0
                continue

            federate_cfg = federation.federate_configs.get(federate_name)
            if not federate_cfg or not federate_cfg.model_configs:
                self.logger.warning(f"Cannot derive reset default: missing model config for '{obs_key}'.")
                reset_defaults[obs_key] = 0.0
                continue

            init_state = getattr(federate_cfg.model_configs, 'init_state', {}) or {}
            if var_name not in init_state:
                publishes = federate_cfg.connections.publishes if federate_cfg.connections else []
                pub_keys = {pub.key for pub in publishes}
                if var_name in pub_keys:
                    reset_defaults[obs_key] = 0.0
                    self.logger.warning(
                        f"No init_state value found for observed variable '{obs_key}'. "
                        "Using fallback reset default 0.0."
                    )
                    continue
                self.logger.warning(
                    f"No init_state/publication default found for observed variable '{obs_key}'. "
                    "Using fallback reset default 0.0."
                )
                reset_defaults[obs_key] = 0.0
                continue

            reset_defaults[obs_key] = init_state[var_name]

        return reset_defaults

    def _offline_learning(self):
        # Reserved seam for run.mode offline/mixed. Design notes and every insertion point:
        # docs/future_and_TODOs/rl_offline_training_plan.md
        raise NotImplementedError(
            "RL run.mode 'offline' / 'mixed' is not implemented yet "
            "(see docs/future_and_TODOs/rl_offline_training_plan.md); use run.mode: online."
        )

    def _create_RL_federation(self):
        rl_task = self.config.reinforcement_learning_config
        self.logger.info("Creating federation for RL + federate configuration for RL agent...")
        
        controlled_models = self._get_rl_controlled_models()
        rl_period = self._get_rl_period(controlled_models)  # TODO: the period must be the one of controlled model if multiple controlled models now i'm taking the minimum correct?!?!?
        
        # TODO: the timings is automatically done at classic scenario setup but i have to chek how about possible federate offset and flags
        publications, subscriptions =self._get_rl_pubsubs(rl_task)

        broker_config = BrokerConfig(core_type=None, port=None, log_level=self.config.log_level, federates=1) # TODO: this is hardcoded, we should understand how to set this in a dynamic way based on the existing brokers and the expected communication needs of the RL agent
        
        fed_configs={
                                            'rl_agent': RLFederateConfig(
                                                type='rl',
                                                id='',
                                                name='rl_agent',
                                                timing_configs=FedTimingConfig(real_period=rl_period),
                                                # S6b: one request_time over a whole reset window (W>1 periods) must be granted exactly there
                                                flags=FedFlags(uninterruptible=True),
                                                connections=FedConnections(publishes=publications, subscribes=subscriptions),
                                                log_level=self.config.log_level,
                                                core_type=None,
                                                # rl_federation is created at runtime, after the
                                                # scenario validator that propagates memory_config
                                                # to federates — so inject it here (BaseFederate
                                                # init needs memory_config.batch_size).
                                                memory_config=self.config.memory_config,
                                            )
                                        }
        federation_conf= FederationConfig(broker_config=broker_config,
                                        federate_configs=fed_configs,
                                        name="rl_federation",
                                        )
        # All observations (state + extra role) are subscribed inputs the RL federate must wait
        # for at startup.
        rl_required_inputs = [obs.split('.')[-1] for obs in rl_task.environment.observations]
        default_sync = self.config.synchronization.default_startup_sync if self.config.synchronization else StartupSyncConfig()
        federation_conf.federate_configs['rl_agent'].startup_sync = default_sync.model_copy(
            update={'required_inputs': sorted(set(rl_required_inputs))}, deep=True
        )

        # add the knowledge of controlled model using the model name from model catalog to retrieve normalization boundaries for each attr
        real_controlled_models = {}
        for cm in rl_task.environment.actions:
            mod_name = self.config.federations[cm.split('.')[0]].federate_configs[cm.split('.')[1]].model_configs.instantiation.model_name
            real_controlled_models[cm]= mod_name
        federation_conf.federate_configs['rl_agent'].controlled_models = real_controlled_models

        # observed_models covers every observation key (state + extra) so catalog specs and
        # reset defaults resolve for all; additional_observed_models tracks the extra-role
        # subset (visible to reward/logging, excluded from the policy observation space).
        real_observed_models = {}
        real_add_observed_models = {}
        for cm, spec in rl_task.environment.observations.items():
            mod_name = self.config.federations[cm.split('.')[0]].federate_configs[cm.split('.')[1]].model_configs.instantiation.model_name
            real_observed_models[cm]= mod_name
            if spec.role == "extra":
                real_add_observed_models[cm] = mod_name
        federation_conf.federate_configs['rl_agent'].observed_models = real_observed_models
        if real_add_observed_models:
            federation_conf.federate_configs['rl_agent'].additional_observed_models = real_add_observed_models

        federation_conf.federate_configs['rl_agent'].reset_observation_defaults = self._build_rl_reset_observation_defaults(rl_task)
            

        # saving to self.config the new federation RL config
        self.config.federations['rl_federation'] = federation_conf 



    def _modify_config_for_testing(self):
        # TODO this method should modify the config in a way that the trained agent is loaded and ready to be tested in the co-simulation execution, we can have different testing modalities here as well (e.g. deterministic, stochastic, with or without rendering, etc.)
        
        self.logger.debug(f"Modifying scenario configuration for testing...\n initial start_time:{self.start_time} \n initial end_time: {self.end_time}")
        
        rl_task = self.config.reinforcement_learning_config
        controlled_models = self._get_rl_controlled_models()
        rl_period = self._get_rl_period(controlled_models)
        additional_period = rl_task.run.test.total_steps * rl_period

        # offline-only training counts as no online training (docs/future_and_TODOs/rl_offline_training_plan.md)
        has_online_training = (
            self.config.reinforcement_learning_config.run.train is not None
            and self.config.reinforcement_learning_config.run.mode != "offline"
        )

        if has_online_training:
            # Online/mixed: training already extended end_time, append test duration
            self.end_time = self.end_time + timedelta(seconds=additional_period)
            self.logger.debug(f"Online training detected, extending end_time by additional {additional_period} seconds for testing")
        else:
            # Offline or no training: create RL federation and set test-only duration from start
            self._create_RL_federation()
            self.end_time = self.start_time + timedelta(seconds=additional_period)
            self.logger.debug(f"Only test case! Setting end_time to {self.end_time.isoformat()} for testing")

        self.config.end_time = self.end_time.isoformat()

        self.logger.debug(f"Modified scenario configuration for testing...\n new start_time:{self.start_time} \n new end_time: {self.end_time}")


    def _modify_config_for_online_training(self):
        
        self.logger.debug(f"Modifying scenario configuration for online training\n initial start_time:{self.start_time} \n initial end_time: {self.end_time}")
        self._create_RL_federation()
        controlled_models = self._get_rl_controlled_models()
        rl_period = self._get_rl_period(controlled_models)
        # modifying simulation length to accomodate training duration TODO moving into setting timing vars
        rl_task = self.config.reinforcement_learning_config
        additional_period = rl_task.run.train.total_steps * rl_period
        self.end_time = self.start_time + timedelta(seconds=additional_period)
        self.config.end_time = self.end_time.isoformat() #probably redundant
        self.logger.debug(f"Modified scenario configuration for online training\n new start_time:{self.start_time} \n new end_time: {self.end_time}")
