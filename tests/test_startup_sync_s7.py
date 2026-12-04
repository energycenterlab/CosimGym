"""S7: startup-sync policies default to `error` (class default, planner default, RL agent). No HELICS, no Redis."""
import sm_harness  # noqa: F401  (puts src/ on sys.path)
from sm_harness import make_manager, planner, scenario
from utils.config_dataclasses import StartupSyncConfig
from utils.config_reader import read_scenario_config


def test_class_default_is_error():
    c = StartupSyncConfig()
    assert (c.missing_inputs_policy, c.invalid_inputs_policy) == ('error', 'error')


def test_planner_default_without_synchronization_block():
    cfg = scenario({'f1': {'a': {}, 'b': {}}})
    planner(cfg)._apply_startup_sync_defaults()
    for fed in cfg.federations['f1'].federate_configs.values():
        assert (fed.startup_sync.missing_inputs_policy, fed.startup_sync.invalid_inputs_policy) == ('error', 'error')


def test_explicit_warn_scenario_default_kept():
    cfg = scenario({'f1': {'a': {}}}, synchronization={'default_startup_sync': {'missing_inputs_policy': 'warn', 'invalid_inputs_policy': 'warn'}})
    planner(cfg)._apply_startup_sync_defaults()
    assert cfg.federations['f1'].federate_configs['a'].startup_sync.invalid_inputs_policy == 'warn'


def test_rl_agent_gets_error():
    cfg = read_scenario_config('simple_DQN_test')
    m = make_manager(cfg)
    m._setup_classic_scenario = m._scenario_setup_timing_vars
    m._setup_scenario()
    s = cfg.federations['rl_federation'].federate_configs['rl_agent'].startup_sync
    assert (s.missing_inputs_policy, s.invalid_inputs_policy) == ('error', 'error')


# ---------------------------------------------------------------- startup order (S7: init state published in initializing mode)

import logging  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402

import sys  # noqa: E402

from core.BaseFederate import BaseFederate  # noqa: E402

bf_mod = sys.modules['core.BaseFederate']  # the package attribute is the class


class _Stop(Exception):
    pass


def test_base_run_publishes_init_state_before_executing_mode(monkeypatch):
    """HELICS delivers values published before EnterExecutingMode at the barrier; published after, they arrive one grant later."""
    calls = []
    fake_h = SimpleNamespace(
        helicsFederateEnterInitializingMode=lambda f: calls.append('init_mode'),
        helicsFederateEnterExecutingMode=lambda f: calls.append('exec_mode'))
    monkeypatch.setattr(bf_mod, 'h', fake_h)
    fed = object.__new__(BaseFederate)
    fed.logger, fed.name, fed.federate = logging.getLogger('t'), 'f', object()
    fed.start_time = fed.stop_time = 0
    fed.real_period = fed.time_period = 1

    def stop():
        calls.append('sync')
        raise _Stop
    fed._publish_init_state = lambda: calls.append('publish')
    fed._enforce_startup_input_sync = stop
    with pytest.raises(_Stop):
        fed.run()
    assert calls == ['init_mode', 'publish', 'exec_mode', 'sync']


def _two_federates(init_mode, broker_name):
    """Two inproc HELICS federates publish 42.0, then force-read the peer: (is_updated, value) per federate."""
    import threading
    import helics as h
    broker = h.helicsCreateBroker("inproc", "", f"-f 2 --name={broker_name}")
    out = {}

    def fed(name, other):
        fi = h.helicsCreateFederateInfo()
        h.helicsFederateInfoSetCoreTypeFromString(fi, "inproc")
        h.helicsFederateInfoSetCoreInitString(fi, f"--federates=1 --broker={broker_name}")
        f = h.helicsCreateValueFederate(name, fi)
        p = h.helicsFederateRegisterGlobalPublication(f, name + "/x", h.HELICS_DATA_TYPE_DOUBLE, "")
        s = h.helicsFederateRegisterSubscription(f, other + "/x", "")
        if init_mode:
            h.helicsFederateEnterInitializingMode(f)
            h.helicsPublicationPublishDouble(p, 42.0)
            h.helicsFederateEnterExecutingMode(f)
        else:
            h.helicsFederateEnterExecutingMode(f)
            h.helicsPublicationPublishDouble(p, 42.0)
        out[name] = (h.helicsInputIsUpdated(s), h.helicsInputGetDouble(s))
        h.helicsFederateDisconnect(f)

    ts = [threading.Thread(target=fed, args=a) for a in (("A", "B"), ("B", "A"))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    h.helicsBrokerDisconnect(broker)
    return out


def test_helics_premise_peer_value_visible_only_if_published_in_initializing_mode():
    """Premise of S7 (report §1.12.7): publishing after EnterExecutingMode leaves the sentinel; before it, the value is there."""
    pytest.importorskip('helics')
    late = _two_federates(False, 's7_late')
    early = _two_federates(True, 's7_early')
    assert all(v == (False, -1e49) for v in late.values())
    assert all(v == (True, 42.0) for v in early.values())


# ---------------------------------------------------------------- RL action inputs are not required at startup

def _fed(sub_targets, state_inputs, required=None):
    fed = object.__new__(BaseFederate)
    fed.startup_sync = StartupSyncConfig(required_inputs=required)
    model = SimpleNamespace(state=SimpleNamespace(inputs={k: 0 for k in state_inputs}))
    fed.entities = [{'id': 'm.0', 'object': model}]
    fed.subs = [{'entity_name': 'm.0', 'subid': SimpleNamespace(name=f'm.0/{k}'), 'targets': t} for k, t in sub_targets.items()]
    return fed


def test_rl_action_input_not_required():
    fed = _fed({'force': ['rl_agent/force'], 'T': ['w.0/T']}, ['force', 'T'])
    assert fed._required_input_names('m.0') == ['T']


def test_input_with_mixed_targets_stays_required():
    fed = _fed({'force': ['rl_agent/force', 'w.0/f']}, ['force'])
    assert fed._required_input_names('m.0') == ['force']


def test_explicit_required_inputs_respected():
    fed = _fed({'force': ['rl_agent/force']}, ['force'], required=['force'])
    assert fed._required_input_names('m.0') == ['force']


def test_fallback_without_model_inputs_also_filters():
    fed = _fed({'force': ['rl_agent/force'], 'T': ['w.0/T']}, [])
    fed.entities[0]['object'] = SimpleNamespace()
    assert fed._required_input_names('m.0') == ['T']


# ---------------------------------------------------------------- the RL agent follows the scenario default

def test_rl_agent_follows_scenario_default():
    cfg = read_scenario_config('simple_DQN_test')
    cfg.synchronization.default_startup_sync.missing_inputs_policy = 'warn'
    cfg.synchronization.default_startup_sync.invalid_inputs_policy = 'ignore'
    m = make_manager(cfg)
    m._setup_classic_scenario = m._scenario_setup_timing_vars
    m._setup_scenario()
    s = cfg.federations['rl_federation'].federate_configs['rl_agent'].startup_sync
    assert (s.missing_inputs_policy, s.invalid_inputs_policy) == ('warn', 'ignore')
    assert s.required_inputs == ['acceleration', 'position', 'velocity']
