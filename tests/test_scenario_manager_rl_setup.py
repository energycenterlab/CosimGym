"""
test_scenario_manager_rl_setup.py — R0 characterization of the RL part of ScenarioManager setup.

Runs the real `_setup_scenario` on three RL scenarios (custom DQN, building DQN, FMU DQN) with
`_setup_classic_scenario` reduced to `_scenario_setup_timing_vars` (no results folder, no brokers, no
processes) and a fake Redis built from catalog.yaml. Pins the CURRENT behavior for the R1 refactor.

Run: pytest tests/test_scenario_manager_rl_setup.py -v
"""
import pytest

from sm_harness import make_manager
from utils.config_reader import read_scenario_config

# scenario -> (rl_period, agent offset, required inputs, action subscription, agent subscriptions, end_time, federates with rl_config)
EXPECTED = {
    'simple_DQN_test': dict(
        rl_period=1, agent_offset=0.0, required=['acceleration', 'position', 'velocity'],
        action=('federation_1', 'spring_federate', 'force', ['rl_agent/force']),
        subs=[('position', ['spring_federate.0/position'], 'next_step'),
              ('velocity', ['spring_federate.0/velocity'], 'next_step'),
              ('acceleration', ['spring_federate.0/acceleration'], 'next_step')],
        end='2024-01-02T04:05:01', rl_config={'spring_federate': {'reset_type': 'full', 'episode_length': 100, 'reset_period': 100}}),
    'bui_hp_DQN': dict(
        rl_period=60, agent_offset=0.1, required=['T_ext', 'T_indoor'],
        action=('federation_1', 'heatpump', 'modulation', ['rl_agent/modulation']),
        subs=[('T_ext', ['weather.0/T_ext'], 'same_step'), ('T_indoor', ['building.0/T_indoor'], 'next_step')],
        end='2024-07-21T01:41:00',
        rl_config={n: {'reset_type': 'full', 'episode_length': 2880, 'reset_period': 2880}
                   for n in ('weather', 'heatpump', 'building')}),
    'bui0_setpoint_DQN': dict(
        rl_period=600, agent_offset=0.1, required=['TBuilding', 'ZoneSetPoint'],
        action=('federation_1', 'building_federate', 'ZoneSetPoint', ['rl_agent/ZoneSetPoint']),
        subs=[('TBuilding', ['building_federate.0/TBuilding'], 'next_step'),
              ('ZoneSetPoint', ['feeder_federate.0/ZoneSetPoint'], 'same_step')],
        end='2026-09-28T00:10:00',
        rl_config={n: {'reset_type': 'none', 'episode_length': 144} for n in ('feeder_federate', 'building_federate')}),
}


@pytest.fixture(params=sorted(EXPECTED))
def setup(request):
    cfg = read_scenario_config(request.param)
    m = make_manager(cfg)
    m._setup_classic_scenario = m._scenario_setup_timing_vars
    m._setup_scenario()
    return cfg, m, EXPECTED[request.param]


def test_rl_federation_added_after_physical_ones(setup):
    cfg, _, _ = setup
    assert list(cfg.federations)[-1] == 'rl_federation'
    assert list(cfg.federations['rl_federation'].federate_configs) == ['rl_agent']
    assert cfg.federations['rl_federation'].broker_config.federates == 1


def test_agent_period_offset_and_startup_sync(setup):
    cfg, _, exp = setup
    agent = cfg.federations['rl_federation'].federate_configs['rl_agent']
    assert agent.timing_configs.real_period == exp['rl_period']
    assert agent.timing_configs.time_offset == exp['agent_offset']
    assert agent.startup_sync.required_inputs == exp['required']


def test_agent_subscriptions_follow_observations(setup):
    cfg, _, exp = setup
    agent = cfg.federations['rl_federation'].federate_configs['rl_agent']
    assert [(s.key, s.targets, s.causality) for s in agent.connections.subscribes] == exp['subs']


def test_action_subscription_is_retargeted_to_the_agent(setup):
    cfg, _, exp = setup
    fed, name, key, targets = exp['action']
    sub = next(s for s in cfg.federations[fed].federate_configs[name].connections.subscribes if s.key == key)
    assert sub.targets == targets
    agent = cfg.federations['rl_federation'].federate_configs['rl_agent']
    assert [p.key for p in agent.connections.publishes] == [key]


def test_end_time_extended_for_training_and_test(setup):
    cfg, m, exp = setup
    assert cfg.end_time == exp['end'] and m.end_time.isoformat() == exp['end']


def test_physical_federates_get_rl_config_in_their_ticks(setup):
    cfg, _, exp = setup
    got = {n: f.rl_config for fn, fd in cfg.federations.items() if fn != 'rl_federation'
           for n, f in fd.federate_configs.items() if getattr(f, 'rl_config', None)}
    assert set(got) == set(exp['rl_config'])
    for n, want in exp['rl_config'].items():
        assert got[n]['mode'] == 'train' and {k: got[n][k] for k in want} == want
    # S6b: the agent gets only the window length (it cannot compute W); everything else lives in the TrainTestConfig
    assert list(cfg.federations['rl_federation'].federate_configs['rl_agent'].rl_config) == ['reset_schedule']
