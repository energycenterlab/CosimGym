"""
test_scenario_manager_brokers.py — R0 characterization of `_normalize_broker_and_core_configs`.

The port probe is monkeypatched (deterministic ports, nothing is bound) so the HELICS wiring the
manager derives from a scenario — protocol, ports, addresses, federate counts, core names, hierarchy
broker — is pinned exactly. No Redis, no HELICS, no processes.

Run: pytest tests/test_scenario_manager_brokers.py -v
"""
import pytest

from sm_harness import make_manager, scenario

PORTS = [23400, 23401, 23402, 23403]


def normalized(spec, ports=PORTS, **kw):
    cfg = scenario(spec, **kw)
    m = make_manager(cfg).brokers
    asked = []
    m._get_n_available_tcp_ports = lambda n, exclude_ports=None: asked.append((n, set(exclude_ports or []))) or [p for p in ports if p not in (exclude_ports or ())][:n]
    m._normalize_broker_and_core_configs()
    return cfg, m, asked


def two_feds():
    return {'f1': {'a': {}, 'b': {}}, 'f2': {'c': {}}}


class TestSingleFederation:
    def test_minimal_defaults_filled_in(self):
        cfg, m, asked = normalized({'f1': {'a': {}, 'b': {}}})
        bc = cfg.federations['f1'].broker_config
        assert (bc.core_type, bc.host, bc.port, bc.address, bc.federates) == ('tcp', '127.0.0.1', 23400, '127.0.0.1:23400', 2)
        assert asked == [(1, set())] and m._hierarchy_broker_config is None
        for n in ('a', 'b'):
            f = cfg.federations['f1'].federate_configs[n]
            assert (f.core_type, f.core_name, f.broker_address) == ('tcp', n, '127.0.0.1:23400')

    def test_explicit_port_is_kept_and_reserved(self):
        cfg, _, asked = normalized({'f1': {'a': {}}, 'f2': {'b': {}}}, brokers={'f1': {'port': 23400}})
        assert cfg.federations['f1'].broker_config.port == 23400
        assert cfg.federations['f2'].broker_config.port == 23401  # the first free port NOT reserved
        assert asked == [(2, {23400})]  # one auto port for f2 + one for the hierarchy broker

    def test_federate_count_mismatch_rejected_at_parse_time(self):
        with pytest.raises(ValueError, match='Broker expects 3 federates, but 1 are configured'):
            scenario({'f1': {'a': {}}}, brokers={'f1': {'federates': 3}})

    def test_federate_count_mismatch_raises_in_manager_if_config_mutated(self):  # second line of defense
        cfg = scenario({'f1': {'a': {}}})
        cfg.federations['f1'].broker_config.federates = 3
        m = make_manager(cfg).brokers
        m._get_n_available_tcp_ports = lambda n, exclude_ports=None: PORTS[:n]
        with pytest.raises(ValueError, match='does not match the 1 federate'):
            m._normalize_broker_and_core_configs()

    def test_not_enough_free_ports_raises(self):
        with pytest.raises(RuntimeError, match='enough free local TCP ports'):
            normalized({'f1': {'a': {}}}, ports=[])

    def test_zmq_occupies_two_ports(self):
        cfg, m, _ = normalized({'f1': {'a': {}}}, brokers={'f1': {'core_type': 'zmq'}})
        bc = cfg.federations['f1'].broker_config
        assert bc.core_type == 'zmq' and m._broker_ports(bc) == [23400, 23401]
        assert cfg.federations['f1'].federate_configs['a'].core_type == 'zmq'


class TestProtocol:
    def test_mixed_core_types_rejected(self):
        with pytest.raises(ValueError, match='Inconsistent broker core_type'):
            normalized(two_feds(), brokers={'f1': {'core_type': 'tcp'}, 'f2': {'core_type': 'zmq'}})

    def test_federate_core_type_overridden_by_scenario_protocol(self):
        cfg, _, _ = normalized({'f1': {'a': {}}}, brokers={'f1': {'core_type': 'zmq'}}, federate_extra={'a': {'core_type': 'tcp'}})
        assert cfg.federations['f1'].federate_configs['a'].core_type == 'zmq'

    def test_one_explicit_protocol_applies_to_every_federation(self):
        cfg, m, _ = normalized(two_feds(), brokers={'f2': {'core_type': 'zmq_ss'}})
        assert {f.broker_config.core_type for f in cfg.federations.values()} == {'zmq_ss'}
        assert m._hierarchy_broker_config.core_type == 'zmq_ss'


class TestHierarchy:
    def test_two_federations_get_a_hierarchy_broker(self):
        cfg, m, asked = normalized(two_feds())
        assert asked == [(3, set())]
        assert [cfg.federations[n].broker_config.port for n in ('f1', 'f2')] == [23400, 23401]
        h = m._hierarchy_broker_config
        assert (h.port, h.address, h.sub_brokers, h.core_type) == (23402, '127.0.0.1:23402', 2, 'tcp')
        for f in cfg.federations.values():  # bare host:port, no scheme
            assert f.broker_config.broker_address == '127.0.0.1:23402'

    def test_core_names_unique_across_federations(self):
        spec = {'f1': {'x': {}, 'y': {}}, 'f2': {'x': {}}}
        cfg, _, _ = normalized(spec, federate_extra={'y': {'core_name': 'x'}})
        names = [f.core_name for fed in cfg.federations.values() for f in fed.federate_configs.values()]
        # 'y' asks for the taken 'x' -> falls back to its own federate name; f2's 'x' is taken -> qualified
        assert names == ['x', 'y', 'f2_x']
