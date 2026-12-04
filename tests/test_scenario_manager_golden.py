"""
test_scenario_manager_golden.py — R0 golden of the normalized config, one entry per YAML in src/scenarios/.

For each scenario: parse, run the real `_setup_scenario` (RL federation + RL end_time) with
`_setup_classic_scenario` reduced to `_scenario_setup_timing_vars`, and extract a stable summary:
per federate `time_period/time_offset/time_stop/time_delta/startup_sync/rl_config`, per subscription
`targets/causality`, the federations present and the end time. Ports and paths are excluded.
A scenario that fails to parse or set up is recorded as {"error": "<Type>: <message>"}.

Fixed point of the refactor: R1/R2/R3 must leave tests/scenario_manager_golden.json byte-identical.
S1+ changes it ON PURPOSE; the commit that regenerates it says why:

    UPDATE_GOLDEN=1 conda run -n cosim_gym python -m pytest tests/test_scenario_manager_golden.py -q

A new scenario YAML fails the test until the golden is regenerated.

The three scale scenarios with 14-42 MB YAML (cs_s1_models_N10000/N30000*) take ~3 min to parse: they are
skipped unless GOLDEN_SLOW=1 (also needed for UPDATE_GOLDEN to refresh their entries). Run them before
any R1/R2/R3 merge.
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

from sm_harness import FakeRedis, ROOT, make_manager
from utils.config_reader import read_scenario_config

GOLDEN = ROOT / 'tests' / 'scenario_manager_golden.json'
NAMES = sorted(p.stem for p in (ROOT / 'src' / 'scenarios').glob('*.yaml') if not p.stem.startswith('_regr_'))
SLOW = {n for n in NAMES if (ROOT / 'src' / 'scenarios' / f'{n}.yaml').stat().st_size > 5_000_000}
_redis = FakeRedis()


def compact(targets, limit=2000):
    """Targets as-is, or a length + sha256 when huge (the N30000 scale scenarios list tens of thousands)."""
    blob = json.dumps(targets, sort_keys=True, default=str)
    return targets if len(blob) <= limit else {'len': len(blob), 'sha256': hashlib.sha256(blob.encode()).hexdigest()}


def _rl_summary(rl):
    """S6b: the per-window list is large (one block per reset); keep W-relevant facts: count, first/last window, totals."""
    rs = (rl or {}).get('reset_schedule')
    if not rs or 'windows' not in rs:
        return rl
    w = rs['windows']
    return {**rl, 'reset_schedule': {**{k: v for k, v in rs.items() if k != 'windows'}, 'n_windows': len(w),
            'first_window': w[0] if w else None, 'last_window': w[-1] if w else None,
            'frozen_total': sum(x['frozen'] for x in w), 'normal_total': sum(x['normal'] for x in w)}}


def summarize(name):
    try:
        cfg = read_scenario_config(name)
        m = make_manager(cfg, _redis)
        m._setup_classic_scenario = m._scenario_setup_timing_vars
        m._setup_scenario()
    except Exception as e:  # recorded, not raised: a scenario that fails today must fail the same way after R1
        return {'error': f'{type(e).__name__}: {str(e)[:300]}'}
    feds = {}
    for fname, fed in cfg.federations.items():
        for n, f in fed.federate_configs.items():
            t = f.timing_configs
            feds[f'{fname}.{n}'] = {
                'time_period': t.time_period, 'time_offset': t.time_offset, 'time_stop': t.time_stop,
                'time_delta': t.time_delta,
                'startup_sync': f.startup_sync.model_dump(mode='json') if f.startup_sync else None,
                'rl_config': _rl_summary(getattr(f, 'rl_config', None)),
                'subscribes': [{'key': s.key, 'targets': compact(s.targets), 'causality': s.causality}
                               for s in f.connections.subscribes],
            }
    return {'federations': list(cfg.federations), 'end_time': cfg.end_time, 'federates': feds}


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True, default=str))


def _golden():
    return json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}


def test_scenario_set_unchanged():
    if os.environ.get('UPDATE_GOLDEN') == '1':
        pytest.skip('regenerating')
    assert sorted(_golden()) == NAMES, 'scenario set changed: regenerate with UPDATE_GOLDEN=1 and say why'


@pytest.mark.parametrize('name', NAMES)
def test_golden_matches(name):
    update = os.environ.get('UPDATE_GOLDEN') == '1'
    if name in SLOW and os.environ.get('GOLDEN_SLOW') != '1':
        pytest.skip('slow scale scenario: GOLDEN_SLOW=1')
    current = _norm(summarize(name))
    if update:
        golden = {k: v for k, v in _golden().items() if k in NAMES}  # drop deleted scenarios
        golden[name] = current
        GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + '\n')
        return
    assert current == _golden()[name], f'normalized config of {name} changed (UPDATE_GOLDEN=1 only if intended)'
