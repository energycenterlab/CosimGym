"""Post-run check for the RL episode-boundary probes (Known Issues §24, phase S6b) + its own red/green tests.

`check_rl_boundary_results(results_dir)` is used by tests/regression_suite.py (POST_CHECK) on `rl_boundary_probe` and
`rl_boundary_probe_multirate`: scripted agent (action k = known value), plant `spring_federate.0` (mass 1, so
acceleration = force + disturbance), optional exogenous `ctx_federate.0`. Probe-specific names, on purpose.
"""
import json
from datetime import datetime, timedelta
from math import isclose
from pathlib import Path

PLANT, CTX, OBS = 'spring_federate.0', 'ctx_federate.0', ('position', 'velocity', 'acceleration')


def _t(s):
    return datetime.fromisoformat(s)


def _load(p):
    return json.loads(Path(p).read_text())


def _age(times, at):
    """Seconds since the latest row with time <= at (None before the first row)."""
    past = [t for t in times if t <= at]
    return (at - max(past)).total_seconds() if past else None


def _hold(times, values, at):
    """Value of the latest row with time <= at (init state 0 before the first row)."""
    best = 0.0
    for t, v in zip(times, values):
        if t <= at:
            best = v
    return best


def _check_phase(res, phase, window_rows, agent_period_s, ctx_rolling_s, n0, ctx_period_s):
    """(problems, episodes seen). `n0` = episodes before this phase: the rolling counter continues from train into test."""
    bad = []
    rl = _load(res / f'rl_federation/rl_agent_{phase}_rl_storage.json')
    pl = _load(res / f'federation_1/spring_federate_{phase}_storage.json')
    ctx_p = res / f'federation_1/ctx_federate_{phase}_storage.json'
    ctx = _load(ctx_p) if ctx_p.exists() else None
    act = rl['actions']['federation_1.spring_federate.0.force']
    ids, T = rl['episode_ids'], [_t(x) for x in rl['time']]
    ob = {n: (rl['observations_before_action'][f'federation_1.spring_federate.0.{n}'],
              rl['observations_after_action'][f'federation_1.spring_federate.0.{n}']) for n in OBS}
    pt = [_t(x) for x in pl['time']]
    pin, pout = pl['inputs'][PLANT], pl['outputs'][PLANT]
    row_of = {t: i for i, t in enumerate(pt)}
    ctx_t = [_t(x) for x in ctx['time']] if ctx else []
    matched, first_of_ep = [], {}
    for k, a in enumerate(act):
        tag = f'{phase} step {k}'
        r = row_of.get(T[k] - timedelta(seconds=agent_period_s))
        if r is None:
            bad.append(f'{tag}: no plant row at t-{agent_period_s}s')
            continue
        matched.append(r)
        first = ids[k] not in first_of_ep
        first_of_ep.setdefault(ids[k], k)
        if not isclose(pin['force'][r], a, abs_tol=1e-9):
            bad.append(f'{tag}: plant force {pin["force"][r]} != action {a}')
        for n in OBS:
            before, after = ob[n]
            if not isclose(pout[n][r], after[k], abs_tol=1e-9):
                bad.append(f'{tag}: after {n} {after[k]} != plant {pout[n][r]}')
            want = 0.0 if first else after[k - 1]
            if not isclose(before[k], want, abs_tol=1e-9):
                bad.append(f'{tag}: before {n} {before[k]} != {"reset state 0" if first else "previous after"} {want}')
        if ctx:
            # freshness does not depend on storage and agent agreeing: a ctx federate that stopped early leaves both stale
            for what, at in (('plant', pt[r]), ('agent', T[k])):
                age = _age(ctx_t, at)
                if ctx_period_s is not None and age is not None and age >= ctx_period_s:
                    bad.append(f'{tag}: last ctx row is {age:g}s old for the {what} (ctx period {ctx_period_s}s): ctx stopped early')
            dist = _hold(ctx_t, ctx['outputs'][CTX]['t_sim'], pt[r])
            if 'disturbance' in pin and not isclose(pin['disturbance'][r], dist, abs_tol=1e-9):
                bad.append(f'{tag}: plant disturbance {pin["disturbance"][r]} != ctx t_sim {dist}')
            obs_ctx = rl['observations_after_action'].get('federation_1.ctx_federate.0.t_sim')
            want = _hold(ctx_t, ctx['outputs'][CTX]['t_sim'], T[k])
            if obs_ctx is not None and not isclose(obs_ctx[k], want, abs_tol=1e-9):
                bad.append(f'{tag}: agent saw ctx t_sim {obs_ctx[k]} != {want} (stale context)')
    # rows the agent never acted on: frozen (init state) and exactly `window_rows` between episodes
    mset = set(matched)
    for i in range(len(pt)):
        if i not in mset and any(pout[n][i] != 0 for n in OBS):
            bad.append(f'{phase} plant row {i}: not a step but outputs are not the init state')
    starts = sorted(first_of_ep.values())
    for k2 in starts[1:]:
        gap = row_of[T[k2] - timedelta(seconds=agent_period_s)] - matched[k2 - 1] - 1
        if gap != window_rows:
            bad.append(f'{phase} window before step {k2}: {gap} frozen plant rows, expected {window_rows}')
    if ctx and ctx_rolling_s is not None:
        rel = rl['observations_after_action']['federation_1.ctx_federate.0.t_rel']
        sim = rl['observations_after_action']['federation_1.ctx_federate.0.t_sim']
        for n, ep in enumerate(sorted(first_of_ep), n0):
            ks = [k for k in range(len(act)) if ids[k] == ep and sim[k] > 0]
            if ks and min(rel[k] for k in ks) != n * ctx_rolling_s:
                bad.append(f'{phase} episode {ep}: ctx restarts at t_rel {min(rel[k] for k in ks)}, expected {n * ctx_rolling_s}')
    return bad, len(first_of_ep)


def check_rl_boundary_results(results_dir, window_rows=1, agent_period_s=1, ctx_rolling_s=None, ctx_period_s=None):
    """(ok, info): every (s_k, a_k, s_k+1) of train and test is exact, incl. k=0 of each episode and the last one."""
    res, bad = Path(results_dir), []
    try:
        n0 = 0
        for phase in ('train', 'test'):
            b, n = _check_phase(res, phase, window_rows, agent_period_s, ctx_rolling_s, n0, ctx_period_s)
            bad, n0 = bad + b, n0 + n
    except Exception as e:
        return False, f'boundary probe results unreadable: {type(e).__name__}: {e}'
    return (not bad), '; '.join(bad[:4]) + (f' (+{len(bad) - 4} more)' if len(bad) > 4 else '')


# ----------------------------------------------------------------------------- pytest (synthetic)
def _write(tmp, *, lose_first_action=False, stale_before=False, stale_ctx=False, drop_last_ctx=False):
    """2 episodes x 2 steps, window of 1 frozen row, plant 1 s, ctx 1 s (disturbance = ctx t_sim)."""
    stamp = lambda s: f'2024-01-01 00:00:{s:02d}'
    plant_t = [1, 2, 3, 4, 5]                      # rows 0,1 = ep0 | 2 = window | 3,4 = ep1
    force = [1, 2, 2, 3, 4]
    if lose_first_action:
        force[3] = 2                               # §24: a_k of the first step of ep1 never reaches the plant
    dist = [0, 1, 1, 2, 3]                         # ctx t_sim on stepped rows (0 on frozen)
    dist[2] = 0
    acc = [force[i] + dist[i] for i in (0, 1)] + [0] + [force[i] + dist[i] for i in (3, 4)]
    out = {n: [acc[i] if n == 'acceleration' else float(i) * (i in (0, 1, 3, 4)) for i in range(5)] for n in OBS}
    out['position'] = out['velocity'] = [0.0, 0.0, 0.0, 0.0, 0.0]
    ctx_t, ctx_v = ([1, 2, 3, 4, 5, 6], dist + [dist[4]])     # ctx runs to the last agent time
    if drop_last_ctx:
        ctx_t, ctx_v = ctx_t[:-1], ctx_v[:-1]                  # ctx time_stop too short: storage and agent both stay on the old value
    (tmp / 'federation_1').mkdir(parents=True)
    (tmp / 'rl_federation').mkdir()
    for ph in ('train', 'test'):
        (tmp / f'federation_1/spring_federate_{ph}_storage.json').write_text(json.dumps(
            {'time': [stamp(t) for t in plant_t], 'inputs': {PLANT: {'force': force, 'disturbance': dist}},
             'outputs': {PLANT: out}}))
        (tmp / f'federation_1/ctx_federate_{ph}_storage.json').write_text(json.dumps(
            {'time': [stamp(t) for t in ctx_t], 'outputs': {CTX: {'t_sim': ctx_v}}}))
        after = [acc[0], acc[1], acc[3], acc[4]]
        before = [0.0, after[0], 0.0, after[2]]
        if stale_before:
            before[2] = after[1]                   # first obs of ep1 is the terminal state of ep0
        ctx_seen = [dist[1], dist[2], dist[4], dist[4]]  # ctx value at agent time 2,3,5,6
        if stale_ctx:
            ctx_seen[-1] = dist[3]                 # last transition reads the previous context value
        z = [0.0] * 4
        pre = 'federation_1.spring_federate.0.'
        (tmp / f'rl_federation/rl_agent_{ph}_rl_storage.json').write_text(json.dumps({
            'time': [stamp(t) for t in (2, 3, 5, 6)], 'episode_ids': [0, 0, 1, 1],
            'actions': {pre + 'force': [1, 2, 3, 4]},
            'observations_before_action': {pre + 'acceleration': before, pre + 'position': z, pre + 'velocity': z},
            'observations_after_action': {pre + 'acceleration': after, pre + 'position': z, pre + 'velocity': z,
                                          'federation_1.ctx_federate.0.t_sim': ctx_seen}}))


def test_boundary_check_green(tmp_path):
    _write(tmp_path)
    assert check_rl_boundary_results(tmp_path, ctx_period_s=1) == (True, '')


def test_boundary_check_red_first_action_lost(tmp_path):
    _write(tmp_path, lose_first_action=True)
    ok, info = check_rl_boundary_results(tmp_path)
    assert not ok and 'plant force' in info


def test_boundary_check_red_stale_before_obs(tmp_path):
    _write(tmp_path, stale_before=True)
    ok, info = check_rl_boundary_results(tmp_path)
    assert not ok and 'reset state' in info


def test_boundary_check_red_stale_last_context(tmp_path):
    _write(tmp_path, stale_ctx=True)
    ok, info = check_rl_boundary_results(tmp_path)
    assert not ok and 'stale context' in info


def test_boundary_check_red_wrong_window_length(tmp_path):
    _write(tmp_path)
    assert not check_rl_boundary_results(tmp_path, window_rows=3)[0]


def test_boundary_check_red_ctx_stopped_early_with_storage_and_agent_agreeing(tmp_path):
    _write(tmp_path, drop_last_ctx=True)
    assert check_rl_boundary_results(tmp_path)[0]          # value-only check is blind to it
    ok, info = check_rl_boundary_results(tmp_path, ctx_period_s=1)
    assert not ok and 'ctx stopped early' in info
