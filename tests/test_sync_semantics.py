"""
test_sync_semantics.py — per-edge delay measurement for scenario `sync_delay_probe` (S0).

Every probe federate publishes its simulated time `t_sim` and stores what it receives on
`in_1`/`in_2`; the delay of an edge is (consumer t_sim - received value), in seconds.

    python tests/test_sync_semantics.py [results_dir]     # print the measured table (default: latest run)

`check_probe_results` is also the post-run check of the regression suite (sync_delay_probe sits in
KNOWN_FAIL until S1 fixes the double delay on feedback edges, KNOWN_ISSUES §16). Case (e), equal
manual offsets, is only reported: its outcome decides the `parallel` scheme of S5.

The pytest part tests the analysis on synthetic storage; it needs neither HELICS nor Redis.
"""
import collections
import glob
import json
import sys
from pathlib import Path

SKIP_SECONDS = 40  # start-up: first slow periods still carry the init sentinel

# (case, consumer, input) -> expected delay in seconds, None = report only.
# Slow tick = 15 s. Multi-rate same_step is zero-order hold: slow->fast receives 15*floor(t/15).
EXPECTED = {
    ('a same_step forward',  'p_b', 'in_1'): {0.0},
    ('b next_step forward',  'p_b', 'in_2'): {1.0},
    ('c next_step backward', 'p_x', 'in_1'): {1.0},   # 2.0 until S1 (KNOWN_ISSUES §16)
    ('c same_step chain',    'p_y', 'in_1'): {0.0},
    ('c same_step chain',    'p_z', 'in_1'): {0.0},
    ('d fast->slow same',    'p_slow2', 'in_1'): {0.0},
}
REPORT_ONLY = [
    ('d slow->fast same (ZOH, expect t mod 15)', 'p_fast1', 'in_1'),
    ('d slow->fast next',                         'p_fast1', 'in_2'),
    ('d fast->slow next',                         'p_slow2', 'in_2'),
    ('e equal offset, same_step',                 'p_e1', 'in_1'),
    ('e equal offset, next_step',                 'p_e1', 'in_2'),
    ('e equal offset, next_step (reverse)',       'p_e2', 'in_1'),
]


def latest_results_dir(scenario='sync_delay_probe', root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[1] / 'results'
    return sorted((root / scenario).iterdir())[-1]


def measure_delays(results_dir):
    """{(federate, input): Counter({delay_seconds: n_ticks})} over steady-state ticks."""
    out = {}
    for f in glob.glob(str(Path(results_dir) / '*' / '*_storage.json')):
        fed = Path(f).name.split('_test_storage.json')[0].split('_train_storage.json')[0]
        data = json.load(open(f))
        entity = next(iter(data['inputs']))
        t_sim = data['outputs'][entity]['t_sim']
        for var, received in data['inputs'][entity].items():
            c = collections.Counter(round(t - r, 3) for t, r in zip(t_sim, received)
                                    if t >= SKIP_SECONDS and r >= 0)  # r < 0: sentinel / HELICS invalid
            if c:
                out[(fed, var)] = c
    return out


def format_report(measured):
    lines = []
    for case, fed, var in list(EXPECTED) + REPORT_ONLY:
        c = measured.get((fed, var))
        want = EXPECTED.get((case, fed, var))
        lines.append(f"{case:42s} {fed}.{var:5s} measured={dict(sorted(c.items())) if c else 'n/a'}"
                     + (f"  expected={sorted(want)}" if want else "  (report only)"))
    return "\n".join(lines)


def check_probe_results(results_dir):
    """(ok, info) for the regression suite: every asserted edge has exactly the expected delay."""
    try:
        measured = measure_delays(results_dir)
    except Exception as e:  # missing storage, wrong dir
        return False, f"probe results unreadable: {type(e).__name__}: {e}"
    bad = []
    for (case, fed, var), want in EXPECTED.items():
        got = set(measured.get((fed, var), {}))
        if got != want:
            bad.append(f"{case} {fed}.{var}: delay {sorted(got) or 'none'} s, expected {sorted(want)} s")
    zoh = measured.get(('p_fast1', 'in_1'), {})  # slow->fast same_step: delay is t mod 15, never 15
    if not zoh or max(zoh) >= 15:
        bad.append(f"d slow->fast same_step: delays {sorted(zoh)}, expected 0..14 (zero-order hold)")
    return (not bad), "; ".join(bad)


# ----------------------------------------------------------------------------- pytest (synthetic)

def _write_probe(tmp_path, delays):
    """Storage of one federate p_x receiving in_1 with a fixed delay (seconds)."""
    t = [float(i) for i in range(1, 121)]
    d = tmp_path / 'federation_1'
    d.mkdir(exist_ok=True)
    (d / 'p_x_test_storage.json').write_text(json.dumps({
        'inputs': {'p_x.0': {'in_1': [x - delays if x - delays > 0 else -1e49 for x in t]}},
        'outputs': {'p_x.0': {'t_sim': t}}, 'params': {'p_x.0': {}}, 'time': t}))


def test_measure_delays_reads_fixed_delay(tmp_path):
    _write_probe(tmp_path, 2.0)
    assert measure_delays(tmp_path)[('p_x', 'in_1')] == {2.0: 81}


def test_check_flags_double_delay_on_feedback_edge(tmp_path):
    _write_probe(tmp_path, 2.0)
    ok, info = check_probe_results(tmp_path)
    assert not ok and 'c next_step backward p_x.in_1: delay [2.0] s, expected [1.0] s' in info


def test_check_fails_on_missing_results(tmp_path):
    ok, info = check_probe_results(tmp_path / 'nothing')
    assert not ok and info


if __name__ == '__main__':
    rd = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_results_dir()
    print(rd)
    print(format_report(measure_delays(rd)))
    ok, info = check_probe_results(rd)
    print('CHECK:', 'PASS' if ok else f'FAIL — {info}')
    sys.exit(0 if ok else 1)
