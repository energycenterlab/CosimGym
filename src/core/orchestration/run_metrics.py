"""
run_metrics.py

Run bookkeeping extracted from ScenarioManager (R1b): the phase/process-count metrics dict,
the COSIM_PERF_LOG perf.json writer, and the execution summary. One ``RunMetrics`` per run;
the manager, the broker supervisor and the federate launcher all hold the same object.
"""

import json
import os
import statistics
from datetime import datetime
from pathlib import Path


class RunMetrics:
    """Owner of ``metrics`` and of the perf instrumentation state (see ScenarioManager.__init__ history).

    D3 perf instrumentation (scaling-study CONTRACT.md): one cheap env check at construction.
    Every perf hook elsewhere is gated behind ``run_metrics.perf_enabled`` — when unset, none of
    the time.time() calls, dict accumulation, or the final write happen.
    """

    def __init__(self, logger, logger_system, scenario_name, simulation_id):
        self.logger = logger
        self.logger_system = logger_system
        self.scenario_name = scenario_name
        self.simulation_id = simulation_id
        self.perf_enabled = os.environ.get('COSIM_PERF_LOG') == '1'
        self.perf_failure_reason = None
        if self.perf_enabled:
            self.perf = {'broker_setup_s': 0.0, 'federate_spawn_s': 0.0}
        self._setup_metrics()

    def _setup_metrics(self):
        self.metrics = {
            'initialization_start': datetime.now(),
            'initialization_end': None,
            'setup_start': None,
            'setup_end': None,
            'simulation_start': None,
            'simulation_end': None,
            'cleanup_start': None,
            'cleanup_end': None,
            'total_duration': None,
            'phase_durations': {
                'initialization_duration': None,
                'setup_duration': None,
                'simulation_duration': None,
                'cleanup_duration': None
            },
            'process_counts': {
                'brokers_started': 0,
                'federates_started': 0,
                'brokers_completed': 0,
                'federates_completed': 0,
                'brokers_failed': 0,
                'federates_failed': 0
            }
        }

    def write_perf_log(self, results_dir=None):
        """D3 perf log (scaling-study CONTRACT.md): reduce every federate's fragment
        (`BaseFederate._write_perf_fragment`) plus this manager's own broker/spawn
        timings into one `results/<scenario_name>/<sim_id>/perf.json`. No-op when
        COSIM_PERF_LOG is unset. Never raises — perf logging must not affect cleanup
        or the run's success/failure outcome.

        Federates are separate subprocesses, so this manager cannot see per-tick
        timing directly. Reduction across fragments (documented here per the
        contract's "document whatever reduction you choose"):
          - setup_s: max(fragment.ready_at) - scenario setup start. Both are wall-clock
            time.time()/datetime.now(), exact for local federates; for distributed
            federates this mixes clocks across machines (only as good as their NTP
            sync). Falls back to the manager's own setup-phase duration if no fragment
            recorded a ready_at (e.g. every federate died before its tick loop).
          - sim_wall_s / n_ticks: each federate's own (first_tick_start -> last_tick_end)
            span is measured on a single process's clock, so no cross-machine skew.
            HELICS is lockstep, so the federate with the largest span is the one every
            other federate waited on each tick ("the gating federate") — its span and
            tick count become sim_wall_s/n_ticks.
          - tick_mean_s/median_s/p95_s: computed from the gating federate's own
            tick_times only (not pooled across federates) — a faster federate's tick
            times would dilute the number that actually explains the wall-clock cost.
          - failure_mode: a federate's own self-reported failure wins if present;
            otherwise the manager-level reason captured in start_scenario's
            except/failure-count paths; else null on clean success.
        """
        if not self.perf_enabled:
            return
        try:
            repo_root = Path(__file__).resolve().parents[3]
            sim_id = self.simulation_id[-15:]
            results_dir = results_dir or str(
                repo_root / "results" / self.scenario_name / sim_id
            )

            fragments = []
            if os.path.isdir(results_dir):
                for frag_path in Path(results_dir).rglob('*_perf_fragment.json'):
                    try:
                        with open(frag_path) as f:
                            fragments.append(json.load(f))
                    except Exception as e:
                        self.logger.warning(f"Could not read perf fragment {frag_path}: {e}")

            setup_start_epoch = (
                self.metrics['setup_start'].timestamp() if self.metrics.get('setup_start') else None
            )
            ready_ats = [f['ready_at'] for f in fragments if f.get('ready_at') is not None]
            if ready_ats and setup_start_epoch is not None:
                setup_s = max(ready_ats) - setup_start_epoch
            else:
                setup_s = self.metrics['phase_durations'].get('setup_duration') or 0.0

            def _span(fragment):
                if fragment.get('first_tick_start') is not None and fragment.get('last_tick_end') is not None:
                    return fragment['last_tick_end'] - fragment['first_tick_start']
                return 0.0

            gating = max(fragments, key=_span, default=None)
            if gating is not None and _span(gating) > 0:
                sim_wall_s = _span(gating)
                n_ticks = gating.get('n_ticks', 0)
                tick_times = gating.get('tick_times') or []
            else:
                sim_wall_s = self.metrics['phase_durations'].get('simulation_duration') or 0.0
                n_ticks = 0
                tick_times = []

            if tick_times:
                tick_mean_s = statistics.mean(tick_times)
                tick_median_s = statistics.median(tick_times)
                tick_p95_s = self.percentile(tick_times, 0.95)
            else:
                tick_mean_s = 0.0
                tick_median_s = 0.0
                tick_p95_s = 0.0

            failure_mode = next((f['failure_mode'] for f in fragments if f.get('failure_mode')), None)
            if failure_mode is None:
                failure_mode = self.perf_failure_reason

            perf_log = {
                "sim_id": sim_id,
                "scenario_name": self.scenario_name,
                "setup_s": setup_s,
                "broker_setup_s": self.perf.get('broker_setup_s', 0.0),
                "federate_spawn_s": self.perf.get('federate_spawn_s', 0.0),
                "sim_wall_s": sim_wall_s,
                "n_ticks": n_ticks,
                "tick_mean_s": tick_mean_s,
                "tick_median_s": tick_median_s,
                "tick_p95_s": tick_p95_s,
                "failure_mode": failure_mode,
            }

            os.makedirs(results_dir, exist_ok=True)
            perf_path = os.path.join(results_dir, "perf.json")
            with open(perf_path, 'w') as f:
                json.dump(perf_log, f, indent=2)
            self.logger.info(f"Perf log written to {perf_path}")
        except Exception as e:
            self.logger.warning(f"Failed to write perf log: {e}")

    @staticmethod
    def percentile(data, pct):
        """Nearest-rank percentile without a numpy dependency (perf log keeps imports minimal)."""
        if not data:
            return 0.0
        ordered = sorted(data)
        idx = min(len(ordered) - 1, max(0, int(round(pct * (len(ordered) - 1)))))
        return ordered[idx]

    def log_execution_summary(self):
        """Log phase timings and process counts, save to JSON."""
        if not hasattr(self, 'logger') or not self.logger:
            return
        self.logger.info("=" * 60)
        self.logger.info("EXECUTION SUMMARY")
        for key, duration in self.metrics['phase_durations'].items():
            if duration is not None:
                self.logger.info(f"  {key}: {duration:.3f}s")
        if self.metrics['total_duration']:
            self.logger.info(f"  total: {self.metrics['total_duration']:.3f}s")
        counts = self.metrics['process_counts']
        self.logger.info(
            f"  brokers {counts['brokers_completed']}/{counts['brokers_started']}, "
            f"federates {counts['federates_completed']}/{counts['federates_started']}"
        )
        if counts['federates_failed'] or counts['brokers_failed']:
            self.logger.error(
                f"  FAILED: {counts['federates_failed']} federate(s), {counts['brokers_failed']} broker(s)"
            )
        self.logger.info("=" * 60)
        try:
            metrics_file = self.logger_system.scenario_log_dir / "execution_metrics.json"
            serializable = {}
            for key, value in self.metrics.items():
                if isinstance(value, datetime):
                    serializable[key] = value.isoformat() if value else None
                elif isinstance(value, dict):
                    serializable[key] = {
                        k: (v.isoformat() if isinstance(v, datetime) else v)
                        for k, v in value.items()
                    }
                else:
                    serializable[key] = value
            with open(metrics_file, 'w') as f:
                json.dump(serializable, f, indent=2)
            self.logger.info(f"Metrics saved to: {metrics_file}")
        except Exception as e:
            self.logger.warning(f"Failed to save metrics: {e}")

    def get_execution_metrics(self):
        """Return copy of current metrics dict."""
        return self.metrics.copy()
