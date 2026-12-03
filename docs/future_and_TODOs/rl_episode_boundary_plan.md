# RL — first transition of each episode (phase S6b)

Known Issues §24. Evidence (`smoke_rl_dqn`, HEAD and working tree identical): in `*_rl_storage.json`, `after_k` reflects
`a_k` for k ≥ 1 but not for the first row of an episode; `observations_before_action[0]` is the end state of the previous
episode (test mode: left over from training), while `after[0]` is the reset state.

**Candidate mechanisms (not yet separated):** (1) the first action, published at t=0, is overwritten by the next one
before the plant reads it (HELICS keeps only the last value), a first-time-request issue; (2) the plant steps on `a_0`
and `reset_episode`/`_reset` at the end of the same tick wipes it; (3) `reset_episode` `force_read_all` returns stale inputs
for `s_0`.

**Steps:** (a) deterministic probe (known action→force mapping, echo plant) that fails red on `after_0`/`before_0`;
(b) identify the mechanism from the spring log first-grant time and boundary rows; (c) fix in `BaseFederate` tick order /
`reset_episode`; (d) `tests/regression_suite.py` post-check asserting `after_k ↔ a_k` for all k; until then a `KNOWN_FAIL`
for k = 0; (e) full regression suite (touches every federate).

## Evidence already gathered (source: `results/smoke_rl_dqn/20261203_121210`, train storage, 40 rows; the run directory is gitignored and may be gone — rerun `smoke_rl_dqn`)

- **Storage alignment is a 1-row offset, not d = 2.** Spring `inputs.force[k-1] == 7.5 * a_k` for 39/39 rows (k ≥ 1), and agent `after_k` equals the spring's `acceleration[k-1]`. The S6b post-check must account for this offset or it will report a false d = 2.
- **Run start.** `a_0` (= 2 → 15 N) never appears in the spring's `force` column: the first action is lost.
- **Episode boundary (rows 19 → 20).** Spring `F = f(a_20)` but `acc = 0` and `after_20` is the reset state: fits mechanism (2), the plant applies the action and the reset at the end of the same tick wipes it.
- **Stale s_0.** In test mode `observations_before_action[0]` is the end state of training (acc −3.67, pos 4.63) while `after[0]` is the reset state.
- Same pattern on HEAD (`smoke_rl_dqn` run on a `git archive` of HEAD), so S6 did not cause it.
