# RL under `scheme: parallel` — hybrid scheme

Today RL + `scheme: parallel` is refused (Known Issues §22): with every arc `next_step` the agent loop is action (1 tick)
+ observation (1 tick) = 2 ticks, so the MDP is delayed.

**Idea.** Keep the RL federate at offset 0 and give all other federates one common offset ε (the same for all, so they
stay mutually parallel). Then agent → plant is delivered within the tick and plant → agent next tick: d = 1 while the
plants remain Jacobi-parallel among themselves.

**To do:** planner branch (`_plan_parallel`) for scenarios with an RL federate; reuse `_validate_rl_latency`; a regression
scenario/combo (`parallel` + RL); update `synchronization.md` and Known Issues §22. Open question: effect of ε on
multi-rate federates and on the `exchange: manual` contract.
