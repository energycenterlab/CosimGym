# RL — compensating intrinsic delays

The S6 validator refuses response observations whose action→observation latency is not one agent tick (Known Issues §23).
Possible compensations, to evaluate when a scenario needs them:

- **State augmentation:** add the last d actions to the observation (delayed-MDP → MDP).
- **Decision period:** let the agent act every d ticks (`run`-level setting) so the delay is absorbed in one step.
- **Slower producer:** hold the action for the producer's `real_period` (multi-rate response).

Each changes the MDP seen by the agent, so it must be an explicit user choice (a new `exchange` mode or a separate key),
never automatic.
