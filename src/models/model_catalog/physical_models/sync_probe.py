from ...base_model import BaseModel


class SyncProbe(BaseModel):
    """Publishes its own simulated time so a consumer can measure the delay of every received value.

    ``t_sim`` = tick * real_period [s]. Whatever arrives on ``in_1``/``in_2`` is recorded by the
    federate's storage, so (consumer t_sim - received value) is the per-edge delay in seconds.
    """

    def __init__(self, name, metadata, config, logger):
        super().__init__(name, metadata, config, logger)

    def initialize(self):
        pass

    def step(self) -> None:
        self.state.outputs['t_sim'] = float(self.state.ts * self.real_period)
        # model-relative clock: restarts/slides with a reset, so rolling vs full is observable
        self.state.outputs['t_rel'] = float(self.state.rel_ts * self.real_period)

    def finalize(self):
        pass
