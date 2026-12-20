"""Raw FHP paper settings with opt-in, exactly reversible replay storage.

The two paper/code discrepancies are explicit here: DCFR's discount offset is
one, and configured critic steps mean exactly that many optimizer updates.
Historical solvers keep their existing defaults.
"""

from contextlib import contextmanager

from experiments.fhp.exp1_vr_deep_pdcfr_24h import train as timed
from .packed_replay import PackedReservoirBuffer, PackedCircularBuffer
from .parallel_solver import (ParallelCollectionMixin, RayTraversalPool,
                              OBJECT_STORE_BYTES, SMOKE_OBJECT_STORE_BYTES)
from .variants import VRDeepDCFRPlus, VRDeepPDCFRPlus

PACKED_ENCODING = "binary_packbits_little_v1"
DENSE_ENCODING = "dense_float32_v1"


class PaperReplayMixin:
    def __init__(self, *, replay_encoding=PACKED_ENCODING, **kwargs):
        if replay_encoding not in (PACKED_ENCODING, DENSE_ENCODING):
            raise ValueError("Unknown raw replay encoding")
        self.replay_encoding = replay_encoding
        self.elapsed_before_resume = 0.
        self.safe_to_snapshot = False
        self.after_iteration_callback = None
        super().__init__(**kwargs)

    @contextmanager
    def _initial_capacity(self, name):
        capacity = getattr(self, name)
        if self.replay_encoding == PACKED_ENCODING:
            setattr(self, name, 1)
        try:
            yield capacity
        finally:
            setattr(self, name, capacity)

    def _reservoir(self, trainer, capacity):
        if self.replay_encoding == PACKED_ENCODING:
            trainer.buffer_size = capacity
            trainer.buffer = PackedReservoirBuffer(
                capacity, trainer.input_size, trainer.output_size, self.device)

    def init_ave_policy_trainer(self):
        with self._initial_capacity("ave_policy_buffer_size") as capacity:
            super().init_ave_policy_trainer()
        self._reservoir(self.ave_policy_trainer, capacity)

    def init_regret_trainers(self):
        with self._initial_capacity("advantage_buffer_size") as capacity:
            super().init_regret_trainers()
        for trainer in self.regret_trainers:
            self._reservoir(trainer, capacity)
            if hasattr(trainer, "discount_offset"):
                trainer.discount_offset = 1.0

    def init_q_value_trainer(self):
        with self._initial_capacity("baseline_buffer_size") as capacity:
            super().init_q_value_trainer()
        trainer = self.q_value_trainer
        trainer.extra_train_step = 0
        if self.replay_encoding == PACKED_ENCODING:
            trainer.buffer_size = capacity
            trainer.buffer = PackedCircularBuffer(
                capacity, trainer.input_size, trainer.state_size, trainer.output_size,
                self.device, derive_next_state=True)

    def _training_elapsed_seconds(self):
        return self.elapsed_before_resume + super()._training_elapsed_seconds()

    def iteration(self):
        self.safe_to_snapshot = False
        super().iteration()
        self.safe_to_snapshot = True
        if self.after_iteration_callback is not None:
            import time
            started = time.perf_counter()
            try:
                self.after_iteration_callback(self)
            finally:
                self._checkpoint_overhead_seconds += time.perf_counter() - started


class PaperDCFRPlus(PaperReplayMixin, timed.TimedSolverMixin, VRDeepDCFRPlus):
    pass


class PaperPDCFRPlus(PaperReplayMixin, timed.TimedSolverMixin, VRDeepPDCFRPlus):
    pass


class ParallelPaperDCFRPlus(ParallelCollectionMixin, PaperDCFRPlus):
    pass


class ParallelPaperPDCFRPlus(ParallelCollectionMixin, PaperPDCFRPlus):
    pass


def _configuration(training_config):
    config = dict(training_config)
    variant = config.pop("replication_variant")
    if variant not in ("dcfr_plus", "pdcfr_plus"):
        raise ValueError("Unknown paper replication variant")
    if config.get("game_name") != "FHP" or "feature_encoder_id" in config:
        raise ValueError("Paper replication requires raw FHP inputs")
    if config.get("replay_encoding") not in (PACKED_ENCODING, DENSE_ENCODING):
        raise ValueError("Specify the raw replay encoding explicitly")
    return variant, config


def make_sequential_solver(seed, training_config):
    """Worker inference and dense/packed correctness reference; never starts Ray."""
    variant, config = _configuration(training_config)
    cls = PaperDCFRPlus if variant == "dcfr_plus" else PaperPDCFRPlus
    return timed.make_solver(seed, config, solver_class=cls)


def make_solver(seed, training_config, *, smoke=False, pool_factory=RayTraversalPool):
    variant, config = _configuration(training_config)
    cls = ParallelPaperDCFRPlus if variant == "dcfr_plus" else ParallelPaperPDCFRPlus

    def construct(**kwargs):
        return cls(collector_config=training_config, run_seed=seed, pool_factory=pool_factory,
                   object_store_bytes=SMOKE_OBJECT_STORE_BYTES if smoke else OBJECT_STORE_BYTES,
                   **kwargs)

    solver = timed.make_solver(seed, config, solver_class=construct)
    solver.max_wall_clock_seconds = 120 * 3600
    return solver
