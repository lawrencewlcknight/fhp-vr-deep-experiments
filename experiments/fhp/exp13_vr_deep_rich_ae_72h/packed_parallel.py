"""Use mixed replay storage with the frozen learner's collection algorithms.

Private function bindings select new buffer classes and validation without
changing any historical module global, learner arithmetic, or RNG operation.
"""

from types import FunctionType

import numpy as np

from experiments.fhp.exp6_vr_deep_ray8_48h import train as original
from vr_deep_cfr import parallel_solver as parallel
from .packed_replay import (FEATURE_ENCODING, MixedCircularBuffer,
                            MixedReservoirBuffer, feature_specs,
                            install_solver_buffers, validate_packed)


def bind(function, **overrides):
    namespace = dict(function.__globals__)
    namespace.update(overrides)
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


class MixedStagingReservoir(parallel.StagingReservoir, MixedReservoirBuffer):
    """Original bounded append-only actor staging with packed feature rows."""


class MixedStagingCircular(parallel.StagingCircular, MixedCircularBuffer):
    """Original bounded critic staging with packed current and next inputs."""


def replay_bytes(solver):
    trainers = (*solver.regret_trainers, solver.ave_policy_trainer, solver.q_value_trainer)
    return sum(value.nbytes for trainer in trainers for value in vars(trainer.buffer).values()
               if isinstance(value, np.ndarray))


class MixedTraversalWorker(parallel.TraversalWorker):
    __init__ = bind(parallel.TraversalWorker.__init__,
                    StagingReservoir=MixedStagingReservoir,
                    StagingCircular=MixedStagingCircular)

    def ping(self):
        return dict(super().ping(), replay_feature_encoding=FEATURE_ENCODING,
                    replay_capacity_bytes=replay_bytes(self.solver))

    def touch_replay_capacity(self):
        """Cloud memory gate only: materialize empty staging pages, without RNG."""
        for trainer in (*self.solver.regret_trainers, self.solver.ave_policy_trainer,
                        self.solver.q_value_trainer):
            if len(trainer.buffer):
                raise ValueError("Memory gate requires fresh empty staging buffers")
            for value in vars(trainer.buffer).values():
                if isinstance(value, np.ndarray):
                    value.fill(0)
        return self.ping()


class MixedRayTraversalPool(parallel.RayTraversalPool):
    _original_init = bind(parallel.RayTraversalPool.__init__,
                          TraversalWorker=MixedTraversalWorker)

    def __init__(self, *args, **kwargs):
        self._original_init(*args, **kwargs)
        try:
            if any(row.get("replay_feature_encoding") != FEATURE_ENCODING
                   for row in self.metadata["workers"]):
                raise ValueError("Traversal workers must use mixed packed replay")
            self.metadata["replay_feature_encoding"] = FEATURE_ENCODING
        except BaseException:
            self.close()
            raise


def validate_rows(buffer, rows):
    count = parallel.validate_rows(buffer, rows)
    for key, spec in feature_specs(buffer).items():
        validate_packed(rows[key], spec["feature_count"])
    return count


class MixedResumableSolver(original.ResumableParallelSolver):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        try:
            install_solver_buffers(self)
        except BaseException:
            self.close()
            raise

    _collect_parallel = bind(parallel.ParallelVRDeepPDCFRPlus._collect_parallel,
                             validate_rows=validate_rows)


_make_solver = bind(original.make_solver, ResumableParallelSolver=MixedResumableSolver)


def make_solver(seed, training_config, *, smoke=False, pool_factory=MixedRayTraversalPool):
    return _make_solver(seed, training_config, smoke=smoke, pool_factory=pool_factory)
