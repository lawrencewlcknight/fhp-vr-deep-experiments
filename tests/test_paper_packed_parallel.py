"""Raw paper solvers preserve numerical updates through packed Ray staging.

InlinePool exercises the real worker and central merge code deterministically;
it does not establish real-Ray process isolation or throughput.
"""

from copy import deepcopy

import numpy as np
import pytest
import torch

from benchmarks.vr_deep_efficiency import assert_exact
from experiments.fhp.exp1_vr_deep_pdcfr_24h import config as raw_reference
from test_vr_deep_parallel import InlinePool
from vr_deep_cfr import parallel_solver as parallel
from vr_deep_cfr.packed_replay import PackedReservoirBuffer, unpack_binary
from vr_deep_cfr.paper_replication import (
    DENSE_ENCODING, PACKED_ENCODING, make_sequential_solver, make_solver,
)
from vr_deep_cfr.solver import ReservoirBuffer


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def raw_smoke_config(variant, encoding):
    config = raw_reference.smoke_config()
    config.update(replication_variant=variant, replay_encoding=encoding,
                  num_traversals=16, num_layers=2, num_hiddens=8,
                  alpha=2.0 if variant == "dcfr_plus" else 2.3,
                  gamma=2.0, max_num_iterations=3)
    if variant == "dcfr_plus":
        config.pop("reinitialize_imm_regret_networks")
    for prefix in ("advantage", "ave_policy", "baseline"):
        config[prefix + "_buffer_size"] = 5
        config[prefix + "_batch_size"] = 2
        config[prefix + "_network_train_steps"] = 2
    return config


class RecordingInlinePool(InlinePool):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phases = []

    def collect(self, *args):
        results, timing = super().collect(*args)
        self.phases.append(deepcopy(results))
        return results, timing


def logical_state(solver):
    trainers = [*solver.regret_trainers, solver.ave_policy_trainer, solver.q_value_trainer]
    result = dict(
        trainers=[], rng=deepcopy(solver._capture_rng_state()),
        counters=(solver.num_iteration, solver.episode, solver.nodes_touched),
        average_policy_loss=solver._last_average_policy_loss,
    )
    for trainer in trainers:
        buffer = trainer.buffer
        size = min(len(buffer), buffer.buffer_size)
        result["trainers"].append(dict(
            modules={name: deepcopy(value.state_dict()) for name, value in vars(trainer).items()
                     if isinstance(value, torch.nn.Module)},
            optimizers={name: deepcopy(value.state_dict()) for name, value in vars(trainer).items()
                        if isinstance(value, torch.optim.Optimizer)},
            replay=deepcopy(buffer.gather(slice(0, size))),
            counts=(buffer.cur_id, size, buffer.buffer_size),
        ))
    if hasattr(solver, "parallel_totals"):
        result["parallel_counts"] = {key: solver.parallel_totals[key] for key in
                                     ("collections", "traversals", "regret_rows", "policy_rows", "critic_rows")}
    return result


def decoded_payload(result, encoding):
    decoded = {}
    dimensions = dict(infostate_buf=190, history_buf=380, next_history_buf=380)
    for name in ("regret", "policy", "critic"):
        decoded[name] = {
            key: unpack_binary(array, dimensions[key])
            if encoding == PACKED_ENCODING and key in dimensions else array
            for key, array in result[name].items()
        }
    for key in ("worker_id", "token", "seed", "traversals", "nodes"):
        decoded[key] = result[key]
    return decoded


@pytest.mark.parametrize("variant", ["dcfr_plus", "pdcfr_plus"])
@pytest.mark.parametrize("use_parallel", [False, True])
def test_three_iterations_dense_packed_models_replay_rng_and_steps(variant, use_parallel):
    runs = []
    for encoding in (DENSE_ENCODING, PACKED_ENCODING):
        config = raw_smoke_config(variant, encoding)
        solver = (make_solver(3, config, smoke=True, pool_factory=RecordingInlinePool)
                  if use_parallel else make_sequential_solver(3, config))
        pool = solver.pool if use_parallel else None
        solver.logger._verbose = False
        states = []
        try:
            assert solver.infostate_size == 190
            assert solver.q_value_trainer.input_size == 380
            assert solver.q_value_trainer.extra_train_step == 0
            assert solver.q_value_trainer.buffer.next_state_buf is None
            for trainer in solver.regret_trainers:
                assert hasattr(trainer, "imm_model") == (variant == "pdcfr_plus")
                if variant == "dcfr_plus":
                    assert trainer.discount_offset == 1.0
            if pool is not None:
                assert len(pool.workers) == 8
                for worker in pool.workers:
                    assert worker.solver.infostate_size == 190
                    assert hasattr(worker.solver.regret_trainers[0], "imm_model") == (variant == "pdcfr_plus")
            for iteration in range(1, 4):
                solver.iteration()
                states.append(logical_state(solver))
                assert solver.num_iteration == iteration
                assert solver.episode == iteration * 2 * config["num_traversals"]
                assert solver.safe_to_snapshot
                # Each critic phase resets Adam; N configured updates means N.
                optimizer = solver.q_value_trainer.optimizer.state_dict()
                assert optimizer["state"]
                assert {int(state["step"].item()) for state in optimizer["state"].values()} == {2}
                assert len(solver.q_value_trainer.buffer) == 5
                assert solver.ave_policy_trainer.buffer.cur_id > 5
            solver.train_average_policy()
            states.append(logical_state(solver))
            if pool is not None:
                assert len(pool.phases) == 6
                assert [tuple(snapshot["token"]) for snapshot in pool.calls] == [
                    (iteration, player) for iteration in range(1, 4) for player in range(2)]
                for snapshot in pool.calls:
                    assert all(("imm_model" in states) == (variant == "pdcfr_plus")
                               for states in snapshot["regrets"])
                for phase in pool.phases:
                    assert len(phase) == 8
                    assert [row["traversals"] for row in phase] == [2] * 8
                    for row in phase:
                        assert "next_state_buf" not in row["critic"]
                        for kind in ("regret", "policy"):
                            features = row[kind]["infostate_buf"]
                            assert features.shape[1] == (24 if encoding == PACKED_ENCODING else 190)
                            assert features.dtype == (np.uint8 if encoding == PACKED_ENCODING else np.float32)
                        for key in ("history_buf", "next_history_buf"):
                            assert row["critic"][key].shape[1] == (48 if encoding == PACKED_ENCODING else 380)
                        assert row["critic"]["history_buf"].shape[0] == (
                            row["regret"]["infostate_buf"].shape[0] + row["policy"]["infostate_buf"].shape[0])
                payloads = [[decoded_payload(row, encoding) for row in phase] for phase in pool.phases]
            else:
                payloads = None
            runs.append((states, payloads))
        finally:
            if use_parallel:
                solver.close()
                assert pool.closed
    assert_exact(*runs)


def test_packed_staging_merge_overflow_calls_packed_admission(monkeypatch):
    source = parallel.PackedStagingReservoir(30, 190, 3)
    features = np.random.default_rng(5).integers(0, 2, (30, 190)).astype(np.float32)
    for i, row in enumerate(features):
        source.add(row, [i / 7, -i / 3, 1], [1, 0, 1], i + 1)
    rows = parallel.packed(source)
    actual = PackedReservoirBuffer(5, 190, 3)
    reference = ReservoirBuffer(5, 190, 3)
    assert parallel.validate_rows(actual, rows) == 30
    calls = []
    original = actual.add_packed

    def admit(*args):
        calls.append(args[0].copy())
        return original(*args)

    def reject_dense(*args):
        raise AssertionError("Packed overflow must not re-encode physical bytes as raw features")

    monkeypatch.setattr(actual, "add_packed", admit)
    monkeypatch.setattr(actual, "add", reject_dense)
    np.random.seed(44)
    parallel.append_reservoir(actual, rows)
    after = np.random.get_state()
    np.random.seed(44)
    for i, row in enumerate(features):
        reference.add(row, [i / 7, -i / 3, 1], [1, 0, 1], i + 1)
    assert len(calls) == 25
    assert all(row.shape == (24,) and row.dtype == np.uint8 for row in calls)
    assert actual.cur_id == reference.cur_id == 30
    assert_exact(actual.gather(slice(0, 5)), reference.gather(slice(0, 5)))
    assert_exact(after, np.random.get_state())


def test_packed_staging_bounds_do_not_drop_or_overwrite_rows():
    reservoir = parallel.PackedStagingReservoir(1, 190, 3)
    reservoir.add(np.zeros(190), np.zeros(3), np.ones(3), 1)
    with pytest.raises(RuntimeError, match="drop rows"):
        reservoir.add(np.zeros(190), np.zeros(3), np.ones(3), 1)
    critic = parallel.PackedStagingCircular(1, 380, 190, 3, derive_next_state=True)
    row = (np.zeros(380), 1, np.ones(380), np.ones(190), np.ones(3), 0, 0, 1.)
    critic.add(*row)
    with pytest.raises(RuntimeError, match="overwrite"):
        critic.add(*row)
    assert reservoir.infostate_buf.shape == (1, 24)
    assert critic.history_buf.shape == critic.next_history_buf.shape == (1, 48)
    assert critic.next_state_buf is None
