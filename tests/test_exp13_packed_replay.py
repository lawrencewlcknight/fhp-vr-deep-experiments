"""Lossless rich-AE packing, replay retention and RNG equivalence."""

from copy import deepcopy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.fhp.exp13_vr_deep_rich_ae_72h.packed_replay import (
    FEATURE_ENCODING, FEATURE_SPECS, MixedCircularBuffer, MixedReservoirBuffer,
    decode_features, encode_features, feature_specs, install_solver_buffers,
    pack_features, storage_metadata, validate_packed,
)
from vr_deep_cfr.solver import CircularBuffer, ReservoirBuffer
from vr_deep_cfr.parallel_solver import append_reservoir


def exact(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.shape == right.shape
        exact(left.detach().cpu().numpy(), right.detach().cpu().numpy())
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert left.tobytes() == right.tobytes()
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            exact(a, b)
    else:
        assert left == right


def rows(width, count=41):
    rng = np.random.default_rng(width)
    prefix = FEATURE_SPECS[width]["binary_prefix"]
    result = np.empty((count, width), dtype=np.float32)
    result[:, :prefix] = rng.integers(0, 2, (count, prefix))
    # Exercise all finite float32 bit patterns, including subnormals and -0.
    bits = rng.integers(0, 2**32, (count, width - prefix), dtype=np.uint32)
    bad = (bits & np.uint32(0x7f800000)) == np.uint32(0x7f800000)
    bits[bad] &= np.uint32(0xff7fffff)
    result[:, prefix:] = bits.view(np.float32)
    result[:, prefix] = np.float32(-0.0)
    return result


@pytest.mark.parametrize("width", (231, 359))
def test_random_continuous_bits_padding_views_and_float32_insertion(width):
    dense = rows(width)
    encoded = pack_features(dense, width)
    assert encoded.dtype == np.uint8
    assert encoded.shape == (len(dense), FEATURE_SPECS[width]["packed_bytes"])
    exact(decode_features(encoded, width), dense)
    exact(decode_features(encoded[0], width), dense[0])
    exact(decode_features(encoded[::2], width), dense[::2])
    exact(decode_features(encoded[:0], width), dense[:0])
    exact(encode_features(encoded, width), encoded)
    # Original dense replay rounds on insertion. Preserve that exact conversion.
    values64 = dense[:3].astype(np.float64)
    exact(decode_features(pack_features(values64, width), width), values64.astype(np.float32))
    prefix_bytes = (FEATURE_SPECS[width]["binary_prefix"] + 7) // 8
    corrupt = encoded.copy()
    corrupt[0, prefix_bytes - 1] |= np.uint8(128)
    with pytest.raises(ValueError, match="unused bits"):
        validate_packed(corrupt, width)
    corrupt = encoded.copy()
    corrupt[0, prefix_bytes:prefix_bytes + 4] = np.asarray([np.inf], dtype="<f4").view(np.uint8)
    with pytest.raises(ValueError, match="nonfinite"):
        validate_packed(corrupt, width)


def test_all_pinned_rich_ae_reference_vectors_roundtrip_bitwise():
    fixture = json.loads((Path(__file__).parent / "fixtures/rich_ae_ucv_exp38.json").read_text())
    for record in fixture["states"]:
        for features in record["player"]:
            dense = np.asarray(features, dtype=np.float32)
            exact(decode_features(pack_features(dense, 231), 231), dense)
        dense = np.asarray(record["critic"], dtype=np.float32)
        exact(decode_features(pack_features(dense, 359), 359), dense)


def test_invalid_features_fail_before_reservoir_rng_or_mutation():
    replay = MixedReservoirBuffer(1, 231, 3)
    replay.add(rows(231, 1)[0], [1, 2, 3], [1, 0, 1], 1)
    good = rows(231, 1)[0]
    invalid = []
    for bad in (.5, -1., -0., np.nan, np.inf, 1 + 1e-12):
        candidate = good.astype(np.float64)
        candidate[0] = bad
        invalid.append(candidate)
    candidate = good.copy()
    candidate[-1] = np.inf
    invalid.extend((candidate, np.zeros(230), np.zeros((1, 231)),
                    np.zeros(231, dtype=np.complex64), np.zeros(389, dtype=np.uint8)))
    encoded = pack_features(good, 231)
    encoded[17] |= np.uint8(128)
    invalid.append(encoded)
    before = deepcopy(replay.__dict__), np.random.get_state(), random.getstate()
    for bad in invalid:
        with pytest.raises(ValueError):
            replay.add(bad, [4, 5, 6], [0, 1, 1], 2)
        exact(replay.__dict__, before[0])
        exact(np.random.get_state(), before[1])
        exact(random.getstate(), before[2])


def test_reservoir_retention_samples_rng_and_encoded_worker_overflow_match_dense():
    dense_rows = rows(231, 71)
    snapshots = []
    for cls in (ReservoirBuffer, MixedReservoirBuffer):
        replay = cls(17, 231, 3)
        np.random.seed(201)
        for i, row in enumerate(dense_rows):
            value = pack_features(row, 231) if cls is MixedReservoirBuffer and i % 2 else row
            replay.add(value, [i / 7, -i / 3, 1], [1, 0, 1], i)
        random.seed(71)
        samples, indices = replay.sample(7, return_indices=True)
        snapshots.append((samples, indices, replay.sample(), np.random.get_state(),
                          random.getstate(), replay.cur_id))
        storage = replay.infostate_buf
        replay.reset()
        assert replay.infostate_buf is storage and replay.cur_id == 0
    exact(*snapshots)
    # The frozen worker merge bulk-copies packed rows then calls add on overflow.
    snapshots = []
    for cls in (ReservoirBuffer, MixedReservoirBuffer):
        replay = cls(17, 231, 3)
        columns = dict(infostate_buf=pack_features(dense_rows, 231) if cls is MixedReservoirBuffer else dense_rows,
                       q_value_buf=np.ones((71, 3), np.float32),
                       q_value_mask_buf=np.ones((71, 3), np.float32),
                       iteration_buf=np.arange(71, dtype=np.float32).reshape(-1, 1))
        np.random.seed(9)
        append_reservoir(replay, columns)
        snapshots.append((replay.sample(), np.random.get_state(), replay.cur_id))
    exact(*snapshots)


def test_circular_wraparound_samples_cached_next_states_and_rng_match_dense():
    histories, states = rows(359, 61), rows(231, 61)
    buffers = (CircularBuffer(19, 359, 231, 3), MixedCircularBuffer(19, 359, 231, 3))
    for i in range(61):
        for replay in buffers:
            current, following, state = histories[i], histories[(i + 1) % 61], states[i]
            if isinstance(replay, MixedCircularBuffer) and i % 2:
                current, following, state = pack_features(current, 359), pack_features(following, 359), pack_features(state, 231)
            replay.add(current, i % 3, following, state, [1, 0, 1], i % 2, i % 3 == 0, i / 7)
    snapshots = []
    for replay in buffers:
        random.seed(77)
        samples, indices = replay.sample(5, return_indices=True)
        snapshots.append((samples, replay.next_states(indices), replay.gather(indices, include_next_state=False),
                          replay.sample(), random.getstate(), replay.cur_id, replay.size))
        storage = replay.history_buf
        replay.reset()
        assert replay.history_buf is storage and replay.cur_id == replay.size == 0
    exact(*snapshots)


def test_invalid_later_critic_field_cannot_partially_overwrite():
    replay = MixedCircularBuffer(1, 359, 231, 3)
    history, state = rows(359, 1)[0], rows(231, 1)[0]
    replay.add(history, 1, history, state, [1, 0, 1], 0, 0, 1.)
    before = deepcopy(replay.__dict__)
    bad = state.copy()
    bad[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        replay.add(history, 2, history, bad, [1, 1, 1], 1, 1, 2.)
    exact(replay.__dict__, before)


def solver_buffers(capacity=10):
    return SimpleNamespace(
        regret_trainers=[SimpleNamespace(buffer=ReservoirBuffer(capacity, 231, 3)) for _ in range(2)],
        ave_policy_trainer=SimpleNamespace(buffer=ReservoirBuffer(capacity, 231, 3)),
        q_value_trainer=SimpleNamespace(buffer=CircularBuffer(capacity, 359, 231, 3)))


def test_empty_install_exact_capacity_metadata_rng_and_nonempty_guard():
    solver = solver_buffers()
    rng = np.random.get_state(), random.getstate(), torch.get_rng_state().clone()
    assert install_solver_buffers(solver) is solver
    trainers = (*solver.regret_trainers, solver.ave_policy_trainer, solver.q_value_trainer)
    assert all(t.buffer.buffer_size == 10 for t in trainers)
    sizes = [sum(array.nbytes for array in vars(t.buffer).values() if isinstance(array, np.ndarray)) for t in trainers]
    assert sizes == [4180, 4180, 4180, 18420]
    assert sum(sizes) * 100000 == 3_096_000_000
    exact((np.random.get_state(), random.getstate(), torch.get_rng_state()), rng)
    assert feature_specs(solver.q_value_trainer.buffer)["next_state_buf"] == dict(
        feature_count=231, binary_prefix=138, packed_bytes=390)
    assert storage_metadata(solver.q_value_trainer.buffer) == dict(
        feature_encoding=FEATURE_ENCODING,
        feature_dimensions=dict(history_buf=359, next_history_buf=359, next_state_buf=231),
        feature_binary_prefixes=dict(history_buf=190, next_history_buf=190, next_state_buf=138),
        feature_storage_widths=dict(history_buf=700, next_history_buf=700, next_state_buf=390))
    assert solver.q_value_trainer.buffer.action_buf.dtype == np.int64
    assert solver.q_value_trainer.buffer.reward_buf.dtype == np.float32
    assert solver.ave_policy_trainer.buffer.q_value_buf.dtype == np.float32
    original = [t.buffer for t in trainers]
    install_solver_buffers(solver)
    assert all(t.buffer is b for t, b in zip(trainers, original))
    solver = solver_buffers()
    original = solver.regret_trainers[0].buffer
    solver.q_value_trainer.buffer.add(rows(359, 1)[0], 0, rows(359, 1)[0], rows(231, 1)[0], [1, 1, 1], 0, 0, 0.)
    with pytest.raises(ValueError, match="empty"):
        install_solver_buffers(solver)
    assert solver.regret_trainers[0].buffer is original


def test_unsupported_representation_and_derived_next_state_are_rejected():
    with pytest.raises(ValueError):
        MixedReservoirBuffer(10, 190, 3)
    with pytest.raises(ValueError):
        MixedCircularBuffer(10, 359, 231, 3, derive_next_state=True)
    with pytest.raises(ValueError):
        pack_features(np.zeros(380), 380)


def test_original_and_mixed_traversal_workers_return_identical_rows_and_rng():
    from experiments.fhp.exp8_vr_deep_rich_ae_48h import config as rich_config
    from experiments.fhp.exp2_vr_deep_lossless_24h.train import make_solver as sequential_solver
    from experiments.fhp.exp13_vr_deep_rich_ae_72h import packed_parallel
    from vr_deep_cfr import parallel_solver as parallel

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cfg = rich_config.smoke_config()
        learner = sequential_solver(0, cfg)
        learner.num_iteration = 1
        dense_worker = parallel.TraversalWorker(cfg, 0, 3, 5)
        mixed_worker = packed_parallel.MixedTraversalWorker(cfg, 0, 3, 5)
        dimensions = dict(infostate_buf=231, history_buf=359, next_history_buf=359, next_state_buf=231)
        for player in (0, 1):
            snapshot = parallel.inference_snapshot(learner, player)
            dense = dense_worker.collect(5, player, 1, snapshot)
            dense_rng = dense_worker.solver._capture_rng_state()
            mixed = mixed_worker.collect(5, player, 1, snapshot)
            exact(dense_rng, mixed_worker.solver._capture_rng_state())
            for field in ("worker_id", "token", "seed", "traversals", "nodes"):
                assert dense[field] == mixed[field]
            for kind in ("regret", "policy", "critic"):
                decoded = {key: decode_features(array, dimensions[key]) if key in dimensions else array
                           for key, array in mixed[kind].items()}
                exact(dense[kind], decoded)
            assert mixed["payload_bytes"] < dense["payload_bytes"]
            buffer = mixed_worker.solver.ave_policy_trainer.buffer
            payload = deepcopy(mixed["policy"])
            assert packed_parallel.validate_rows(buffer, payload) == len(payload["infostate_buf"])
            assert len(payload["infostate_buf"]) > 0
            payload["infostate_buf"][0, 17] |= np.uint8(128)
            with pytest.raises(ValueError, match="unused bits"):
                packed_parallel.validate_rows(buffer, payload)
    finally:
        torch.set_num_threads(previous_threads)


def test_mixed_actor_staging_keeps_original_overflow_failures():
    from experiments.fhp.exp13_vr_deep_rich_ae_72h.packed_parallel import (
        MixedStagingCircular, MixedStagingReservoir,
    )
    reservoir = MixedStagingReservoir(1, 231, 3)
    reservoir.add(np.zeros(231), [0, 0, 0], [1, 1, 1], 1)
    before = deepcopy(reservoir.__dict__), np.random.get_state()
    with pytest.raises(RuntimeError, match="drop rows"):
        reservoir.add(np.zeros(231), [0, 0, 0], [1, 1, 1], 1)
    exact((reservoir.__dict__, np.random.get_state()), before)
    critic = MixedStagingCircular(1, 359, 231, 3)
    sample = (np.zeros(359), 1, np.zeros(359), np.zeros(231), [1, 1, 1], 0, 0, 0.)
    critic.add(*sample)
    before = deepcopy(critic.__dict__), np.random.get_state()
    with pytest.raises(RuntimeError, match="overwrite"):
        critic.add(*sample)
    exact((critic.__dict__, np.random.get_state()), before)
