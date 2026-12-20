"""Bit packing must preserve every sampled tensor and learner update."""

import copy
import logging
import random

import numpy as np
import pytest
import torch

from vr_deep_cfr.packed_replay import (
    PackedCircularBuffer, PackedReservoirBuffer, pack_binary, unpack_binary, validate_packed,
)
from vr_deep_cfr.solver import CircularBuffer, RegretTrainer, ReservoirBuffer


def assert_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("width", [1, 8, 19, 190, 380])
def test_codec_roundtrip_float32_bits_and_padding(width):
    rows = np.random.default_rng(7).integers(0, 2, (17, width)).astype(np.float32)
    packed = pack_binary(rows, width)
    assert packed.shape == (17, (width + 7) // 8)
    assert packed.dtype == np.uint8
    assert np.array_equal(unpack_binary(packed, width).view(np.uint32), rows.view(np.uint32))
    assert np.array_equal(unpack_binary(packed[0], width), rows[0])
    assert unpack_binary(packed[:0], width).shape == (0, width)
    if width % 8:
        corrupt = packed.copy()
        corrupt[0, -1] |= np.uint8(128)
        with pytest.raises(ValueError, match="unused bits"):
            validate_packed(corrupt, width)


@pytest.mark.parametrize("bad", [.5, -1, np.nan, np.inf, 1 + 1e-12, -0.0, 1j])
def test_invalid_features_fail_before_reservoir_rng_and_mutation(bad):
    replay = PackedReservoirBuffer(1, 19, 3)
    replay.add(np.zeros(19), [1, 2, 3], [1, 0, 1], 1)
    before = (copy.deepcopy(replay.__dict__), np.random.get_state(), random.getstate())
    features = np.array([bad] + [0.] * 18)
    with pytest.raises(ValueError):
        replay.add(features, [4, 5, 6], [0, 1, 1], 2)
    assert_equal(replay.__dict__, before[0])
    assert_equal(np.random.get_state(), before[1])
    assert_equal(random.getstate(), before[2])


@pytest.mark.parametrize("bad", [np.zeros(3, dtype=np.int64), np.zeros(2, dtype=np.uint8),
                                  np.array([0, 0, 128], dtype=np.uint8),
                                  np.zeros((1, 3), dtype=np.uint8)])
def test_invalid_packed_row_fails_before_admission(bad):
    replay = PackedReservoirBuffer(1, 19, 3)
    replay.add(np.zeros(19), [1, 2, 3], [1, 0, 1], 1)
    before = (copy.deepcopy(replay.__dict__), np.random.get_state())
    with pytest.raises(ValueError):
        replay.add_packed(bad, [4, 5, 6], [0, 1, 1], 2)
    assert_equal(replay.__dict__, before[0])
    assert_equal(np.random.get_state(), before[1])


@pytest.mark.parametrize("prepacked", [False, True])
@pytest.mark.parametrize("sample_count", [-1, 1, 7, 99])
def test_reservoir_replacement_sampling_reset_and_rng_parity(prepacked, sample_count):
    rows = np.random.default_rng(7).integers(0, 2, (71, 190)).astype(np.float32)
    results = []
    for cls in (ReservoirBuffer, PackedReservoirBuffer):
        replay = cls(17, 190, 3)
        np.random.seed(201)
        for i, row in enumerate(rows):
            if prepacked and cls is PackedReservoirBuffer:
                replay.add_packed(pack_binary(row, 190), [i / 7, -i / 3, 1], [1, 0, 1], i)
            else:
                replay.add(row, [i / 7, -i / 3, 1], [1, 0, 1], i)
        random.seed(71)
        results.append((copy.deepcopy(replay.sample(sample_count)), np.random.get_state(),
                        random.getstate(), replay.cur_id))
        storage = replay.infostate_buf
        replay.reset()
        assert replay.infostate_buf is storage and replay.cur_id == 0
        replay.add(rows[0], [1, 2, 3], [1, 0, 1], 9)
        results[-1] += (replay.sample(),)
    assert_equal(*results)


@pytest.mark.parametrize("derive", [False, True])
@pytest.mark.parametrize("sample_count", [-1, 1, 5])
def test_critic_wraparound_terminal_states_sampling_and_reset(derive, sample_count):
    rng = np.random.default_rng(7)
    buffers = [CircularBuffer(19, 380, 190, 3, derive_next_state=derive),
               PackedCircularBuffer(19, 380, 190, 3, derive_next_state=derive)]
    for _ in range(2):
        for i in range(61):
            history, next_history = rng.integers(0, 2, (2, 380)).astype(np.float32)
            player, done = i % 2, int(i % 3 == 0)
            state = np.zeros(190) if done else next_history.reshape(2, 190)[player]
            for replay in buffers:
                replay.add(history, i % 3, next_history, state, [1, 0, 1], player, done, i / 7)
        results = []
        for replay in buffers:
            random.seed(77)
            samples, indices = replay.sample(sample_count, return_indices=True)
            results.append((samples, random.getstate(), replay.cur_id, len(replay),
                            replay.next_states(indices),
                            replay.gather(indices, include_next_state=False)))
            storage = replay.history_buf
            replay.reset()
            assert replay.history_buf is storage and replay.cur_id == replay.size == 0
        assert_equal(*results)
    assert buffers[1].history_buf.shape == (19, 48)
    if derive:
        assert buffers[1].next_state_buf is None


@pytest.mark.parametrize("field", ["history", "next_history", "next_state"])
def test_invalid_critic_features_do_not_partially_overwrite(field):
    replay = PackedCircularBuffer(1, 38, 19, 3)
    kwargs = dict(history=np.zeros(38), action=1, next_history=np.ones(38),
                  next_state=np.zeros(19), next_legal_actions_mask=[1, 1, 1],
                  next_player=1, done=0, reward=1 / 7)
    replay.add(**kwargs)
    before = copy.deepcopy(replay.__dict__)
    kwargs[field][0] = .5
    with pytest.raises(ValueError, match="exactly binary"):
        replay.add(**kwargs)
    assert_equal(replay.__dict__, before)


def test_exact_array_footprint_and_original_metadata_dtypes():
    reservoir = PackedReservoirBuffer(10, 190, 3)
    critic = PackedCircularBuffer(10, 380, 190, 3, derive_next_state=True)
    assert sum(v.nbytes for v in vars(reservoir).values() if isinstance(v, np.ndarray)) == 520
    assert sum(v.nbytes for v in vars(critic).values() if isinstance(v, np.ndarray)) == 1480
    assert reservoir.q_value_buf.dtype == reservoir.iteration_buf.dtype == np.float32
    assert reservoir.q_value_mask_buf.dtype == np.float32
    assert critic.action_buf.dtype == critic.next_player_buf.dtype == critic.done_buf.dtype == np.int64
    assert critic.next_legal_actions_mask_buf.dtype == np.int64
    assert critic.reward_buf.dtype == np.float32


def test_regret_training_weights_optimizer_and_rng_are_identical():
    rows = np.random.default_rng(9).integers(0, 2, (50, 19)).astype(np.float32)
    results = []
    for cls in (ReservoirBuffer, PackedReservoirBuffer):
        np.random.seed(17)
        random.seed(17)
        torch.manual_seed(17)
        trainer = RegretTrainer(19, 3, [8, 8], .001, 17, 7, 4,
                                logging.getLogger(__name__), True)
        trainer.buffer = cls(17, 19, 3)
        for i, row in enumerate(rows):
            trainer.add_data(row, [i / 7, -i / 3, 1], [1, 0, 1], i + 1)
        loss = trainer.train_model(2)
        results.append((copy.deepcopy(trainer.model.state_dict()),
                        copy.deepcopy(trainer.target_model.state_dict()),
                        copy.deepcopy(trainer.optimizer.state_dict()), loss,
                        np.random.get_state(), random.getstate(), torch.get_rng_state()))
    assert_equal(*results)
