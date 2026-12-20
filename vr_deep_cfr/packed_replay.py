"""Lossless storage for the authors' raw binary FHP replay inputs.

Only feature storage changes. Targets, masks, iteration weights and critic
metadata retain their original dtypes; admission and minibatch RNGs are
unchanged. Decode selected rows before the original float32 learning path.
"""

import numpy as np

from .solver import CircularBuffer, ReservoirBuffer


FEATURE_ENCODING = "binary_packbits_little_v1"


def _feature_count(feature_count):
    if not isinstance(feature_count, (int, np.integer)) or feature_count <= 0:
        raise ValueError("Binary replay feature count must be a positive integer")
    return int(feature_count)


def pack_binary(features, feature_count):
    """Encode one row or a row batch, rejecting any non-binary input."""
    feature_count = _feature_count(feature_count)
    values = np.asarray(features)
    if values.ndim not in (1, 2) or values.shape[-1] != feature_count:
        raise ValueError("Binary replay feature shape mismatch")
    if not (np.issubdtype(values.dtype, np.number) or values.dtype == np.bool_):
        raise ValueError("Binary replay requires exactly binary numeric features")
    if np.issubdtype(values.dtype, np.complexfloating):
        raise ValueError("Binary replay does not support complex features")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("Binary replay requires exactly binary finite features")
    # Packing -0 would change its float32 bits even though it compares equal.
    if np.issubdtype(values.dtype, np.floating) and np.any(np.signbit(values)):
        raise ValueError("Binary replay requires positive zero")
    return np.packbits(values.astype(np.uint8), axis=-1, bitorder="little")


def validate_packed(packed, feature_count):
    """Validate canonical packed rows without unpacking their features."""
    feature_count = _feature_count(feature_count)
    values = np.asarray(packed)
    if (values.dtype != np.uint8 or values.ndim not in (1, 2)
            or values.shape[-1] != (feature_count + 7) // 8):
        raise ValueError("Packed replay requires uint8 rows of the exact packed width")
    remainder = feature_count % 8
    if remainder and np.any(values[..., -1] & np.uint8(255 ^ ((1 << remainder) - 1))):
        raise ValueError("Packed replay has nonzero unused bits")
    return values


def unpack_binary(packed, feature_count):
    values = validate_packed(packed, feature_count)
    return np.unpackbits(values, axis=-1, count=int(feature_count),
                         bitorder="little").astype(np.float32)


class PackedReservoirBuffer(ReservoirBuffer):
    """The original reservoir with bit-packed features and unchanged targets."""

    feature_encoding = FEATURE_ENCODING

    def reset(self):
        if hasattr(self, "cur_id"):
            self.cur_id = 0
            return
        count = _feature_count(self.infostate_size)
        self.infostate_buf = np.empty((self.buffer_size, (count + 7) // 8), dtype=np.uint8)
        self.q_value_buf = np.empty((self.buffer_size, self.action_size), dtype=np.float32)
        self.q_value_mask_buf = np.empty((self.buffer_size, self.action_size), dtype=np.float32)
        self.iteration_buf = np.empty((self.buffer_size, 1), dtype=np.float32)
        self.cur_id = 0

    def add(self, infostate, q_value, q_value_mask, iteration):
        # Validate even a row that the reservoir will later discard, before RNG.
        self.add_packed(pack_binary(infostate, self.infostate_size),
                        q_value, q_value_mask, iteration)

    def add_packed(self, infostate, q_value, q_value_mask, iteration):
        packed = validate_packed(infostate, self.infostate_size)
        if packed.ndim != 1:
            raise ValueError("Reservoir insertion requires one packed feature row")
        if self.cur_id < self.buffer_size:
            self._store_packed(self.cur_id, packed, q_value, q_value_mask, iteration)
        else:
            idx = np.random.randint(low=0, high=self.cur_id + 1)
            if idx < self.buffer_size:
                self._store_packed(idx, packed, q_value, q_value_mask, iteration)
        self.cur_id += 1

    def _store_packed(self, idx, packed, q_value, q_value_mask, iteration):
        self.infostate_buf[idx] = packed
        self.q_value_buf[idx] = q_value
        self.q_value_mask_buf[idx] = q_value_mask
        self.iteration_buf[idx] = iteration

    def add_data(self, idx, infostate, q_value, q_value_mask, iteration):
        packed = pack_binary(infostate, self.infostate_size)
        if packed.ndim != 1:
            raise ValueError("Reservoir insertion requires one feature row")
        self._store_packed(idx, packed, q_value, q_value_mask, iteration)

    def gather(self, idxs):
        data = (unpack_binary(self.infostate_buf[idxs], self.infostate_size),
                self.q_value_buf[idxs], self.q_value_mask_buf[idxs], self.iteration_buf[idxs])
        return tuple(map(self.numpy_to_tensor, data))


class PackedCircularBuffer(CircularBuffer):
    """The original critic replay with exact packed current/next histories."""

    feature_encoding = FEATURE_ENCODING

    def reset(self):
        if hasattr(self, "cur_id"):
            self.cur_id = self.size = 0
            return
        history_count = _feature_count(self.history_size)
        state_count = _feature_count(self.state_size)
        history_shape = (self.buffer_size, (history_count + 7) // 8)
        self.history_buf = np.empty(history_shape, dtype=np.uint8)
        self.action_buf = np.empty(self.buffer_size, dtype=np.int64)
        self.next_history_buf = np.empty(history_shape, dtype=np.uint8)
        self.next_state_buf = (None if self.derive_next_state else
                               np.empty((self.buffer_size, (state_count + 7) // 8), dtype=np.uint8))
        self.next_legal_actions_mask_buf = np.empty(
            (self.buffer_size, self.action_size), dtype=np.int64)
        self.next_player_buf = np.empty(self.buffer_size, dtype=np.int64)
        self.done_buf = np.empty(self.buffer_size, dtype=np.int64)
        self.reward_buf = np.empty(self.buffer_size, dtype=np.float32)
        self.cur_id = self.size = 0

    def add_data(self, idx, history, action, next_history, next_state,
                 next_legal_actions_mask, next_player, done, reward):
        # Validate all stored feature fields before touching any replay column.
        packed_history = pack_binary(history, self.history_size)
        packed_next_history = pack_binary(next_history, self.history_size)
        packed_next_state = (None if self.derive_next_state else
                             pack_binary(next_state, self.state_size))
        if (packed_history.ndim != 1 or packed_next_history.ndim != 1
                or (packed_next_state is not None and packed_next_state.ndim != 1)):
            raise ValueError("Critic insertion requires one feature row")
        self.history_buf[idx] = packed_history
        self.action_buf[idx] = action
        self.next_history_buf[idx] = packed_next_history
        if packed_next_state is not None:
            self.next_state_buf[idx] = packed_next_state
        self.next_legal_actions_mask_buf[idx] = next_legal_actions_mask
        self.next_player_buf[idx] = next_player
        self.done_buf[idx] = done
        self.reward_buf[idx] = reward

    def next_states(self, idxs, next_histories=None):
        if not self.derive_next_state:
            return unpack_binary(self.next_state_buf[idxs], self.state_size)
        if next_histories is None:
            next_histories = unpack_binary(self.next_history_buf[idxs], self.history_size)
        players = self.next_player_buf[idxs]
        states = next_histories.reshape(-1, 2, self.state_size)[np.arange(len(players)), players]
        states[self.done_buf[idxs].astype(bool)] = 0
        return states

    def gather(self, idxs, *, include_next_state=True):
        next_histories = unpack_binary(self.next_history_buf[idxs], self.history_size)
        float_data = (
            unpack_binary(self.history_buf[idxs], self.history_size), next_histories,
            self.next_states(idxs, next_histories) if include_next_state else None,
            self.reward_buf[idxs],
        )
        int_data = (self.next_legal_actions_mask_buf[idxs], self.next_player_buf[idxs],
                    self.action_buf[idxs], self.done_buf[idxs])
        return (*map(self.numpy_to_float_tensor, float_data),
                *map(self.numpy_to_int_tensor, int_data))
