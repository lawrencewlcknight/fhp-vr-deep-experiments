"""Lossless mixed replay for Experiment 13's fixed rich-AE representation.

The known binary prefix is bit-packed; every remaining feature keeps its exact
little-endian float32 bytes. Numeric targets and metadata retain their historical
dtypes. Admission, sampling and RNG semantics come from the frozen base buffers.
"""

import numpy as np

from vr_deep_cfr.solver import CircularBuffer, ReservoirBuffer

FEATURE_ENCODING = "rich_ae_mixed_packbits_float32_v1"
FEATURE_SPECS = {
    231: {"binary_prefix": 138, "packed_bytes": 390},
    359: {"binary_prefix": 190, "packed_bytes": 700},
}
FEATURE_COLUMNS = {
    "infostate_buf": "infostate_size",
    "history_buf": "history_size",
    "next_history_buf": "history_size",
    "next_state_buf": "state_size",
}


def _spec(feature_count):
    if (not isinstance(feature_count, (int, np.integer)) or isinstance(feature_count, (bool, np.bool_))
            or int(feature_count) not in FEATURE_SPECS):
        raise ValueError("Mixed replay supports exactly 231 player or 359 critic features")
    return FEATURE_SPECS[int(feature_count)]


def pack_features(features, feature_count):
    """Encode one row or a batch, matching the old insertion's float32 rounding."""
    spec = _spec(feature_count)
    values = np.asarray(features)
    if values.ndim not in (1, 2) or values.shape[-1] != feature_count:
        raise ValueError("Mixed replay feature shape mismatch")
    if (not (np.issubdtype(values.dtype, np.number) or values.dtype == np.bool_)
            or np.issubdtype(values.dtype, np.complexfloating)):
        raise ValueError("Mixed replay requires real numeric features")
    prefix_count = spec["binary_prefix"]
    prefix = values[..., :prefix_count]
    if not np.all((prefix == 0) | (prefix == 1)):
        raise ValueError("Mixed replay requires an exactly binary prefix")
    if np.issubdtype(prefix.dtype, np.floating) and np.any(np.signbit(prefix)):
        raise ValueError("Mixed replay binary prefix requires positive zero")
    with np.errstate(over="ignore", invalid="ignore"):
        tail = np.ascontiguousarray(values[..., prefix_count:], dtype="<f4")
    if not np.isfinite(tail).all():
        raise ValueError("Mixed replay requires finite float32 continuous features")
    bits = np.packbits(prefix.astype(np.uint8), axis=-1, bitorder="little")
    return np.concatenate((bits, tail.view(np.uint8)), axis=-1)


def validate_packed(packed, feature_count):
    """Validate dtype, exact width, zero padding and finite continuous values."""
    spec = _spec(feature_count)
    values = np.asarray(packed)
    if (values.dtype != np.uint8 or values.ndim not in (1, 2)
            or values.shape[-1] != spec["packed_bytes"]):
        raise ValueError("Packed mixed replay requires uint8 rows of the exact width")
    prefix_count = spec["binary_prefix"]
    byte_count = (prefix_count + 7) // 8
    unused_mask = np.uint8(255 ^ ((1 << (prefix_count % 8)) - 1))
    if prefix_count % 8 and np.any(values[..., byte_count - 1] & unused_mask):
        raise ValueError("Packed mixed replay has nonzero unused bits")
    tail = np.ascontiguousarray(values[..., byte_count:]).view("<f4")
    if not np.isfinite(tail).all():
        raise ValueError("Packed mixed replay has nonfinite continuous features")
    return values


def decode_features(packed, feature_count):
    """Decode selected rows to the original float32 learner inputs."""
    values = validate_packed(packed, feature_count)
    prefix_count = _spec(feature_count)["binary_prefix"]
    byte_count = (prefix_count + 7) // 8
    result = np.empty((*values.shape[:-1], int(feature_count)), dtype=np.float32)
    result[..., :prefix_count] = np.unpackbits(
        values[..., :byte_count], axis=-1, count=prefix_count, bitorder="little")
    result[..., prefix_count:] = np.ascontiguousarray(values[..., byte_count:]).view("<f4")
    return result


# The explicit names are also used by the streamed archive converter.
unpack_features = decode_features
validate_packed_features = validate_packed


def encode_features(features, feature_count):
    """Accept dense features or already encoded uint8 rows from traversal workers."""
    values = np.asarray(features)
    if values.dtype == np.uint8 and values.ndim in (1, 2) and values.shape[-1] == _spec(feature_count)["packed_bytes"]:
        return validate_packed(values, feature_count)
    return pack_features(values, feature_count)


def _encoded_row(features, feature_count):
    result = encode_features(features, feature_count)
    if result.ndim != 1:
        raise ValueError("Replay insertion requires exactly one feature row")
    return result


def feature_specs(buffer):
    result = {}
    for column, dimension in FEATURE_COLUMNS.items():
        if isinstance(getattr(buffer, column, None), np.ndarray):
            count = int(getattr(buffer, dimension))
            result[column] = dict(feature_count=count, **_spec(count))
    return result


def storage_metadata(buffer):
    specs = feature_specs(buffer)
    return dict(feature_encoding=FEATURE_ENCODING,
                feature_dimensions={key: spec["feature_count"] for key, spec in specs.items()},
                feature_binary_prefixes={key: spec["binary_prefix"] for key, spec in specs.items()},
                feature_storage_widths={key: spec["packed_bytes"] for key, spec in specs.items()})


class MixedReservoirBuffer(ReservoirBuffer):
    feature_encoding = FEATURE_ENCODING

    def reset(self):
        if self.infostate_size != 231 or self.action_size != 3 or self.buffer_size < 1:
            raise ValueError("Mixed reservoir requires 231 player features, three actions and positive capacity")
        if hasattr(self, "cur_id"):
            self.cur_id = 0
            return
        self.infostate_buf = np.empty((self.buffer_size, FEATURE_SPECS[231]["packed_bytes"]), dtype=np.uint8)
        self.q_value_buf = np.empty((self.buffer_size, self.action_size), dtype=np.float32)
        self.q_value_mask_buf = np.empty((self.buffer_size, self.action_size), dtype=np.float32)
        self.iteration_buf = np.empty((self.buffer_size, 1), dtype=np.float32)
        self.cur_id = 0

    def add(self, infostate, q_value, q_value_mask, iteration):
        # Reject malformed rows even if the reservoir would discard them, before
        # advancing its RNG. The inherited method retains exact admission draws.
        encoded = _encoded_row(infostate, self.infostate_size)
        super().add(encoded, q_value, q_value_mask, iteration)

    def add_data(self, idx, infostate, q_value, q_value_mask, iteration):
        encoded = _encoded_row(infostate, self.infostate_size)
        self.infostate_buf[idx] = encoded
        self.q_value_buf[idx] = q_value
        self.q_value_mask_buf[idx] = q_value_mask
        self.iteration_buf[idx] = iteration

    def gather(self, idxs):
        data = (decode_features(self.infostate_buf[idxs], self.infostate_size),
                self.q_value_buf[idxs], self.q_value_mask_buf[idxs], self.iteration_buf[idxs])
        return tuple(map(self.numpy_to_tensor, data))


class MixedCircularBuffer(CircularBuffer):
    feature_encoding = FEATURE_ENCODING

    def reset(self):
        if (self.history_size != 359 or self.state_size != 231 or self.action_size != 3
                or self.derive_next_state or self.buffer_size < 1):
            raise ValueError("Mixed critic requires 359/231 features, three actions, positive capacity and stored next states")
        if hasattr(self, "cur_id"):
            self.cur_id = self.size = 0
            return
        self.history_buf = np.empty((self.buffer_size, FEATURE_SPECS[359]["packed_bytes"]), dtype=np.uint8)
        self.next_history_buf = np.empty_like(self.history_buf)
        self.next_state_buf = np.empty((self.buffer_size, FEATURE_SPECS[231]["packed_bytes"]), dtype=np.uint8)
        self.action_buf = np.empty(self.buffer_size, dtype=np.int64)
        self.next_legal_actions_mask_buf = np.empty((self.buffer_size, self.action_size), dtype=np.int64)
        self.next_player_buf = np.empty(self.buffer_size, dtype=np.int64)
        self.done_buf = np.empty(self.buffer_size, dtype=np.int64)
        self.reward_buf = np.empty(self.buffer_size, dtype=np.float32)
        self.cur_id = self.size = 0

    def add_data(self, idx, history, action, next_history, next_state,
                 next_legal_actions_mask, next_player, done, reward):
        # Validate all three feature rows before changing any replay column.
        current = _encoded_row(history, self.history_size)
        following = _encoded_row(next_history, self.history_size)
        player_state = _encoded_row(next_state, self.state_size)
        self.history_buf[idx] = current
        self.next_history_buf[idx] = following
        self.next_state_buf[idx] = player_state
        self.action_buf[idx] = action
        self.next_legal_actions_mask_buf[idx] = next_legal_actions_mask
        self.next_player_buf[idx] = next_player
        self.done_buf[idx] = done
        self.reward_buf[idx] = reward

    def next_states(self, idxs, next_histories=None):
        return decode_features(self.next_state_buf[idxs], self.state_size)

    def gather(self, idxs, *, include_next_state=True):
        float_data = (decode_features(self.history_buf[idxs], self.history_size),
                      decode_features(self.next_history_buf[idxs], self.history_size),
                      self.next_states(idxs) if include_next_state else None, self.reward_buf[idxs])
        int_data = (self.next_legal_actions_mask_buf[idxs], self.next_player_buf[idxs],
                    self.action_buf[idxs], self.done_buf[idxs])
        return (*map(self.numpy_to_float_tensor, float_data),
                *map(self.numpy_to_int_tensor, int_data))


def install_solver_buffers(solver):
    """Replace only empty replay buffers; no model, RNG or learning changes."""
    trainers = (*solver.regret_trainers, solver.ave_policy_trainer, solver.q_value_trainer)
    for trainer in trainers:
        buffer = trainer.buffer
        if len(buffer) != 0 or buffer.cur_id != 0:
            raise ValueError("Install mixed replay only into empty solver buffers before restoration")
        if isinstance(buffer, CircularBuffer):
            if (buffer.history_size != 359 or buffer.state_size != 231
                    or buffer.derive_next_state or buffer.action_size != 3):
                raise ValueError("Incompatible rich-AE critic replay")
        elif not isinstance(buffer, ReservoirBuffer) or buffer.infostate_size != 231 or buffer.action_size != 3:
            raise ValueError("Incompatible rich-AE reservoir replay")
    for trainer in trainers:
        buffer = trainer.buffer
        if getattr(buffer, "feature_encoding", None) == FEATURE_ENCODING:
            continue
        if isinstance(buffer, CircularBuffer):
            trainer.buffer = MixedCircularBuffer(buffer.buffer_size, buffer.history_size, buffer.state_size,
                                                  buffer.action_size, device=buffer.device, derive_next_state=False)
        else:
            trainer.buffer = MixedReservoirBuffer(buffer.buffer_size, buffer.infostate_size,
                                                   buffer.action_size, device=buffer.device)
    return solver
