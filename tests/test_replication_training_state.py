"""Raw DCFR archives, packed replay and compatibility with historical archives.

Raw tests use real sequential DCFR updates and synthetic collection counters:
they test persistence, not Ray transport or parallel traversal equivalence.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.vr_deep_efficiency import assert_exact
from experiments.fhp.archieved_exp1_leduc_config_transfer import config as archived
from experiments.fhp.exp6_vr_deep_ray8_48h import config, train, training_state as state
from fhp_vr_deep.io_utils import sha256_file, write_json
from test_vr_deep_parallel import InlinePool
from vr_deep_cfr import VRDeepDCFRPlus
from vr_deep_cfr.logger import Logger


EXPERIMENT = SimpleNamespace(
    ALGORITHM_ID="raw_dcfr_archive_test", BASELINE_COMMIT=config.BASELINE_COMMIT,
    SEEDS=(0, 1, 2), contract=lambda: {"traversal_rng": "sequential_archive_test"},
)


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def raw_config():
    cfg = archived.smoke_config()
    cfg.update(num_traversals=16, advantage_buffer_size=47, ave_policy_buffer_size=47,
               baseline_buffer_size=47, advantage_batch_size=8, ave_policy_batch_size=8,
               baseline_batch_size=8, advantage_network_train_steps=7,
               ave_policy_network_train_steps=5, baseline_network_train_steps=51)
    return cfg


class ArchiveDCFR(VRDeepDCFRPlus):
    def iteration(self):
        self.safe_to_snapshot = False
        super().iteration()
        self.parallel_totals.update(collections=2 * self.num_iteration, traversals=self.episode)
        self.safe_to_snapshot = True


def raw_solver(cfg, packed):
    kwargs = {key: value for key, value in cfg.items()
              if key not in ("max_num_iterations", "preserve_evaluation_rng")}
    solver = ArchiveDCFR(**kwargs, seed=0, alpha=2., gamma=2., logger=Logger(verbose=False))
    solver.preserve_evaluation_rng = True
    solver.training_time_checkpoint_seconds = (3600.,)
    solver.phase_seconds = {}
    solver.parallel_totals = dict(collections=0, traversals=0)
    solver.safe_to_snapshot = False
    if packed:
        from vr_deep_cfr.packed_replay import PackedCircularBuffer, PackedReservoirBuffer
        for trainer in (*solver.regret_trainers, solver.ave_policy_trainer):
            trainer.buffer = PackedReservoirBuffer(trainer.buffer_size, trainer.input_size,
                                                    trainer.output_size, device=trainer.device)
        critic = solver.q_value_trainer
        critic.buffer = PackedCircularBuffer(critic.buffer_size, critic.input_size, critic.state_size,
                                             critic.output_size, device=critic.device, derive_next_state=True)
    return solver


def scientific_state(solver):
    payload = state.learner_state(solver)
    for key in ("phase_seconds", "parallel_totals", "logger_pending", "logger_history", "checkpoint_rows"):
        payload.pop(key)
    for name, trainer in state.trainers(solver).items():
        buf = trainer.buffer
        size = min(len(buf), buf.buffer_size)
        payload[name + "_replay"] = {key: value[:size].copy() for key, value in vars(buf).items()
                                    if isinstance(value, np.ndarray)}
        payload[name + "_counters"] = {key: getattr(buf, key) for key in ("cur_id", "size") if hasattr(buf, key)}
    return payload


def save_raw(directory, solver, cfg):
    return state.save_state(directory, solver, training_config=cfg, seed=0, target_hours=72,
                            elapsed_seconds=72 * 3600 + .125, is_smoke=True, experiment=EXPERIMENT)


def restore_raw(directory, solver, cfg):
    return state.restore_state(directory, solver, training_config=cfg, seed=0, start_hours=72,
                               is_smoke=True, experiment=EXPERIMENT)


@pytest.mark.parametrize("packed", [False, True])
def test_raw_dcfr_resume_preserves_replay_optimizer_and_rng(tmp_path, monkeypatch, packed):
    monkeypatch.setattr(state, "CHUNK_ROWS", 7)  # Exercise multiple mmap-copy chunks.
    cfg = raw_config()
    solver = raw_solver(cfg, packed)
    solver.iteration()
    solver._run_checkpoint(checkpoint_kind="archive_test")
    before = scientific_state(solver)
    archive = tmp_path / "archive"
    meta = save_raw(archive, solver, cfg)
    assert meta["feature_encoder"] is None
    assert_exact(before, scientific_state(solver))
    assert all("imm_model" not in row and "imm_optimizer" not in row
               for row in before["trainers"].values())
    assert meta["buffers"]["critic"]["populated_rows"] == 47
    assert meta["buffers"]["policy"]["counters"]["cur_id"] > 47
    expected_encoding = state.PACKED_FEATURE_ENCODING if packed else state.DENSE_FEATURE_ENCODING
    assert {buf["feature_encoding"] for buf in meta["buffers"].values()} == {expected_encoding}
    assert meta["buffers"]["regret_0"]["feature_dimensions"] == {"infostate_buf": 190}
    assert meta["buffers"]["critic"]["feature_dimensions"] == {"history_buf": 380, "next_history_buf": 380}
    for buf in meta["buffers"].values():
        for column, spec in buf["arrays"].items():
            saved = np.load(archive / spec["file"], mmap_mode="r", allow_pickle=False)
            assert saved.shape[0] == buf["populated_rows"]
            if column in buf["feature_dimensions"]:
                width = buf["feature_dimensions"][column]
                assert saved.shape[1] == ((width + 7) // 8 if packed else width)
                assert saved.dtype == (np.uint8 if packed else np.float32)
    solver.iteration()
    expected = scientific_state(solver)
    resumed = raw_solver(cfg, packed)
    restore_raw(archive, resumed, cfg)
    assert_exact(before, scientific_state(resumed))
    assert resumed.elapsed_before_resume == 72 * 3600 + .125
    resumed.iteration()
    assert_exact(expected, scientific_state(resumed))


def test_historical_dense_encoded_archive_without_storage_metadata_restores(tmp_path):
    cfg = config.smoke_config()
    source = train.make_solver(0, cfg, smoke=True, pool_factory=InlinePool)
    resumed = None
    try:
        source.iteration()
        source._run_checkpoint(checkpoint_kind="legacy_test")
        before = scientific_state(source)
        archive = tmp_path / "legacy"
        meta = state.save_state(archive, source, training_config=cfg, seed=0, target_hours=48,
                                elapsed_seconds=48 * 3600, is_smoke=True)
        for buf in meta["buffers"].values():
            del buf["feature_encoding"]
            del buf["feature_dimensions"]
        write_json(archive / "manifest.json", meta)
        resumed = train.make_solver(0, cfg, smoke=True, pool_factory=InlinePool)
        state.restore_state(archive, resumed, training_config=cfg, seed=0, start_hours=48, is_smoke=True)
        assert_exact(before, scientific_state(resumed))
    finally:
        source.close()
        if resumed is not None:
            resumed.close()


@pytest.mark.parametrize("mismatch", ["dense_target", "logical_width", "model_inventory", "counters"])
def test_incompatible_archive_rejected_before_learner_mutation(tmp_path, mismatch):
    cfg = raw_config()
    source = raw_solver(cfg, packed=True)
    source.iteration()
    archive = tmp_path / "incompatible"
    meta = save_raw(archive, source, cfg)
    if mismatch == "logical_width":
        # 190 and 191 both occupy 24 bytes; checking dtype/physical shape alone
        # cannot detect this incompatible input representation.
        meta["buffers"]["policy"]["feature_dimensions"]["infostate_buf"] = 191
    elif mismatch in ("model_inventory", "counters"):
        payload = torch.load(archive / "learner.pt", weights_only=False)
        if mismatch == "model_inventory":
            payload["trainers"]["policy"].pop("optimizer")
        else:
            payload["parallel_totals"]["collections"] += 1
        torch.save(payload, archive / "learner.pt")
        meta["files"]["learner.pt"] = dict(sha256=sha256_file(archive / "learner.pt"),
                                           size_bytes=(archive / "learner.pt").stat().st_size)
    write_json(archive / "manifest.json", meta)
    target = raw_solver(cfg, packed=mismatch != "dense_target")
    before = scientific_state(target)
    with pytest.raises(ValueError, match="replay schema|model/optimizer|parallel continuation"):
        restore_raw(archive, target, cfg)
    assert_exact(before, scientific_state(target))


def test_corrupt_packed_padding_rejected(tmp_path):
    cfg = raw_config()
    source = raw_solver(cfg, packed=True)
    source.iteration()
    archive = tmp_path / "bad_padding"
    meta = save_raw(archive, source, cfg)
    filename = meta["buffers"]["policy"]["arrays"]["infostate_buf"]["file"]
    value = np.load(archive / filename, mmap_mode="r+")
    value[0, -1] |= 128  # Bits 190 and 191 are outside the 190-feature input.
    value.flush()
    del value
    meta["files"][filename]["sha256"] = sha256_file(archive / filename)
    write_json(archive / "manifest.json", meta)
    with pytest.raises(ValueError):
        state.verify_state(archive, experiment=EXPERIMENT)
