"""Exact packed rich-AE continuation, tested inside the frozen Exp8 checkout."""

from copy import deepcopy
import os
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.vr_deep_efficiency import assert_exact
from experiments.fhp.exp6_vr_deep_ray8_48h import training_state as state
from experiments.fhp.exp8_vr_deep_rich_ae_48h import config as baseline
from experiments.fhp.exp13_vr_deep_rich_ae_72h import config, train
from experiments.fhp.exp13_vr_deep_rich_ae_72h import packed_state
from experiments.fhp.exp13_vr_deep_rich_ae_72h.packed_parallel import bind, MixedTraversalWorker, MixedRayTraversalPool
from experiments.fhp.exp13_vr_deep_rich_ae_72h.packed_replay import FEATURE_ENCODING, decode_features, feature_specs
from experiments.fhp.exp13_vr_deep_rich_ae_72h.aggregate import aggregate, verify_worker
from experiments.fhp.exp13_vr_deep_rich_ae_72h import aggregate as aggregate_module
from experiments.fhp.exp13_vr_deep_rich_ae_72h.run import main
from experiments.fhp.exp13_vr_deep_rich_ae_72h.source import CONTRACT, SOURCE_COMMIT
from fhp_vr_deep.io_utils import canonical_sha256, read_json, sha256_file, write_json
from test_vr_deep_parallel import InlinePool
from vr_deep_cfr import parallel_solver as parallel


class MixedInlinePool(InlinePool):
    __init__ = bind(InlinePool.__init__, p=SimpleNamespace(**dict(vars(parallel), TraversalWorker=MixedTraversalWorker)))

pytestmark = pytest.mark.skipif(
    train.repository_commit(train.native.ROOT) != SOURCE_COMMIT,
    reason="Run Experiment 13 learner tests in its frozen checkout using the prepare-local launcher action",
)


@pytest.fixture(autouse=True)
def one_thread_and_driver(monkeypatch):
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    monkeypatch.setenv("EXP13_DRIVER_COMMIT", "a" * 40)
    yield
    torch.set_num_threads(before)


def scientific_state(solver):
    result = state.learner_state(solver)
    for key in ("phase_seconds", "parallel_totals", "logger_pending", "logger_history", "checkpoint_rows"):
        result.pop(key)
    for name, trainer in state.trainers(solver).items():
        buf = trainer.buffer
        size = min(len(buf), buf.buffer_size)
        specs = feature_specs(buf)
        result[name + "_replay"] = {
            key: (decode_features(value[:size], specs[key]["feature_count"])
                  if key in specs and value.dtype == np.uint8 else value[:size].copy())
            for key, value in vars(buf).items() if isinstance(value, np.ndarray)}
        result[name + "_counters"] = {key: getattr(buf, key) for key in ("cur_id", "size") if hasattr(buf, key)}
    return result


def restart_equivalence(tmp_path, pool_factory):
    cfg = baseline.smoke_config()
    solver = train.dense_make_solver(0, cfg, smoke=True, pool_factory=pool_factory)
    archive = tmp_path / "source_state"
    try:
        solver.logger._verbose = False
        for _ in range(3):
            solver.iteration()
        solver._run_checkpoint(checkpoint_kind="source_48h", checkpoint_target_seconds=48 * 3600)
        before = scientific_state(solver)
        state.save_state(archive, solver, training_config=cfg, seed=0, target_hours=48,
                         elapsed_seconds=48 * 3600 + .125, is_smoke=True, experiment=baseline)
        digest = sha256_file(archive / "manifest.json")
        assert_exact(before, scientific_state(solver))
        solver.iteration()
        expected = scientific_state(solver)
    finally:
        solver.close()
    packed_archive = tmp_path / "packed_source"
    converted = packed_state.convert_source(archive, packed_archive, seed=0, smoke=True)
    assert converted["files"]["learner.pt"] == read_json(archive / "manifest.json")["files"]["learner.pt"]
    packed_pool = MixedInlinePool if pool_factory is InlinePool else MixedRayTraversalPool
    resumed = train.make_solver(0, cfg, smoke=True, pool_factory=packed_pool)
    try:
        original_globals = dict(state.restore_state.__globals__)
        # The original function still correctly rejects a foreign Exp8 archive.
        with pytest.raises(ValueError, match="training-state"):
            state.restore_state(archive, resumed, training_config=cfg, seed=0,
                                start_hours=48, is_smoke=True)
        packed_state.restore_source(packed_archive, resumed, training_config=cfg, seed=0, smoke=True)
        assert state.restore_state.__globals__["config"] is original_globals["config"]
        assert state.restore_state.__globals__["verify_state"] is original_globals["verify_state"]
        assert_exact(before, scientific_state(resumed))
        assert resumed._training_elapsed_seconds() == 48 * 3600 + .125
        assert resumed.infostate_size == 231 and resumed.q_value_trainer.input_size == 359
        assert resumed.q_value_trainer.buffer.next_state_buf.shape[1] == 390
        assert resumed.q_value_trainer.buffer.history_buf.shape[1] == 700
        assert all(trainer.buffer.feature_encoding == FEATURE_ENCODING for trainer in state.trainers(resumed).values())
        resumed.iteration()
        assert_exact(expected, scientific_state(resumed))
        assert sha256_file(archive / "manifest.json") == digest
    finally:
        resumed.close()
    return archive, cfg


def test_unchanged_learning_configuration_with_explicit_packing_and_resources():
    assert config.TRAINING_CONFIG == baseline.TRAINING_CONFIG
    assert config.CONFIG_SHA256 == baseline.CONFIG_SHA256
    assert config.SEEDS == (0, 1, 2) and config.THREADS == 8
    assert config.REFERENCE_VM["machine_type"] == "n2-custom-16-16384"
    assert config.REFERENCE_VM["memory_mib"] == 15360
    assert config.CHECKPOINT_HOURS == (54, 60, 66, 72)
    assert [row["checkpoint_target_seconds"] for row in config.schedule()] == [h * 3600 for h in (54, 60, 66, 72)]
    expected = config.contract()
    assert expected["feature_encoder"] == baseline.contract()["feature_encoder"]
    assert expected["replay_storage"]["feature_encoding"] == FEATURE_ENCODING
    assert expected["reference_vm"] == config.REFERENCE_VM
    assert expected["baseline_reference_vm"] == baseline.REFERENCE_VM
    for key, value in baseline.contract()["replay_storage"].items():
        assert expected["replay_storage"][key] == value
    assert expected["learner_commit"] == SOURCE_COMMIT
    assert expected["driver_commit"] == "a" * 40
    assert expected["parallel_traversal_workers"] == 8
    assert expected["start_hours"] == 48 and expected["target_hours"] == 72
    assert expected["additional_nominal_hours"] == 24
    assert config.TRAIN_MAX_SECONDS == 48 * 3600
    tiny = config.RunSpec(smoke_source_active_seconds=.5)
    assert [row["checkpoint_target_seconds"] for row in tiny.schedule(True)] == [.501, .502, .503, .504]


def test_rich_ae_restart_preserves_all_learning_state(tmp_path):
    archive, _ = restart_equivalence(tmp_path, InlinePool)
    meta = state.verify_state(archive, experiment=baseline)
    assert meta["buffers"]["critic"]["populated_rows"] == 128
    assert meta["buffers"]["policy"]["counters"]["cur_id"] > 128


@pytest.mark.parametrize("key,value", [("repository_commit", "b" * 40), ("runtime", {}),
                                      ("threads", 7), ("baseline_commit", "c" * 40),
                                      ("feature_encoder", {})])
def test_original_strict_resume_checks_are_preserved(tmp_path, key, value):
    cfg = baseline.smoke_config()
    solver = train.dense_make_solver(0, cfg, smoke=True, pool_factory=InlinePool)
    try:
        solver.iteration()
        solver._run_checkpoint(checkpoint_kind="source")
        archive = tmp_path / "state"
        state.save_state(archive, solver, training_config=cfg, seed=0, target_hours=48,
                         elapsed_seconds=48 * 3600, is_smoke=True, experiment=baseline)
    finally:
        solver.close()
    meta = read_json(archive / "manifest.json")
    meta[key] = value
    write_json(archive / "manifest.json", meta)
    resumed = train.dense_make_solver(0, cfg, smoke=True, pool_factory=InlinePool)
    try:
        before = scientific_state(resumed)
        with pytest.raises(ValueError, match=key):
            train.restore_dense_source(archive, resumed, training_config=cfg, seed=0, smoke=True)
        assert_exact(before, scientific_state(resumed))
    finally:
        resumed.close()


def test_wrong_training_configuration_and_seed_are_rejected(tmp_path):
    cfg = baseline.smoke_config()
    solver = train.dense_make_solver(0, cfg, smoke=True, pool_factory=InlinePool)
    try:
        solver.iteration()
        solver._run_checkpoint(checkpoint_kind="source")
        archive = tmp_path / "state"
        state.save_state(archive, solver, training_config=cfg, seed=0, target_hours=48,
                         elapsed_seconds=48 * 3600, is_smoke=True, experiment=baseline)
        with pytest.raises(ValueError, match="training_config"):
            train.restore_dense_source(archive, solver, training_config=dict(cfg, alpha=99), seed=0, smoke=True)
        with pytest.raises(ValueError, match="seed"):
            train.restore_dense_source(archive, solver, training_config=cfg, seed=1, smoke=True)
    finally:
        solver.close()


def test_frozen_checkout_and_driver_revision_required(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "repository_commit", lambda root: "b" * 40)
    with pytest.raises(ValueError, match="frozen"):
        train.run_worker(tmp_path, 0, smoke=True, threads=1)
    monkeypatch.setattr(train, "repository_commit", lambda root: SOURCE_COMMIT)
    monkeypatch.delenv("EXP13_DRIVER_COMMIT")
    with pytest.raises(ValueError, match="EXP13_DRIVER_COMMIT"):
        train.run_worker(tmp_path, 0, smoke=True, threads=1)


@pytest.fixture
def completed_smoke(tmp_path, monkeypatch):
    original = train.make_solver
    dense_original = train.dense_make_solver
    monkeypatch.setattr(train, "make_solver", lambda seed, cfg, smoke=False:
                        original(seed, cfg, smoke=smoke, pool_factory=MixedInlinePool))
    monkeypatch.setattr(train, "dense_make_solver", lambda seed, cfg, smoke=False:
                        dense_original(seed, cfg, smoke=smoke, pool_factory=InlinePool))
    assert main(["smoke", "--output-root", str(tmp_path), "--threads", "1"]) == 0
    return tmp_path


def test_smoke_restarts_real_exp8_state_and_exports_four_new_policies(completed_smoke):
    worker = completed_smoke / "workers" / config.task_name(0)
    manifest, summary, rows = verify_worker(worker, smoke=True)
    parent = read_json(worker / "continuation_source.json")
    source = read_json(completed_smoke / "smoke_source/training_state/manifest.json")
    assert source["algorithm_id"] == baseline.ALGORITHM_ID and source["is_smoke"]
    assert parent["manifest_sha256"] == sha256_file(completed_smoke / "smoke_source/training_state/manifest.json")
    assert [row["checkpoint_target_hours"] for row in rows] == [54, 60, 66, 72]
    assert len(list(worker.glob("checkpoints/*.pt"))) == 4
    assert summary["additional_active_seconds"] > 0
    assert summary["additional_outer_iterations"] >= 1
    assert summary["additional_nodes_touched"] == summary["final_nodes_touched"] - source["nodes_touched"]
    assert all(row["iteration"] > source["iteration"] for row in rows)
    assert manifest["initialisation"] == "tiny_exp8_state_restart_smoke"
    assert manifest["driver_commit"] != manifest["learner_commit"]
    assert read_json(completed_smoke / "analysis/summary.json")["policy_count"] == 4
    final_state = read_json(worker / "training_state/manifest.json")
    assert final_state["parent"] == parent
    assert final_state["learner_commit"] == SOURCE_COMMIT
    assert final_state["driver_commit"] == manifest["driver_commit"]
    assert final_state["replay_storage"]["feature_encoding"] == FEATURE_ENCODING
    assert final_state["storage_migration"]["source_manifest_sha256"] == parent["manifest_sha256"]
    assert final_state["buffers"]["critic"]["arrays"]["history_buf"]["shape"][1] == 700


def test_corrupt_final_state_prevents_aggregation(completed_smoke):
    path = completed_smoke / "workers" / config.task_name(0) / "training_state/learner.pt"
    path.write_bytes(path.read_bytes() + b"broken")
    with pytest.raises(ValueError, match="corrupt"):
        aggregate(completed_smoke, smoke=True)


def test_final_packed_archive_restores_optimizer_rng_and_next_iteration(completed_smoke):
    archive = completed_smoke / "workers" / config.task_name(0) / "training_state"
    cfg = baseline.smoke_config()
    factory = train.make_solver
    first = factory(0, cfg, smoke=True)
    try:
        packed_state.restore_state(archive, first, training_config=cfg, seed=0, smoke=True)
        before = scientific_state(first)
        first.iteration()
        expected = scientific_state(first)
    finally:
        first.close()
    second = factory(0, cfg, smoke=True)
    try:
        packed_state.restore_state(archive, second, training_config=cfg, seed=0, smoke=True)
        assert_exact(before, scientific_state(second))
        second.iteration()
        assert_exact(expected, scientific_state(second))
    finally:
        second.close()


def test_migration_is_chunked_and_preserves_source_bytes_and_rng(completed_smoke, monkeypatch):
    source_directory = completed_smoke / "smoke_source/training_state"
    original_digest = sha256_file(source_directory / "manifest.json")
    original_pack = packed_state.pack_features
    batches = []
    def bounded_pack(values, count):
        batches.append(len(values))
        assert len(values) <= 7
        return original_pack(values, count)
    monkeypatch.setattr(packed_state, "CHUNK_ROWS", 7)
    monkeypatch.setattr(packed_state, "pack_features", bounded_pack)
    # Capturing through a completed learner is unnecessary: these are exactly
    # the RNG streams serialized by the frozen solver.
    import random
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    converted = packed_state.convert_source(source_directory, completed_smoke / "chunked", seed=0, smoke=True)
    after = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    assert_exact(before, after)
    assert batches and max(batches) == 7
    assert converted["storage_migration"]["lossless_validation"] == "bitwise_float32_roundtrip_each_chunk"
    assert sha256_file(source_directory / "manifest.json") == original_digest


def test_packed_archive_rejects_noncanonical_padding_even_with_updated_checksum(completed_smoke):
    archive = completed_smoke / "packed_source" / config.task_name(0)
    meta = read_json(archive / "manifest.json")
    filename = meta["buffers"]["policy"]["arrays"]["infostate_buf"]["file"]
    path = archive / filename
    values = np.load(path, mmap_mode="r+")
    values[0, 17] |= np.uint8(128)
    values.flush()
    del values
    meta["files"][filename]["sha256"] = sha256_file(path)
    write_json(archive / "manifest.json", meta)
    with pytest.raises(ValueError, match="unused bits"):
        packed_state.verify_archive(archive, experiment=baseline)


def test_packed_archive_cannot_relabel_original_runtime(completed_smoke):
    archive = completed_smoke / "packed_source" / config.task_name(0)
    meta = read_json(archive / "manifest.json")
    meta["runtime"] = {}
    write_json(archive / "manifest.json", meta)
    with pytest.raises(ValueError, match="original learner contract"):
        packed_state.verify_archive(archive, experiment=baseline)


def test_standalone_final_archive_rejects_incomplete_or_relabelled_contract(completed_smoke):
    archive = completed_smoke / "workers" / config.task_name(0) / "training_state"
    original_meta = read_json(archive / "manifest.json")
    cases = []
    missing = deepcopy(original_meta)
    scalar = missing["buffers"]["critic"]["arrays"].pop("reward_buf")
    missing["files"].pop(scalar["file"])
    cases.append((missing, "scalar inventory"))
    dtype = deepcopy(original_meta)
    dtype["buffers"]["critic"]["arrays"]["reward_buf"]["dtype"] = "<f8"
    cases.append((dtype, "scalar shape/dtype"))
    capacity = deepcopy(original_meta)
    capacity["buffers"]["policy"]["capacity"] += 1
    cases.append((capacity, "capacity"))
    driver = deepcopy(original_meta)
    driver["driver_commit"] = "missing"
    cases.append((driver, "driver identity"))
    runtime = deepcopy(original_meta)
    runtime["runtime"] = {}
    cases.append((runtime, "historical contract: runtime"))
    for meta, message in cases:
        write_json(archive / "manifest.json", meta)
        with pytest.raises(ValueError, match=message):
            packed_state.verify_archive(archive, experiment=config)
    write_json(archive / "manifest.json", original_meta)


def test_production_requires_source_and_smoke_cannot_use_it(tmp_path):
    with pytest.raises(ValueError, match="requires --resume-from"):
        train.run_worker(tmp_path, 0)
    with pytest.raises(ValueError, match="cannot load production"):
        train.run_worker(tmp_path, 0, smoke=True, resume_from=tmp_path)
    with pytest.raises(SystemExit):
        main(["worker", "--output-root", str(tmp_path)])


def test_aggregation_rejects_unpinned_source_counters():
    pinned = CONTRACT["seeds"]["0"]
    parent = dict(manifest_sha256=pinned["manifest_sha256"], actual_active_seconds=pinned["active_seconds"],
                  iteration=pinned["iteration"], episode=pinned["episode"], nodes_touched=pinned["nodes_touched"])
    aggregate_module.verify_pinned_parent(parent, 0)
    for key in parent:
        modified = dict(parent)
        modified[key] = "bad" if key == "manifest_sha256" else parent[key] + 1
        with pytest.raises(ValueError, match=key):
            aggregate_module.verify_pinned_parent(modified, 0)


def test_production_segment_cumulative_clock_and_source_immutability(tmp_path, monkeypatch):
    # Tiny learning work with a deterministic six-hour clock exercises the real
    # production worker path without claiming to run 72 hours or using real pins.
    cfg = baseline.smoke_config()
    original_factory = train.make_solver
    dense_factory = train.dense_make_solver
    original_contract = config.RunSpec.contract
    monkeypatch.setattr(train, "make_solver", lambda seed, cfg, smoke=False:
                        original_factory(seed, cfg, smoke=smoke, pool_factory=MixedInlinePool))
    def tiny_contract(self, smoke=False):
        result = original_contract(self, smoke)
        result.update(training_config=deepcopy(cfg), training_config_sha256=canonical_sha256(cfg))
        return result
    monkeypatch.setattr(config.RunSpec, "contract", tiny_contract)
    from experiments.fhp.exp6_vr_deep_ray8_48h.train import ResumableParallelSolver
    monkeypatch.setattr(ResumableParallelSolver, "_training_elapsed_seconds",
                        lambda self: float(self.num_iteration * 6 * 3600))
    torch.set_num_threads(8)
    solver = dense_factory(0, cfg, pool_factory=InlinePool)
    archive = tmp_path / "source_state"
    try:
        for _ in range(8):
            solver.iteration()
        solver._run_checkpoint(checkpoint_kind="source_48h", checkpoint_target_seconds=48 * 3600)
        state.save_state(archive, solver, training_config=cfg, seed=0, target_hours=48,
                         elapsed_seconds=48 * 3600, experiment=baseline)
    finally:
        solver.close()
    # Only the cloud source pins are replaced; original restore still checks
    # runtime, config, game, seed, commit, encoder and every serialized byte.
    monkeypatch.setattr(train, "verify_source", lambda directory, seed, smoke=False:
                        state.verify_state(directory, experiment=baseline))
    monkeypatch.setattr(packed_state.source, "verify_source", lambda directory, seed, smoke=False:
                        state.verify_state(directory, experiment=baseline))
    monkeypatch.setattr(packed_state.source, "verify_metadata", lambda raw, seed, smoke=False: json.loads(raw))
    monkeypatch.setattr(packed_state.source, "verify_parent", lambda parent, seed, smoke=False: parent)
    monkeypatch.setattr(aggregate_module, "verify_pinned_parent", lambda parent, seed: None)
    old_digest = sha256_file(archive / "manifest.json")
    worker = train.run_worker(tmp_path / "continued", 0, resume_from=archive)
    _, summary, rows = verify_worker(worker)
    assert [row["checkpoint_target_hours"] for row in rows] == [54, 60, 66, 72]
    assert [row["iteration"] for row in rows] == [9, 10, 11, 12]
    assert summary["additional_active_seconds"] == 24 * 3600
    assert summary["additional_outer_iterations"] == 4
    assert summary["final_training_elapsed_seconds"] == 72 * 3600
    assert sha256_file(archive / "manifest.json") == old_digest


@pytest.mark.skipif(os.environ.get("FHP_RUN_RAY_TESTS") != "1", reason="cloud real-Ray process gate")
def test_real_ray_rich_restart_and_continuation(tmp_path):
    import ray
    from vr_deep_cfr.parallel_solver import RayTraversalPool
    assert not ray.is_initialized()
    restart_equivalence(tmp_path / "equivalence", RayTraversalPool)
    assert not ray.is_initialized()
    main(["smoke", "--output-root", str(tmp_path / "smoke"), "--threads", "1"])
    worker = tmp_path / "smoke/workers" / config.task_name(0)
    assert len({row["pid"] for row in read_json(worker / "parallel_runtime.json")["workers"]}) == 8
    assert not ray.is_initialized()
