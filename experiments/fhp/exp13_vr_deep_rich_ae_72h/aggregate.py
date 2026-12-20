"""Verify continuation provenance, all new policies and final complete state."""

from pathlib import Path

from experiments.fhp.exp1_vr_deep_pdcfr_24h import aggregate as native
from experiments.fhp.exp5_vr_deep_ray8.aggregate import verify_worker as verify_parallel
from experiments.fhp.exp6_vr_deep_ray8_48h.training_state import runtime_contract
from fhp_vr_deep.game import serialisable_game_definition
from fhp_vr_deep.io_utils import read_json, sha256_file
from . import config
from .source import CONTRACT, SOURCE_COMMIT, SOURCE_RUN_ID, SOURCE_URI
from .train import require_frozen_learner
from .packed_state import STORAGE, verify_archive


def worker_spec(worker, *, smoke=False):
    parent = read_json(Path(worker) / "continuation_source.json")
    return config.RunSpec(smoke_source_active_seconds=parent["actual_active_seconds"] if smoke else 0.0)


def verify_pinned_parent(parent, seed):
    pinned = CONTRACT["seeds"][str(seed)]
    expected = dict(manifest_sha256=pinned["manifest_sha256"],
                    actual_active_seconds=pinned["active_seconds"], iteration=pinned["iteration"],
                    episode=pinned["episode"], nodes_touched=pinned["nodes_touched"])
    for key, value in expected.items():
        if parent.get(key) != value:
            raise ValueError(f"Continuation source differs from pinned seed {seed}: {key}")


def verify_worker(worker, *, smoke=False):
    require_frozen_learner()
    worker = Path(worker)
    spec = worker_spec(worker, smoke=smoke)
    manifest, summary, rows = verify_parallel(worker, smoke=smoke, experiment=spec)
    expected = spec.contract(smoke)
    for key in ("encoder_source", "ucv_reference_run_id", "initialisation", "start_hours", "target_hours",
                "resume_run_id", "continuation_source_uri", "learner_commit", "driver_commit",
                "additional_nominal_hours", "training_counter_scope", "wall_clock_scope",
                "smoke_source_active_seconds", "final_state_schema"):
        if manifest.get(key) != expected[key]:
            raise ValueError(f"Wrong continuation contract: {key}")
    if manifest["repository_commit"] != SOURCE_COMMIT or not manifest.get("driver_commit"):
        raise ValueError("Missing original learner or experiment-driver provenance")
    parent = read_json(worker / "continuation_source.json")
    if (parent["run_id"] != expected["resume_run_id"]
            or parent["source_uri"] != (None if smoke else SOURCE_URI)
            or parent["source_commit"] != SOURCE_COMMIT or parent["completed_target_hours"] != config.START_HOURS
            or parent["is_smoke"] != smoke or summary.get("continuation_source") != parent
            or summary.get("learner_commit") != SOURCE_COMMIT
            or summary.get("driver_commit") != manifest["driver_commit"]):
        raise ValueError("Incorrect source continuation provenance")
    if not smoke and (parent["run_id"] != SOURCE_RUN_ID
                      or not config.START_HOURS * 3600 <= parent["actual_active_seconds"] < config.CHECKPOINT_SECONDS[0]):
        raise ValueError("Incorrect production source active time")
    if not smoke:
        verify_pinned_parent(parent, manifest["seed"])
    meta = verify_archive(worker / "training_state", experiment=config)
    if summary.get("replay_storage") != STORAGE:
        raise ValueError("Summary does not identify packed replay storage")
    state_expected = dict(training_config=expected["training_config"], feature_encoder=expected["feature_encoder"],
                          seed=manifest["seed"], is_smoke=smoke, completed_target_hours=config.TARGET_HOURS,
                          parent=parent, active_seconds=rows[-1]["training_elapsed_seconds"],
                          iteration=rows[-1]["iteration"], episode=rows[-1]["episode"],
                          nodes_touched=rows[-1]["nodes_touched"], repository_commit=SOURCE_COMMIT,
                          learner_commit=SOURCE_COMMIT, driver_commit=manifest["driver_commit"],
                          baseline_commit=config.BASELINE_COMMIT, threads=manifest["torch_threads"],
                          worker_count=8, runtime=runtime_contract(), game=serialisable_game_definition(),
                          traversal_rng=expected["traversal_rng"])
    for key, value in state_expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Final continuation state disagrees: {key}")
    delta = dict(additional_active_seconds=meta["active_seconds"] - parent["actual_active_seconds"],
                 additional_nodes_touched=meta["nodes_touched"] - parent["nodes_touched"],
                 additional_outer_iterations=meta["iteration"] - parent["iteration"],
                 additional_episodes=meta["episode"] - parent["episode"])
    if any(value <= 0 or summary.get(key) != value for key, value in delta.items()):
        raise ValueError("Continuation summary has incorrect segment counters")
    if summary.get("additional_nodes_per_training_second") != delta["additional_nodes_touched"] / delta["additional_active_seconds"]:
        raise ValueError("Continuation throughput uses incorrect segment counters")
    path = "training_state/manifest.json"
    success = read_json(worker / "SUCCESS.json")
    digest = sha256_file(worker / path)
    if (summary.get("final_training_state") != path or not summary.get("final_training_state_verified")
            or summary.get("final_training_state_sha256") != digest or success["files"].get(path) != digest
            or "continuation_source.json" not in success["files"]):
        raise ValueError("Missing verified final state or continuation source")
    for name, record in meta["files"].items():
        if success["files"].get("training_state/" + name) != record["sha256"]:
            raise ValueError("Final state file absent from success inventory")
    return manifest, summary, rows


def aggregate(output_root, *, smoke=False):
    root = Path(output_root)
    for index in range(1 if smoke else len(config.SEEDS)):
        verify_worker(root / "workers" / config.task_name(index), smoke=smoke)
    spec = worker_spec(root / "workers" / config.task_name(0), smoke=smoke)
    return native.aggregate(root, smoke=smoke, experiment=spec)
