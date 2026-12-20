"""Versioned, atomic training archives. Load only this project's trusted outputs.

Replay columns are separate .npy files: saving uses populated views, and restore
streams memory-mapped columns into preallocated buffers without a second replay
copy. Ray handles, uninitialised tails and temporary prediction caches are never
serialized. Checksums provide integrity, not authentication of untrusted pickle.
"""

from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import math
import platform

import numpy as np
import torch

from experiments.fhp.exp1_vr_deep_pdcfr_24h.train import ROOT, write_json
from fhp_vr_deep.game import serialisable_game_definition
from fhp_vr_deep.io_utils import canonical_sha256, read_json, repository_commit, sha256_file
from . import config

SCHEMA = "fhp_vr_ray_training_state_v1"
MODELS = ("model", "target_model", "imm_model", "best_model")
OPTIMIZERS = ("optimizer", "imm_optimizer")
COUNTERS = ("num_iteration", "episode", "nodes_touched", "_last_average_policy_loss")
CHUNK_ROWS = 8192
DENSE_FEATURE_ENCODING = "dense_float32_v1"
PACKED_FEATURE_ENCODING = "binary_packbits_little_v1"
FEATURE_COLUMNS = {"infostate_buf": "infostate_size", "history_buf": "history_size",
                   "next_history_buf": "history_size", "next_state_buf": "state_size"}


def trainers(solver):
    return dict(regret_0=solver.regret_trainers[0], regret_1=solver.regret_trainers[1],
                critic=solver.q_value_trainer, policy=solver.ave_policy_trainer)


def feature_encoder_metadata(solver):
    encoder = getattr(solver, "feature_encoder", None)
    return None if encoder is None else encoder.metadata()


def replay_encoding(buffer):
    """Describe physical storage separately from the learner's logical inputs."""
    return dict(feature_encoding=getattr(buffer, "feature_encoding", DENSE_FEATURE_ENCODING),
                feature_dimensions={column: getattr(buffer, dimension)
                                    for column, dimension in FEATURE_COLUMNS.items()
                                    if isinstance(getattr(buffer, column, None), np.ndarray)})


def saved_replay_encoding(saved):
    encoding = saved.get("feature_encoding", DENSE_FEATURE_ENCODING)
    dimensions = saved.get("feature_dimensions")
    if dimensions is None and encoding == DENSE_FEATURE_ENCODING:
        # Archives predating explicit storage metadata contained dense features.
        dimensions = {column: spec["shape"][1] for column, spec in saved["arrays"].items()
                      if column in FEATURE_COLUMNS and len(spec["shape"]) == 2}
    return dict(feature_encoding=encoding, feature_dimensions=dimensions)


def runtime_contract():
    return dict(python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                torch=str(torch.__version__), numpy=np.__version__, ray=version("ray"),
                open_spiel=version("open_spiel"), scipy=version("scipy"))


def learner_state(solver):
    return dict(
        trainers={name: {key: deepcopy(getattr(trainer, key).state_dict())
                        for key in (*MODELS, *OPTIMIZERS) if hasattr(trainer, key)}
                  for name, trainer in trainers(solver).items()},
        model_modes={name: {key: getattr(trainer, key).training for key in MODELS if hasattr(trainer, key)}
                     for name, trainer in trainers(solver).items()},
        rng=solver._capture_rng_state(), counters={key: getattr(solver, key) for key in COUNTERS},
        phase_seconds=deepcopy(solver.phase_seconds), parallel_totals=deepcopy(solver.parallel_totals),
        logger_pending=deepcopy(solver.logger._pending), logger_history=deepcopy(solver.logger.history),
        checkpoint_rows=deepcopy(solver.checkpoint_rows))


def save_state(directory, solver, *, training_config, seed, target_hours, elapsed_seconds,
               is_smoke=False, parent=None, experiment=config):
    if (not getattr(solver, "safe_to_snapshot", False)
            or solver._active_checkpoint_started_at is not None):
        raise ValueError("Save a full state only after a completed iteration and checkpoint RNG restoration")
    if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise ValueError("Invalid completed active time")
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    temporary = directory.with_name(directory.name + ".tmp")
    temporary.mkdir(parents=True, exist_ok=False)
    payload = learner_state(solver)
    torch.save(payload, temporary / "learner.pt")
    buffers = {}
    for name, trainer in trainers(solver).items():
        buf = trainer.buffer
        size = min(len(buf), buf.buffer_size)
        arrays = {}
        for key, value in vars(buf).items():
            if isinstance(value, np.ndarray):
                filename = f"{name}__{key}.npy"
                np.save(temporary / filename, value[:size], allow_pickle=False)
                arrays[key] = dict(file=filename, shape=list(value[:size].shape), dtype=value.dtype.str)
        buffers[name] = dict(capacity=buf.buffer_size, populated_rows=size, arrays=arrays,
                             **replay_encoding(buf),
                             counters={key: getattr(buf, key) for key in ("cur_id", "size") if hasattr(buf, key)})
    metadata = dict(schema=SCHEMA, algorithm_id=experiment.ALGORITHM_ID, seed=seed, is_smoke=is_smoke,
                    training_config=training_config, training_config_sha256=canonical_sha256(training_config),
                    feature_encoder=feature_encoder_metadata(solver), game=serialisable_game_definition(),
                    repository_commit=repository_commit(ROOT), baseline_commit=experiment.BASELINE_COMMIT,
                    runtime=runtime_contract(), threads=torch.get_num_threads(), worker_count=8,
                    traversal_rng=experiment.contract()["traversal_rng"],
                    boundary="completed_outer_iteration_after_policy_checkpoint_rng_restoration",
                    completed_target_hours=target_hours, active_seconds=elapsed_seconds,
                    iteration=solver.num_iteration, episode=solver.episode, nodes_touched=solver.nodes_touched,
                    buffers=buffers, parent=parent,
                    files={p.name: dict(sha256=sha256_file(p), size_bytes=p.stat().st_size)
                           for p in temporary.iterdir() if p.is_file()})
    write_json(temporary / "manifest.json", metadata)
    # Verify all serialized bytes and replay shapes before publishing the directory.
    verify_state(temporary, experiment=experiment)
    temporary.replace(directory)
    return metadata


def verify_state(directory, *, experiment=config):
    directory = Path(directory)
    meta = read_json(directory / "manifest.json")
    if (meta["schema"] != SCHEMA or meta["algorithm_id"] != experiment.ALGORITHM_ID
            or meta["boundary"] != "completed_outer_iteration_after_policy_checkpoint_rng_restoration"
            or meta["worker_count"] != 8 or meta["seed"] not in experiment.SEEDS
            or meta["training_config_sha256"] != canonical_sha256(meta["training_config"])
            or not math.isfinite(meta["active_seconds"]) or meta["active_seconds"] <= 0
            or meta["iteration"] < 1 or meta["nodes_touched"] < meta["episode"]
            or meta["episode"] != meta["iteration"] * 2 * meta["training_config"]["num_traversals"]):
        raise ValueError("Invalid training-state contract/counters")
    if set(meta["buffers"]) != {"regret_0", "regret_1", "critic", "policy"}:
        raise ValueError("Incomplete replay inventory")
    required = {"learner.pt"}
    for buf in meta["buffers"].values():
        required.update(spec["file"] for spec in buf["arrays"].values())
    if set(meta["files"]) != required:
        raise ValueError("Incomplete state-file inventory")
    for name, record in meta["files"].items():
        path = directory / name
        if Path(name).name != name or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Unsafe training-state path")
        if not path.is_file() or path.stat().st_size != record["size_bytes"] or sha256_file(path) != record["sha256"]:
            raise ValueError(f"Missing/corrupt training state: {name}")
    for name, buf in meta["buffers"].items():
        size, capacity, counters = buf["populated_rows"], buf["capacity"], buf["counters"]
        if capacity < 1 or size < 0 or size > capacity or counters["cur_id"] < 0:
            raise ValueError("Invalid replay counters")
        if name == "critic":
            if (set(counters) != {"cur_id", "size"} or counters["size"] != size
                    or counters["cur_id"] >= capacity or (size < capacity and counters["cur_id"] != size)):
                raise ValueError("Invalid circular replay counters")
        elif set(counters) != {"cur_id"} or min(counters["cur_id"], capacity) != size:
            raise ValueError("Invalid reservoir counter")
        storage = saved_replay_encoding(buf)
        encoding, dimensions = storage["feature_encoding"], storage["feature_dimensions"]
        feature_columns = set(buf["arrays"]) & set(FEATURE_COLUMNS)
        if (encoding not in (DENSE_FEATURE_ENCODING, PACKED_FEATURE_ENCODING)
                or not isinstance(dimensions, dict) or set(dimensions) != feature_columns
                or any(not isinstance(width, int) or width < 1 for width in dimensions.values())):
            raise ValueError("Invalid replay feature encoding")
        for column, spec in buf["arrays"].items():
            value = np.load(directory / spec["file"], mmap_mode="r", allow_pickle=False)
            if list(value.shape) != spec["shape"] or len(value) != size or value.dtype.str != spec["dtype"]:
                raise ValueError("Invalid saved replay shape/dtype")
            if column in dimensions:
                packed = encoding == PACKED_FEATURE_ENCODING
                width = (dimensions[column] + 7) // 8 if packed else dimensions[column]
                dtype = np.dtype(np.uint8 if packed else np.float32)
                if value.ndim != 2 or value.shape[1] != width or value.dtype != dtype:
                    raise ValueError("Invalid replay feature dimensions/dtype")
            for start in range(0, size, CHUNK_ROWS):
                chunk = value[start:start + CHUNK_ROWS]
                if not np.isfinite(chunk).all():
                    raise ValueError("Nonfinite saved replay")
                if encoding == PACKED_FEATURE_ENCODING and column in dimensions:
                    from vr_deep_cfr.packed_replay import validate_packed
                    validate_packed(chunk, dimensions[column])
            del value
    return meta


def restore_state(directory, solver, *, training_config, seed, start_hours, is_smoke=False,
                  experiment=config):
    directory = Path(directory)
    meta = verify_state(directory, experiment=experiment)
    checks = dict(training_config=training_config, seed=seed, is_smoke=is_smoke,
                  completed_target_hours=start_hours, feature_encoder=feature_encoder_metadata(solver),
                  game=serialisable_game_definition(), threads=torch.get_num_threads(),
                  repository_commit=repository_commit(ROOT), runtime=runtime_contract(),
                  baseline_commit=experiment.BASELINE_COMMIT,
                  traversal_rng=experiment.contract()["traversal_rng"])
    for key, expected in checks.items():
        if meta.get(key) != expected:
            raise ValueError(f"Resume incompatibility: {key}; use the source commit/configuration/runtime")
    # Validate the complete replay inventory before touching any learner state.
    # In particular a packed archive must never be accepted into a dense buffer.
    for name, trainer in trainers(solver).items():
        buf, saved = trainer.buffer, meta["buffers"][name]
        arrays = {key: value for key, value in vars(buf).items() if isinstance(value, np.ndarray)}
        if (buf.buffer_size != saved["capacity"] or set(arrays) != set(saved["arrays"])
                or replay_encoding(buf) != saved_replay_encoding(saved)):
            raise ValueError(f"Incompatible replay schema: {name}")
        for key, value in arrays.items():
            spec = saved["arrays"][key]
            if list(value.shape[1:]) != spec["shape"][1:] or value.dtype.str != spec["dtype"]:
                raise ValueError(f"Incompatible replay dimensions/dtype: {name}.{key}")
    # Own, integrity-checked archives only; this payload includes Python/NumPy RNG.
    payload = torch.load(directory / "learner.pt", map_location="cpu", weights_only=False)
    if set(payload["trainers"]) != set(trainers(solver)):
        raise ValueError("Missing trainer state")
    for name, trainer in trainers(solver).items():
        states = payload["trainers"][name]
        expected = {key for key in (*MODELS, *OPTIMIZERS) if hasattr(trainer, key)}
        if name == "critic":
            expected.add("best_model")
        if set(states) != expected:
            raise ValueError(f"Incomplete model/optimizer state: {name}")
        for key, saved in states.items():
            if key in MODELS:
                current = getattr(trainer, key, trainer.model).state_dict()
                if (set(saved) != set(current)
                        or any(not isinstance(value, torch.Tensor) or value.shape != current[field].shape
                               or value.dtype != current[field].dtype for field, value in saved.items())):
                    raise ValueError(f"Incompatible model state: {name}.{key}")
                if key not in payload["model_modes"].get(name, {}):
                    raise ValueError(f"Missing model mode: {name}.{key}")
            else:
                # Optimizer loading validates parameter-group compatibility; do
                # it on a small copy so a bad later trainer cannot partly restore.
                deepcopy(getattr(trainer, key)).load_state_dict(saved)
    if (payload["counters"]["num_iteration"] != meta["iteration"]
            or any(payload["counters"][key] != meta[key] for key in ("episode", "nodes_touched"))):
        raise ValueError("Learner and manifest counters disagree")
    if (payload["parallel_totals"]["collections"] != 2 * meta["iteration"]
            or payload["parallel_totals"]["traversals"] != meta["episode"]):
        raise ValueError("Invalid parallel continuation counters")
    for name, trainer in trainers(solver).items():
        states = payload["trainers"][name]
        for key, state in states.items():
            if not hasattr(trainer, key):
                setattr(trainer, key, trainer.init_model())
            getattr(trainer, key).load_state_dict(state)
            if key in MODELS:
                getattr(trainer, key).train(payload["model_modes"][name][key])
        buf, saved = trainer.buffer, meta["buffers"][name]
        arrays = {key: value for key, value in vars(buf).items() if isinstance(value, np.ndarray)}
        for key, value in arrays.items():
            source = np.load(directory / saved["arrays"][key]["file"], mmap_mode="r", allow_pickle=False)
            for start in range(0, len(source), CHUNK_ROWS):
                stop = min(start + CHUNK_ROWS, len(source))
                value[start:stop] = source[start:stop]
            del source
        for key, value in saved["counters"].items():
            setattr(buf, key, value)
    for key in COUNTERS:
        setattr(solver, key, payload["counters"][key])
    solver.phase_seconds = payload["phase_seconds"]
    solver.parallel_totals = payload["parallel_totals"]
    solver.logger._pending, solver.logger.history = payload["logger_pending"], payload["logger_history"]
    solver.checkpoint_rows = payload["checkpoint_rows"]
    solver.elapsed_before_resume = meta["active_seconds"]
    solver.safe_to_snapshot = True
    solver._stop_requested = False
    solver._last_iteration_seconds = None
    encoder = getattr(solver, "feature_encoder", None)
    if encoder is not None:
        encoder._information_cache.clear()
        encoder._full_state_cache.clear()
    # Restore LAST: model/optimizer/actor construction must not advance learning RNG.
    solver._restore_rng_state(payload["rng"])
    return meta
