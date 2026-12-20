"""Stream exact replay packing while retaining the frozen learner-state contract."""

from copy import deepcopy
import hashlib
from pathlib import Path
import re
import shutil
from types import FunctionType

import numpy as np

from experiments.fhp.exp6_vr_deep_ray8_48h import training_state as original
from experiments.fhp.exp8_vr_deep_rich_ae_48h import config as source_config
from fhp_vr_deep.io_utils import read_json, sha256_file
from . import source
from .packed_replay import FEATURE_ENCODING, FEATURE_SPECS, decode_features, pack_features, validate_packed

CHUNK_ROWS = 8192
FEATURE_COUNTS = {
    "regret_0": {"infostate_buf": 231},
    "regret_1": {"infostate_buf": 231},
    "policy": {"infostate_buf": 231},
    "critic": {"history_buf": 359, "next_history_buf": 359, "next_state_buf": 231},
}
STORAGE = dict(feature_encoding=FEATURE_ENCODING, logical_feature_dtype="float32",
               continuous_storage="verbatim_float32_bytes", binary_bitorder="little")


def _bind(function, **bindings):
    namespace = dict(function.__globals__, **bindings)
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def _storage_for(name):
    counts = FEATURE_COUNTS[name]
    return dict(feature_encoding=FEATURE_ENCODING, feature_dimensions=dict(counts),
                feature_binary_prefixes={key: FEATURE_SPECS[count]["binary_prefix"] for key, count in counts.items()},
                feature_storage_widths={key: FEATURE_SPECS[count]["packed_bytes"] for key, count in counts.items()})


def _migration(raw):
    return dict(source_manifest_json=raw.decode("utf-8"),
                source_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                source_storage="dense_float32", target_storage=FEATURE_ENCODING,
                lossless_validation="bitwise_float32_roundtrip_each_chunk")


def _verify_migration(meta):
    record = meta.get("storage_migration")
    if (not isinstance(record, dict) or record.get("source_storage") != "dense_float32"
            or record.get("target_storage") != FEATURE_ENCODING
            or record.get("lossless_validation") != "bitwise_float32_roundtrip_each_chunk"
            or not isinstance(record.get("source_manifest_json"), str)):
        raise ValueError("Missing exact replay migration provenance")
    raw = record["source_manifest_json"].encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != record.get("source_manifest_sha256"):
        raise ValueError("Packed archive source manifest checksum mismatch")
    old = source.verify_metadata(raw, meta["seed"], smoke=meta["is_smoke"])
    if set(meta.get("buffers", {})) != set(old["buffers"]):
        raise ValueError("Packed archive changed replay buffer inventory")
    for name, before in old["buffers"].items():
        after = meta["buffers"][name]
        if after.get("capacity") != before["capacity"] or set(after.get("arrays", {})) != set(before["arrays"]):
            raise ValueError("Packed archive changed replay capacity or scalar inventory")
        for column, spec in before["arrays"].items():
            new_spec = after["arrays"][column]
            if new_spec["file"] != spec["file"]:
                raise ValueError("Packed archive changed replay column filenames")
            if column not in FEATURE_COUNTS[name]:
                expected_shape = [after["populated_rows"], *spec["shape"][1:]]
                if new_spec["dtype"] != spec["dtype"] or new_spec["shape"] != expected_shape:
                    raise ValueError(f"Packed archive changed scalar shape/dtype: {name}.{column}")
    if meta["archive_kind"] == "source_conversion":
        ignored = {"buffers", "files", "replay_storage", "storage_migration", "archive_kind"}
        if {key: value for key, value in meta.items() if key not in ignored} != {
                key: value for key, value in old.items() if key not in ignored}:
            raise ValueError("Replay conversion changed the original learner contract or counters")
        for name, before in old["buffers"].items():
            after = meta["buffers"][name]
            for key in ("capacity", "populated_rows", "counters"):
                if after[key] != before[key]:
                    raise ValueError("Replay conversion changed buffer counters or capacity")
            if set(after["arrays"]) != set(before["arrays"]):
                raise ValueError("Replay conversion changed array inventory")
            for column, spec in before["arrays"].items():
                new_spec = after["arrays"][column]
                if new_spec["file"] != spec["file"] or new_spec["shape"][0] != spec["shape"][0]:
                    raise ValueError("Replay conversion changed column names or row order contract")
                if column not in FEATURE_COUNTS[name] and (new_spec != spec or meta["files"][spec["file"]] != old["files"][spec["file"]]):
                    raise ValueError("Replay conversion changed a scalar replay column")
        if meta["files"]["learner.pt"] != old["files"]["learner.pt"]:
            raise ValueError("Replay conversion changed model, optimizer or RNG bytes")
    elif meta["archive_kind"] == "continued_state":
        from . import config
        if (meta.get("algorithm_id") != config.ALGORITHM_ID
                or meta.get("baseline_commit") != source.SOURCE_COMMIT
                or meta.get("learner_commit") != source.SOURCE_COMMIT
                or not re.fullmatch(r"[0-9a-f]{40}", str(meta.get("driver_commit", "")))):
            raise ValueError("Packed final archive has invalid learner/driver identity")
        for key in ("training_config", "training_config_sha256", "game", "feature_encoder",
                    "runtime", "threads", "traversal_rng", "repository_commit", "worker_count", "boundary"):
            if meta.get(key) != old[key]:
                raise ValueError(f"Packed final archive changed the historical contract: {key}")
        if (meta.get("completed_target_hours") != 72
                or any(meta.get(key, -1) <= old[key] for key in ("iteration", "episode", "nodes_touched", "active_seconds"))
                or (not meta["is_smoke"] and meta["active_seconds"] < 72 * 3600)):
            raise ValueError("Packed final archive has not completed its continuation")
        parent = meta.get("parent")
        source.verify_parent(parent, meta["seed"], smoke=meta["is_smoke"])
        expected = dict(manifest_sha256=record["source_manifest_sha256"],
                        actual_active_seconds=old["active_seconds"], iteration=old["iteration"],
                        episode=old["episode"], nodes_touched=old["nodes_touched"])
        if any(parent.get(key) != value for key, value in expected.items()):
            raise ValueError("Packed final state lost its original source lineage")
    else:
        raise ValueError("Unknown packed archive kind")
    return old


def verify_archive(directory, *, experiment):
    directory = Path(directory)
    meta = read_json(directory / "manifest.json")
    if meta.get("replay_storage") != STORAGE:
        raise ValueError("Archive does not declare the exact mixed replay storage format")
    _verify_migration(meta)
    # Preserve the original schema, inventory, counter and checksum validation.
    original.verify_state(directory, experiment=experiment)
    for name, saved in meta["buffers"].items():
        descriptor = _storage_for(name)
        if any(saved.get(key) != value for key, value in descriptor.items()):
            raise ValueError(f"Wrong packed replay dimensions/format: {name}")
        for column, count in FEATURE_COUNTS[name].items():
            spec = saved["arrays"][column]
            expected_shape = [saved["populated_rows"], FEATURE_SPECS[count]["packed_bytes"]]
            if spec["shape"] != expected_shape or spec["dtype"] != np.dtype(np.uint8).str:
                raise ValueError(f"Wrong packed replay shape/dtype: {name}.{column}")
            values = np.load(directory / spec["file"], mmap_mode="r", allow_pickle=False)
            for start in range(0, len(values), CHUNK_ROWS):
                validate_packed(values[start:start + CHUNK_ROWS], count)
            del values
    return meta


def convert_source(directory, destination, *, seed, smoke=False):
    """Verify trusted dense source, then stream populated rows into a new archive."""
    directory, destination = Path(directory), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    raw = (directory / "manifest.json").read_bytes()
    before = source.verify_source(directory, seed, smoke=smoke)
    original.verify_state(directory, experiment=source_config)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.mkdir(parents=True, exist_ok=False)
    meta = deepcopy(before)
    meta.update(replay_storage=deepcopy(STORAGE), storage_migration=_migration(raw),
                archive_kind="source_conversion")
    shutil.copyfile(directory / "learner.pt", temporary / "learner.pt")
    for name, buffer in meta["buffers"].items():
        buffer.update(_storage_for(name))
        for column, spec in buffer["arrays"].items():
            path = directory / spec["file"]
            output = temporary / spec["file"]
            if column not in FEATURE_COUNTS[name]:
                shutil.copyfile(path, output)
                continue
            count = FEATURE_COUNTS[name][column]
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != count:
                raise ValueError(f"Unexpected original dense replay shape/dtype: {name}.{column}")
            shape = (len(values), FEATURE_SPECS[count]["packed_bytes"])
            packed = np.lib.format.open_memmap(output, mode="w+", dtype=np.uint8, shape=shape)
            for start in range(0, len(values), CHUNK_ROWS):
                stop = min(start + CHUNK_ROWS, len(values))
                chunk = values[start:stop]
                encoded = pack_features(chunk, count)
                decoded = decode_features(encoded, count)
                if not np.array_equal(chunk.view(np.uint32), decoded.view(np.uint32)):
                    raise ValueError(f"Replay migration is not bitwise lossless: {name}.{column}")
                packed[start:stop] = encoded
                del chunk, encoded, decoded
            packed.flush()
            del packed, values
            spec.update(shape=list(shape), dtype=np.dtype(np.uint8).str)
    meta["files"] = {path.name: dict(sha256=sha256_file(path), size_bytes=path.stat().st_size)
                     for path in temporary.iterdir() if path.is_file()}
    original.write_json(temporary / "manifest.json", meta)
    verify_archive(temporary, experiment=source_config)
    temporary.replace(destination)
    return meta


def _restore(directory, solver, *, training_config, seed, start_hours, smoke, experiment):
    restore = _bind(original.restore_state, config=experiment,
                    verify_state=lambda path: verify_archive(path, experiment=experiment))
    return restore(directory, solver, training_config=training_config, seed=seed,
                   start_hours=start_hours, is_smoke=smoke)


def restore_source(directory, solver, *, training_config, seed, smoke=False):
    return _restore(directory, solver, training_config=training_config, seed=seed,
                    start_hours=48, smoke=smoke, experiment=source_config)


def restore_state(directory, solver, *, training_config, seed, start_hours=72, smoke=False, experiment=None):
    if experiment is None:
        from . import config as experiment
    return _restore(directory, solver, training_config=training_config, seed=seed,
                    start_hours=start_hours, smoke=smoke, experiment=experiment)


def save_state(directory, solver, *, training_config, seed, target_hours, elapsed_seconds,
               is_smoke=False, parent, storage_migration, experiment):
    """Use the original atomic saver, adding explicit storage before verification."""
    from . import config
    def finalize(temporary, *, experiment):
        meta = read_json(Path(temporary) / "manifest.json")
        meta.update(replay_storage=deepcopy(STORAGE), storage_migration=deepcopy(storage_migration),
                    archive_kind="continued_state", learner_commit=source.SOURCE_COMMIT,
                    driver_commit=config.driver_commit(required=True))
        for name, buffer in meta["buffers"].items():
            buffer.update(_storage_for(name))
        original.write_json(Path(temporary) / "manifest.json", meta)
        return verify_archive(temporary, experiment=experiment)
    saver = _bind(original.save_state, verify_state=finalize)
    saver(directory, solver, training_config=training_config, seed=seed, target_hours=target_hours,
          elapsed_seconds=elapsed_seconds, is_smoke=is_smoke, parent=parent, experiment=experiment)
    return read_json(Path(directory) / "manifest.json")
