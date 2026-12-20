"""Pinned Experiment 8 input contract, usable without the learner dependencies.

Only the tiny manifests are hashed here. The frozen restore verifies every replay
and learner byte before loading; it also enforces the original runtime and commit.
"""
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import subprocess

CONTRACT = json.loads(Path(__file__).with_name("source_contract.json").read_text())
PROJECT = CONTRACT["project"]
SOURCE_RUN_ID = CONTRACT["source_run_id"]
SOURCE_COMMIT = CONTRACT["source_commit"]
SOURCE_URI = CONTRACT["source_uri"]
ROOT = Path(__file__).resolve().parents[3]


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _canonical_sha256(value):
    return _sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode())


def _pin(seed):
    if type(seed) is not int or str(seed) not in CONTRACT["seeds"]:
        raise ValueError("Source seed must be 0, 1 or 2")
    return CONTRACT["seeds"][str(seed)]


def _smoke_config():
    result = deepcopy(CONTRACT["seeds"]["0"]["manifest"]["training_config"])
    for name in ("advantage", "ave_policy", "baseline"):
        result[f"{name}_buffer_size"] = 128
        result[f"{name}_batch_size"] = 2
        result[f"{name}_network_train_steps"] = 2
    result["num_traversals"] = 16
    return result


def _verify_metadata(raw, seed, *, smoke=False):
    pin = _pin(seed)
    meta = json.loads(raw)
    if not smoke:
        if _sha256(raw) != pin["manifest_sha256"]:
            raise ValueError(f"Seed {seed}: source manifest checksum does not match the frozen pin")
        if meta != pin["manifest"]:
            raise ValueError(f"Seed {seed}: source metadata differs from the frozen contract")
        if not 48 * 3600 <= meta["active_seconds"] < 54 * 3600:
            raise ValueError("Source active time must be in [48, 54) hours")
        return meta
    expected = pin["manifest"]
    if seed != 0 or meta.get("is_smoke") is not True:
        raise ValueError("Smoke accepts only a separately generated smoke seed-0 state")
    for name in ("schema", "algorithm_id", "seed", "completed_target_hours",
                 "boundary", "worker_count", "traversal_rng", "game",
                 "feature_encoder", "baseline_commit", "repository_commit"):
        if meta.get(name) != expected[name]:
            raise ValueError(f"Smoke source has incompatible {name}")
    if meta.get("training_config") != _smoke_config():
        raise ValueError("Smoke source has incompatible training configuration")
    if meta.get("training_config_sha256") != _canonical_sha256(meta["training_config"]):
        raise ValueError("Smoke source training configuration digest does not match")
    seconds = meta.get("active_seconds")
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Smoke source must have positive finite active time")
    if (meta.get("iteration", 0) < 1
            or meta.get("episode") != meta["iteration"] * 2 * meta["training_config"]["num_traversals"]
            or meta.get("nodes_touched", -1) < meta["episode"]):
        raise ValueError("Smoke source counters are inconsistent")
    return meta


def verify_metadata(raw, seed, smoke=False):
    """Validate trusted raw source metadata without requiring dense replay files."""
    return _verify_metadata(raw, seed, smoke=smoke)


def verify_source(directory, seed, smoke=False):
    """Validate the pinned source manifest and local file inventory.

    A production source must be byte-identical to the archived manifest. Smoke
    accepts its own exact tiny Exp8 configuration and positive measured time.
    Runtime matching and full-file checksums are deferred to the frozen restore.
    """
    directory = Path(directory)
    meta = _verify_metadata((directory / "manifest.json").read_bytes(), seed, smoke=smoke)
    if set(meta.get("buffers", {})) != {"regret_0", "regret_1", "critic", "policy"}:
        raise ValueError("Source is missing replay buffers")
    required = {"learner.pt"}
    for buffer in meta["buffers"].values():
        required.update(spec["file"] for spec in buffer["arrays"].values())
    if set(meta.get("files", {})) != required:
        raise ValueError("Source archive has an incomplete file inventory")
    for name, record in meta["files"].items():
        path = directory / name
        if (Path(name).name != name or not path.resolve().is_relative_to(directory.resolve())
                or not path.is_file() or path.stat().st_size != record["size_bytes"]):
            raise ValueError(f"Source archive is missing or has wrong-sized file: {name}")
    return meta


def verify_parent(parent, seed, smoke=False):
    """Check the continuation lineage recorded in a completed worker."""
    pin = _pin(seed)
    expected = dict(run_id="local-exp8-smoke" if smoke else SOURCE_RUN_ID,
                    source_uri=None if smoke else SOURCE_URI, source_commit=SOURCE_COMMIT,
                    completed_target_hours=48, is_smoke=smoke)
    if not smoke:
        expected.update(manifest_sha256=pin["manifest_sha256"],
                        actual_active_seconds=pin["active_seconds"],
                        iteration=pin["iteration"], episode=pin["episode"],
                        nodes_touched=pin["nodes_touched"])
    if not isinstance(parent, dict) or any(parent.get(key) != value for key, value in expected.items()):
        raise ValueError("Continuation parent does not match its pinned Experiment 8 source")
    if smoke:
        elapsed = parent.get("actual_active_seconds")
        if (seed != 0 or not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed) or elapsed <= 0):
            raise ValueError("Invalid smoke parent active time")
    return parent


def _cloud(*args, project):
    return subprocess.run(["gcloud", *args, f"--project={project}"],
                          check=True, capture_output=True).stdout


def preflight_source(*, project=PROJECT):
    """Read and pin all source manifests and list object sizes; never mutate GCS."""
    if project != PROJECT:
        raise ValueError(f"Experiment 13 source preflight requires project {PROJECT}")
    verified = []
    for pin in CONTRACT["workers"]:
        seed = pin["seed"]
        prefix = f"{SOURCE_URI}/workers/{pin['worker']}/training_state"
        raw = _cloud("storage", "cat", f"{prefix}/manifest.json", project=project)
        meta = _verify_metadata(raw, seed)
        listing = _cloud("storage", "ls", "--long", f"{prefix}/*", project=project).decode()
        objects = {}
        for line in listing.splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0].isdigit() and fields[-1].startswith(prefix + "/"):
                objects[fields[-1][len(prefix) + 1:]] = int(fields[0])
        expected = {name: record["size_bytes"] for name, record in meta["files"].items()}
        expected["manifest.json"] = len(raw)
        if objects != expected:
            raise ValueError(f"Seed {seed}: remote training-state object inventory or sizes differ")
        verified.append(dict(seed=seed, source_uri=prefix, manifest_sha256=pin["manifest_sha256"],
                             object_count=len(objects), size_bytes=sum(objects.values()),
                             active_seconds=meta["active_seconds"], iteration=meta["iteration"]))
    return dict(source_run_id=SOURCE_RUN_ID, source_commit=SOURCE_COMMIT,
                source_uri=SOURCE_URI, verified_workers=verified,
                full_payload_checksums="verified by frozen restore after download")


def verify_runtime():
    """Require the historical production runtime and untouched frozen checkout."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    if commit != SOURCE_COMMIT:
        raise ValueError("Experiment 13 runtime must use the frozen Experiment 8 commit")
    changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                             check=True, capture_output=True, text=True).stdout
    if changed.strip():
        raise ValueError("The frozen Experiment 8 checkout has tracked modifications")
    actual = dict(python=platform.python_version(), system=platform.system(),
                  machine=platform.machine(), torch=version("torch"), numpy=version("numpy"),
                  ray=version("ray"), open_spiel=version("open_spiel"), scipy=version("scipy"))
    if actual != CONTRACT["runtime"]:
        raise ValueError(f"Frozen Experiment 8 runtime mismatch: expected {CONTRACT['runtime']}, got {actual}")
    return dict(source_commit=commit, runtime=actual, tracked_files="unchanged")


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("runtime", "preflight"))
    parser.add_argument("--project", default=PROJECT)
    args = parser.parse_args()
    result = verify_runtime() if args.action == "runtime" else preflight_source(project=args.project)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
