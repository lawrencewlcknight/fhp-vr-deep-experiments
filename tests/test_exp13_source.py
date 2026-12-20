"""Source pins and preflight failures without cloud calls or learner imports."""

from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from experiments.fhp.exp13_vr_deep_rich_ae_72h import source


def manifest_bytes(seed):
    # The archived writer uses this exact JSON format. The independent pinned
    # digest therefore also checks that the vendored complete metadata is exact.
    return (json.dumps(source.CONTRACT["seeds"][str(seed)]["manifest"], indent=2) + "\n").encode()


def test_vendored_manifests_reconstruct_the_three_historical_pins():
    for seed in range(3):
        pin = source.CONTRACT["seeds"][str(seed)]
        raw = manifest_bytes(seed)
        assert hashlib.sha256(raw).hexdigest() == pin["manifest_sha256"]
        meta = source._verify_metadata(raw, seed)
        assert meta == pin["manifest"]
        assert source._canonical_sha256(meta["training_config"]) == meta["training_config_sha256"]
        assert meta["repository_commit"] == source.SOURCE_COMMIT
        assert 48 * 3600 <= meta["active_seconds"] < 54 * 3600


def test_source_rejects_wrong_seed_and_even_semantically_unchanged_bytes():
    raw = manifest_bytes(0)
    with pytest.raises(ValueError, match="checksum"):
        source._verify_metadata(raw, 1)
    with pytest.raises(ValueError, match="checksum"):
        source._verify_metadata(raw + b"\n", 0)


def remote_reader(*, corrupt_inventory=None):
    calls = []

    def cloud(*args, project):
        assert project == source.PROJECT
        calls.append(args)
        seed = next(seed for seed in range(3) if f"_seed_{seed}/" in args[-1])
        pin = source.CONTRACT["seeds"][str(seed)]
        prefix = f"{source.SOURCE_URI}/workers/{pin['worker']}/training_state"
        raw = manifest_bytes(seed)
        if args[:2] == ("storage", "cat"):
            assert args[2] == prefix + "/manifest.json"
            return raw
        assert args == ("storage", "ls", "--long", prefix + "/*")
        sizes = {name: record["size_bytes"] for name, record in pin["manifest"]["files"].items()}
        sizes["manifest.json"] = len(raw)
        if seed == 1 and corrupt_inventory == "missing":
            del sizes["learner.pt"]
        elif seed == 1 and corrupt_inventory == "wrong_size":
            sizes["learner.pt"] += 1
        return "\n".join(f"{size}  2026-12-11T15:21:06Z  {prefix}/{name}"
                         for name, size in sizes.items()).encode()
    return cloud, calls


def test_cloud_preflight_checks_all_sources_without_reading_payloads(monkeypatch):
    cloud, calls = remote_reader()
    monkeypatch.setattr(source, "_cloud", cloud)
    result = source.preflight_source()
    assert len(result["verified_workers"]) == 3
    assert [worker["seed"] for worker in result["verified_workers"]] == [0, 1, 2]
    assert all(worker["object_count"] == 22 for worker in result["verified_workers"])
    assert len(calls) == 6
    assert all(call[1] != "cat" or call[2].endswith("/manifest.json") for call in calls)
    with pytest.raises(ValueError, match="requires project"):
        source.preflight_source(project="historical-project")
    assert len(calls) == 6


@pytest.mark.parametrize("corruption", ("missing", "wrong_size"))
def test_cloud_preflight_rejects_incomplete_or_changed_inventory(monkeypatch, corruption):
    cloud, _ = remote_reader(corrupt_inventory=corruption)
    monkeypatch.setattr(source, "_cloud", cloud)
    with pytest.raises(ValueError, match="inventory or sizes"):
        source.preflight_source()


def install_runtime(monkeypatch, *, commit=source.SOURCE_COMMIT, changed="", runtime=None):
    runtime = deepcopy(source.CONTRACT["runtime"] if runtime is None else runtime)
    def git_run(command, **kwargs):
        assert kwargs["cwd"] == source.ROOT
        assert kwargs["check"] is True
        if command == ["git", "rev-parse", "HEAD"]:
            return SimpleNamespace(stdout=commit + "\n")
        assert command == ["git", "status", "--porcelain", "--untracked-files=no"]
        return SimpleNamespace(stdout=changed)
    monkeypatch.setattr(source.subprocess, "run", git_run)
    monkeypatch.setattr(source.platform, "python_version", lambda: runtime["python"])
    monkeypatch.setattr(source.platform, "system", lambda: runtime["system"])
    monkeypatch.setattr(source.platform, "machine", lambda: runtime["machine"])
    monkeypatch.setattr(source, "version", lambda package: runtime[package])


def test_runtime_requires_exact_frozen_checkout_and_versions(monkeypatch):
    install_runtime(monkeypatch)
    assert source.verify_runtime()["runtime"] == source.CONTRACT["runtime"]
    install_runtime(monkeypatch, commit="a" * 40)
    with pytest.raises(ValueError, match="frozen Experiment 8 commit"):
        source.verify_runtime()
    install_runtime(monkeypatch, changed=" M vr_deep_cfr/solver.py\n")
    with pytest.raises(ValueError, match="tracked modifications"):
        source.verify_runtime()
    runtime = dict(source.CONTRACT["runtime"], python="3.11.19")
    install_runtime(monkeypatch, runtime=runtime)
    with pytest.raises(ValueError, match="runtime mismatch"):
        source.verify_runtime()
