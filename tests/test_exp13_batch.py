"""Continuation launch contracts, using no cloud jobs or training benchmarks."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "gcp/exp13_vr_deep_rich_ae_72h_batch.py"
PROJECT = "praxis-citron-391817"
BUCKET = f"gs://{PROJECT}-fhp-vr-deep-results"
SERVICE_ACCOUNT = f"fhp-vr-deep-runner@{PROJECT}.iam.gserviceaccount.com"
SOURCE_RUN = "vr8-rich48-20261101-234215"
SOURCE_COMMIT = "70abec44561c5e141edf870512ec4237cf9fe4ad"


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "gcp"))
    return importlib.import_module("exp13_vr_deep_rich_ae_72h_batch")


@pytest.fixture
def arguments(launcher):
    return SimpleNamespace(
        project=PROJECT, region="us-central1", bucket=BUCKET,
        service_account=SERVICE_ACCOUNT, repo_ref="a" * 40,
        run_id="vr13-contract-check", experiment=launcher.EXPERIMENT,
    )


def script_of(job):
    return job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]


def test_all_stage_scripts_and_three_seed_allocation(launcher, arguments):
    batch = importlib.import_module("exp1_vr_deep_pdcfr_24h_batch")
    batch.validate(arguments)
    for stage in ("controller", "smoke", "train", "aggregate"):
        job = batch.build_job(arguments, stage)
        group = job["taskGroups"][0]
        script = script_of(job)
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        assert job["allocationPolicy"]["serviceAccount"]["email"] == SERVICE_ACCOUNT
        assert "export PROJECT_ID=praxis-citron-391817" in script
        assert "export REGION=us-central1" in script
        assert "export BUCKET=" + BUCKET in script
        assert group["taskSpec"]["maxRetryCount"] == 0
        assert group["taskCountPerNode"] == 1
        if stage in ("smoke", "train"):
            assert group["taskSpec"]["computeResource"] == dict(cpuMilli=16000, memoryMib=15360)
            policy = job["allocationPolicy"]["instances"][0]["policy"]
            assert policy["machineType"] == "n2-custom-16-16384"
            assert policy["bootDisk"] == dict(sizeGb=200, type="pd-balanced")
        if stage == "train":
            assert group["taskCount"] == group["parallelism"] == 3
            assert group["taskSpec"]["maxRunDuration"] == "259200s"
            assert '--resume-from "$WORK/resume-state"' in script
            assert f"{BUCKET}/{SOURCE_RUN}/workers/" in script
            assert 'training_state "$WORK/resume-state"' in script
        else:
            assert group["taskCount"] == group["parallelism"] == 1


def test_runtime_stage_uses_frozen_learner_and_source_python(launcher, arguments):
    batch = importlib.import_module("exp1_vr_deep_pdcfr_24h_batch")
    assert launcher.source.SOURCE_COMMIT == SOURCE_COMMIT
    assert launcher.source.SOURCE_RUN_ID == SOURCE_RUN
    for stage in ("smoke", "train", "aggregate"):
        script = batch.script(arguments, stage)
        assert "training_state/manifest.json" in script
        assert f"gcloud storage cp {BUCKET}/{SOURCE_RUN}/workers/" in script
        assert 'uv python install "$FHP_STATE_PYTHON"' in script
        assert 'uv venv --python "$FHP_STATE_PYTHON"' in script
        assert "export EXP13_DRIVER_COMMIT=" in script
        assert 'prepare-local --directory "$WORK/learner"' in script
        assert 'cd "$WORK/learner"' in script
        assert script.index('prepare-local --directory "$WORK/learner"') < script.index('cd "$WORK/learner"')
        assert script.index('cd "$WORK/learner"') < script.index("-r requirements.txt")
        assert script.index('cd "$WORK/learner"') < script.index("-r requirements-ray.txt")
        assert "experiments.fhp.exp13_vr_deep_rich_ae_72h.source runtime" in script
        assert "storage buckets describe" not in script
        assert "clever-overview-399515" not in script
    controller = batch.script(arguments, "controller")
    assert "prepare-local" not in controller
    assert "source runtime" not in controller
    assert "pip install" not in controller
    assert "orchestrate" in controller


def test_correctness_smoke_disables_throughput_gate(launcher, arguments):
    batch = importlib.import_module("exp1_vr_deep_pdcfr_24h_batch")
    script = batch.script(arguments, "smoke")
    assert launcher.EXPERIMENT["skip_efficiency_benchmark"] is True
    assert "if [[ 1 == 0 ]]; then\npython -m benchmarks.vr_deep_efficiency" in script
    assert "export FHP_RUN_RAY_TESTS=1" in script
    assert "export FHP_RUN_MEMORY_TESTS=1" in script
    assert 'export EXP13_MEMORY_REPORT="$OUT/packing_memory_gate.json"' in script
    assert "tests/test_exp13_vr_deep_rich_ae_72h.py" in script
    assert "tests/test_exp13_packed_replay.py" in script
    assert "tests/test_exp13_memory.py" in script
    assert "experiments.fhp.exp13_vr_deep_rich_ae_72h.run smoke" in script
    assert "--threads 8" in script


def test_preflight_verifies_bucket_and_source_before_submission(launcher, arguments, monkeypatch):
    events = []
    monkeypatch.setattr(launcher, "verify_regions", lambda args: events.append("bucket"))
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kwargs: events.append(command))
    monkeypatch.setattr(launcher.source, "preflight_source", lambda **kwargs: events.append(kwargs))
    launcher.preflight(arguments)
    assert events[0] == "bucket"
    assert events[-1] == {"project": PROJECT}
    revision_checks = events[1:-1]
    assert revision_checks
    assert all(command[:4] == ["git", "-C", str(ROOT), "cat-file"] for command in revision_checks)
    assert all(command[-1].startswith(arguments.repo_ref + ":") for command in revision_checks)
    assert any(command[-1].endswith("source_contract.json") for command in revision_checks)


def test_bad_bucket_stops_before_source_access(launcher, arguments, monkeypatch):
    def reject_bucket(args):
        raise ValueError("Outputs require a regional europe-west1 bucket")

    def unexpected_access(*args, **kwargs):
        pytest.fail("Source must not be accessed after bucket validation failed")

    monkeypatch.setattr(launcher, "verify_regions", reject_bucket)
    monkeypatch.setattr(launcher.source, "preflight_source", unexpected_access)
    monkeypatch.setattr(launcher.subprocess, "run", unexpected_access)
    with pytest.raises(ValueError, match="europe-west1"):
        launcher.preflight(arguments)


def test_dry_run_defaults_to_praxis_without_cloud_access(tmp_path):
    environment = dict(os.environ)
    for name in ("PROJECT_ID", "REGION", "BUCKET", "SA_EMAIL"):
        environment.pop(name, None)
    gcloud = tmp_path / "gcloud"
    gcloud.write_text("#!/bin/sh\necho unexpected-cloud-access >&2\nexit 90\n")
    gcloud.chmod(0o755)
    environment["PATH"] = str(tmp_path) + os.pathsep + environment["PATH"]
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), "dry-run", "--repo-ref", "a" * 40,
         "--run-id", "vr13-offline-check"], env=environment,
        text=True, capture_output=True, check=True,
    )
    jobs = json.loads(result.stdout)
    assert set(jobs) == {"controller", "smoke", "train", "aggregate"}
    assert all(job["allocationPolicy"]["serviceAccount"]["email"] == SERVICE_ACCOUNT
               for job in jobs.values())


@pytest.mark.parametrize("action", ["dry-run", "run", "smoke-only", "orchestrate", "aggregate-only"])
@pytest.mark.parametrize("field,value", [
    ("PROJECT_ID", "clever-overview-399515"),
    ("BUCKET", "gs://clever-overview-399515-fhp-vr-deep-results"),
    ("SA_EMAIL", "fhp-vr-deep-runner@clever-overview-399515.iam.gserviceaccount.com"),
    ("REGION", "europe-west1"),
])
def test_stale_environment_fails_before_cloud_access(tmp_path, action, field, value):
    environment = dict(os.environ, PROJECT_ID=PROJECT, REGION="us-central1",
                       BUCKET=BUCKET, SA_EMAIL=SERVICE_ACCOUNT)
    environment[field] = value
    gcloud = tmp_path / "gcloud"
    gcloud.write_text("#!/bin/sh\necho unexpected-cloud-access >&2\nexit 90\n")
    gcloud.chmod(0o755)
    environment["PATH"] = str(tmp_path) + os.pathsep + environment["PATH"]
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), action, "--repo-ref", "a" * 40,
         "--run-id", "vr13-stale-check"], env=environment,
        text=True, capture_output=True,
    )
    assert result.returncode == 2
    assert "requires" in result.stderr
    assert "unexpected-cloud-access" not in result.stderr


def test_prepare_local_restores_historical_blobs_from_partial_driver_clone(tmp_path, launcher, monkeypatch):
    """Match cloud's partial clone: old learner blobs need not exist locally."""
    def git(*args):
        return subprocess.run(["git", *map(str, args)], check=True, text=True,
                              capture_output=True).stdout.strip()

    origin = tmp_path / "origin"
    git("init", origin)
    git("-C", origin, "config", "user.name", "Experiment test")
    git("-C", origin, "config", "user.email", "experiment@example.invalid")
    git("-C", origin, "config", "uploadpack.allowFilter", "true")
    (origin / "tests").mkdir()
    (origin / "tests/test_existing.py").write_text("# Historical test.\n")
    (origin / "learner.txt").write_text("Original learner.\n")
    git("-C", origin, "add", ".")
    git("-C", origin, "commit", "-m", "Historical learner")
    source_commit = git("-C", origin, "rev-parse", "HEAD")
    (origin / "learner.txt").write_text("Later changed learner.\n")
    package = origin / launcher.PACKAGE
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "driver.txt").write_text("Continuation driver overlay.\n")
    for path in launcher.OVERLAY_TESTS:
        (origin / path).write_text("# Continuation or packing test.\n")
    git("-C", origin, "add", ".")
    git("-C", origin, "commit", "-m", "New driver")
    driver_commit = git("-C", origin, "rev-parse", "HEAD")
    driver = tmp_path / "driver"
    git("clone", "--filter=blob:none", origin.as_uri(), driver)
    monkeypatch.setattr(launcher, "ROOT", driver)
    monkeypatch.setattr(launcher.source, "SOURCE_COMMIT", source_commit)
    learner = tmp_path / "learner"
    result = launcher.prepare_local(learner)
    assert (learner / "learner.txt").read_text() == "Original learner.\n"
    assert (driver / "learner.txt").read_text() == "Later changed learner.\n"
    assert git("-C", driver, "rev-parse", "HEAD") == driver_commit
    assert git("-C", learner, "rev-parse", "HEAD") == source_commit
    assert git("-C", learner, "diff", "--name-only", source_commit) == ""
    assert (learner / launcher.PACKAGE / "driver.txt").read_text() == "Continuation driver overlay.\n"
    assert all((learner / path).is_file() for path in launcher.OVERLAY_TESTS)
    assert not (learner / "tests/test_exp13_batch.py").exists()
    assert result["learner_commit"] == source_commit
    assert result["driver_commit"] == driver_commit
