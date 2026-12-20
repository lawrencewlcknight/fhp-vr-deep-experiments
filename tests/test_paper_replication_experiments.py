"""Experiment wiring and resource contracts; no throughput measurements."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.fhp.exp11_vr_deep_dcfr_paper_72h import config as dcfr
from experiments.fhp.exp12_vr_deep_pdcfr_paper_72h import config as pdcfr
from experiments.fhp import paper_replication as runner
from experiments.fhp.exp6_vr_deep_ray8_48h.training_state import restore_state, verify_state
from fhp_vr_deep.io_utils import read_json
from test_vr_deep_parallel import InlinePool
from vr_deep_cfr.paper_replication import make_solver


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("config", [dcfr, pdcfr])
def test_scientific_and_memory_contract(config):
    cfg = config.TRAINING_CONFIG
    assert config.SEEDS == (0, 1, 2)
    assert config.CHECKPOINT_HOURS == tuple(range(6, 73, 6))
    assert cfg["num_layers"] == 3 and cfg["num_hiddens"] == 128
    assert cfg["num_traversals"] == 10_000
    assert all(cfg[name + "_buffer_size"] == 10_000_000 for name in ("advantage", "ave_policy", "baseline"))
    assert cfg["replay_encoding"] == "binary_packbits_little_v1"
    assert config.REFERENCE_VM["machine_type"] == "n2-custom-16-32768"
    assert config.REFERENCE_VM["memory_gib"] == 32
    assert config.DEFAULT_REGION == "us-central1" and config.DEFAULT_BUCKET_LOCATION == "europe-west1"
    assert config.DEFAULT_PROJECT == config.contract()["default_compute_project"] == "praxis-citron-391817"
    assert config.DEFAULT_BUCKET == "gs://praxis-citron-391817-fhp-vr-deep-results"
    assert config.DEFAULT_SERVICE_ACCOUNT == "fhp-vr-deep-runner@praxis-citron-391817.iam.gserviceaccount.com"
    assert config.contract()["replay_storage"]["full_capacity_bytes"] == 3_040_000_000
    solver = make_solver(0, config.smoke_config(), smoke=True, pool_factory=InlinePool)
    try:
        trainers = [*solver.regret_trainers, solver.ave_policy_trainer, solver.q_value_trainer]
        assert all(t.buffer_size == t.buffer.buffer_size == 128 for t in trainers)
        assert sum(a.nbytes for t in trainers for a in vars(t.buffer).values()
                   if isinstance(a, np.ndarray)) == 128 * 304
        assert solver.q_value_trainer.extra_train_step == 0
    finally:
        solver.close()


@pytest.mark.parametrize("config", [dcfr, pdcfr])
def test_packed_worker_checkpoints_aggregate_and_resume(tmp_path, config):
    worker = runner.run_worker(tmp_path, 0, smoke=True, threads=1,
                               experiment=config, pool_factory=InlinePool)
    meta = verify_state(worker / "training_state", experiment=config)
    assert meta["feature_encoder"] is None
    assert meta["completed_target_hours"] == 72
    assert all(b["feature_encoding"] == "binary_packbits_little_v1" for b in meta["buffers"].values())
    assert len(list((worker / "checkpoints").glob("*.pt"))) == 12
    assert sorted(p.name for p in (worker / "recovery").iterdir()) == ["time_48h", "time_60h"]
    for target in (48, 60):
        recovery = verify_state(worker / "recovery" / f"time_{target:02d}h", experiment=config)
        assert recovery["completed_target_hours"] == target
    analysis = runner.aggregate(tmp_path, experiment=config, smoke=True)
    assert read_json(analysis / "summary.json")["policy_count"] == 12
    restored = make_solver(0, config.smoke_config(), smoke=True, pool_factory=InlinePool)
    try:
        restore_state(worker / "training_state", restored, training_config=config.smoke_config(),
                      seed=0, start_hours=72, is_smoke=True, experiment=config)
        restored.iteration()
        assert restored.num_iteration == meta["iteration"] + 1
    finally:
        restored.close()


def test_cloud_allocation_and_no_throughput_gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "gcp"))
    shared = importlib.import_module("paper_replication_batch")
    batch = importlib.import_module("exp1_vr_deep_pdcfr_24h_batch")
    for config, variant in ((dcfr, "dcfr"), (pdcfr, "pdcfr")):
        spec = shared.specification(config.EXPERIMENT_ID, variant)
        args = SimpleNamespace(project=shared.PROJECT, region="us-central1", bucket=shared.BUCKET,
                               service_account=shared.SERVICE_ACCOUNT,
                               repo_ref="a" * 40, run_id="packed-smoke", experiment=spec)
        job = batch.build_job(args, "train")
        group = job["taskGroups"][0]
        assert group["taskCount"] == group["parallelism"] == 3
        assert group["taskSpec"]["computeResource"] == dict(cpuMilli=16000, memoryMib=30000)
        vm = job["allocationPolicy"]["instances"][0]["policy"]
        assert vm["machineType"] == "n2-custom-16-32768" and vm["bootDisk"]["sizeGb"] == 100
        assert spec["skip_efficiency_benchmark"]
        assert "if [[ 1 == 0 ]]; then" in batch.script(args, "smoke")
        assert spec["algorithm_id"] == config.ALGORITHM_ID
        assert spec["default_project"] == config.DEFAULT_PROJECT
        assert spec["default_service_account"] == config.DEFAULT_SERVICE_ACCOUNT
        assert spec["default_bucket"] == config.DEFAULT_BUCKET
        batch.validate(args)
    monkeypatch.setattr(shared, "cloud", lambda *a, **k: SimpleNamespace(
        stdout=json.dumps(dict(location="EUROPE-WEST1", location_type="region"))))
    shared.verify_regions(args)
    monkeypatch.setattr(shared, "cloud", lambda *a, **k: SimpleNamespace(
        stdout=json.dumps(dict(location="US-CENTRAL1", location_type="region"))))
    with pytest.raises(ValueError, match="europe-west1"):
        shared.verify_regions(args)


@pytest.mark.parametrize("number,variant", [(11, "dcfr"), (12, "pdcfr")])
def test_launch_cli_defaults_to_praxis_without_cloud_requests(number, variant):
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    for name in ("PROJECT_ID", "REGION", "BUCKET", "SA_EMAIL"):
        environment.pop(name, None)
    result = subprocess.run(
        [sys.executable, str(root / f"gcp/exp{number}_vr_deep_{variant}_paper_72h_batch.py"),
         "dry-run", "--repo-ref", "a" * 40, "--run-id", "praxis-defaults-check"],
        env=environment, text=True, capture_output=True, check=True)
    jobs = json.loads(result.stdout)
    for job in jobs.values():
        assert job["allocationPolicy"]["serviceAccount"]["email"] == dcfr.DEFAULT_SERVICE_ACCOUNT
        script = job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]
        assert "PROJECT_ID=praxis-citron-391817" in script
        assert "BUCKET=gs://praxis-citron-391817-fhp-vr-deep-results" in script
        assert "clever-overview-399515" not in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)


@pytest.mark.parametrize("action", ["dry-run", "run", "smoke-only", "orchestrate", "aggregate-only"])
@pytest.mark.parametrize("field,value", [
    ("PROJECT_ID", "clever-overview-399515"),
    ("BUCKET", "gs://clever-overview-399515-fhp-vr-deep-results"),
    ("SA_EMAIL", "fhp-vr-deep-runner@clever-overview-399515.iam.gserviceaccount.com"),
    ("REGION", "europe-west1"),
])
def test_stale_launch_environment_is_rejected_before_cloud_calls(action, field, value):
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ, PROJECT_ID=dcfr.DEFAULT_PROJECT, REGION=dcfr.DEFAULT_REGION,
                       BUCKET=dcfr.DEFAULT_BUCKET, SA_EMAIL=dcfr.DEFAULT_SERVICE_ACCOUNT)
    environment[field] = value
    result = subprocess.run(
        [sys.executable, str(root / "gcp/exp11_vr_deep_dcfr_paper_72h_batch.py"), action,
         "--repo-ref", "a" * 40, "--run-id", "praxis-stale-check"],
        env=environment, text=True, capture_output=True)
    assert result.returncode == 2
    assert "Paper replication requires" in result.stderr
