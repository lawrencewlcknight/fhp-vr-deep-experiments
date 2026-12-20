#!/usr/bin/env python3
"""Resume the three frozen Experiment 8 states to 72 cumulative active hours."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from exp1_vr_deep_pdcfr_24h_batch import main as batch_main
from paper_replication_batch import BUCKET, PROJECT, SERVICE_ACCOUNT, validate_destination, verify_regions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.fhp.exp13_vr_deep_rich_ae_72h import source  # noqa: E402

PACKAGE = "experiments/fhp/exp13_vr_deep_rich_ae_72h"
MODULE = PACKAGE.replace("/", ".")
ALGORITHM_ID = "rich_ae_vr_deep_pdcfr_plus_72h"
OVERLAY_TESTS = (
    "tests/test_exp13_vr_deep_rich_ae_72h.py",
    "tests/test_exp13_packed_replay.py",
    "tests/test_exp13_memory.py",
)


def prepare_local(directory):
    """Create a separate source checkout; never change the user's working tree."""
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(f"Use a new learner directory: {directory}")
    driver_commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    # Cloud checks out the driver with --filter=blob:none. A shared local clone
    # does not inherit that checkout's promisor remote, so materialize every
    # historical source blob before the learner borrows its object database.
    # Archive reads the pinned tree without modifying the driver working tree.
    subprocess.run(["git", "-C", str(ROOT), "archive", source.SOURCE_COMMIT],
                   stdout=subprocess.DEVNULL, check=True)
    subprocess.run(["git", "clone", "--shared", "--no-checkout", str(ROOT), str(directory)], check=True)
    subprocess.run(["git", "-C", str(directory), "checkout", "--detach", source.SOURCE_COMMIT], check=True)
    shutil.copytree(ROOT / PACKAGE, directory / PACKAGE,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for path in OVERLAY_TESTS:
        shutil.copy2(ROOT / path, directory / path)
    # Only the new package and its tests are overlaid. Every historical tracked
    # learner, encoder, state reader and dependency file remains byte-identical.
    subprocess.run(["git", "-C", str(directory), "diff", "--exit-code", source.SOURCE_COMMIT, "--"], check=True)
    record = dict(learner_commit=source.SOURCE_COMMIT, driver_commit=driver_commit,
                  driver_worktree_dirty=bool(subprocess.check_output(
                      ["git", "-C", str(ROOT), "status", "--porcelain", "--", PACKAGE,
                       "gcp/exp13_vr_deep_rich_ae_72h_batch.py",
                       "gcp/exp1_vr_deep_pdcfr_24h_batch.py",
                       *OVERLAY_TESTS], text=True).strip()))
    (directory / ".exp13-driver.json").write_text(json.dumps(record, indent=2) + "\n")
    return dict(directory=str(directory), **record)


def preflight(args):
    verify_regions(args)
    # A source revision without the continuation adapter cannot run this job.
    for path in (PACKAGE + "/train.py", PACKAGE + "/source_contract.json",
                 PACKAGE + "/packed_replay.py", PACKAGE + "/packed_state.py",
                 PACKAGE + "/packed_parallel.py",
                 "gcp/exp13_vr_deep_rich_ae_72h_batch.py",
                 *OVERLAY_TESTS):
        subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{args.repo_ref}:{path}"], check=True)
    source.preflight_source(project=args.project)


CHECKOUT_SETUP = """
export EXP13_DRIVER_COMMIT="$(git -C "$WORK/repository" rev-parse HEAD)"
python3 "$WORK/repository/gcp/exp13_vr_deep_rich_ae_72h_batch.py" prepare-local --directory "$WORK/learner"
cd "$WORK/learner"
"""

BOOTSTRAP_SETUP = f"""
export EXP13_MEMORY_REPORT="$OUT/packing_memory_gate.json"
python -m {MODULE}.source runtime
"""

WORKER_SETUP = f"""
SOURCE_TASK="task_$(printf '%03d' "$INDEX")_rich_ae_vr_deep_pdcfr_plus_48h_seed_$INDEX"
gcloud storage rsync --recursive {source.SOURCE_URI}/workers/"$SOURCE_TASK"/training_state "$WORK/resume-state"
"""

EXPERIMENT = dict(
    number=13, module=MODULE, algorithm_id=ALGORITHM_ID,
    batch_script="gcp/exp13_vr_deep_rich_ae_72h_batch.py", label="fhp-vr-exp13-rich72",
    default_project=PROJECT, default_service_account=SERVICE_ACCOUNT,
    default_region="us-central1", default_bucket=BUCKET,
    validation_hook=validate_destination, preflight_hook=preflight,
    worker_resources=dict(machine_type="n2-custom-16-16384", cpu_milli=16000,
                          memory_mib=15360, boot_disk_gib=200),
    stage_seconds=dict(train=72 * 3600, controller=96 * 3600),
    extra_requirements="requirements-ray.txt", skip_efficiency_benchmark=True,
    runtime_manifest=(source.SOURCE_RUN_ID + "/workers/"
                      "task_000_rich_ae_vr_deep_pdcfr_plus_48h_seed_0/training_state/manifest.json"),
    checkout_setup=CHECKOUT_SETUP, bootstrap_setup=BOOTSTRAP_SETUP,
    worker_setup=WORKER_SETUP, worker_arguments='--resume-from "$WORK/resume-state"',
    smoke_test_environment=dict(FHP_RUN_RAY_TESTS="1", FHP_RUN_MEMORY_TESTS="1"),
    test_files=(*OVERLAY_TESTS, "tests/test_exp8_rich_ae.py", "tests/test_exp6_vr_deep_ray8_48h.py"),
)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "prepare-local":
        parser = argparse.ArgumentParser(description="Prepare the immutable Experiment 8 learner")
        parser.add_argument("action", choices=("prepare-local",))
        parser.add_argument("--directory", required=True)
        args = parser.parse_args()
        print(json.dumps(prepare_local(args.directory), indent=2))
    else:
        batch_main(experiment=EXPERIMENT)


if __name__ == "__main__":
    main()
