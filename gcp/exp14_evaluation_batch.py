#!/usr/bin/env python3
"""Package a pinned FHP evaluation, submit one Batch task or recover its original job."""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.fhp.exp14_vr_deep_evaluation import protocol as spec
from experiments.fhp.exp14_vr_deep_evaluation.run import native_files

PROJECT, REGION, BUCKET = spec.PROJECT, spec.PLAN["region"], spec.BUCKET
SA = f"fhp-vr-deep-runner@{PROJECT}.iam.gserviceaccount.com"


def cloud(*command, absent_ok=False):
    process = subprocess.run(
        ["gcloud", *command, "--project", PROJECT],
        text=True,
        capture_output=True,
        timeout=900,
        check=False,
    )
    if process.returncode:
        if absent_ok and "matched no objects" in (process.stderr + process.stdout).lower():
            return ""
        raise RuntimeError(process.stderr or process.stdout)
    return process.stdout


def bundle(destination):
    package = spec.verify_suite()
    files = native_files()
    files.update({"fhp_evaluation/" + f.name: f for f in package.glob("*.py")})
    with (
        destination.open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz,
        tarfile.open(mode="w", fileobj=gz) as tar,
    ):
        for name, path in sorted(files.items()):
            spec.require(not path.is_symlink(), f"Unexpected symlink {path}")
            data = path.read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return spec.sha(destination)


def build_job(run_id, checksum, smoke):
    env = {
        "VR14_WORK": f"/workspace/{run_id}",
        "VR14_DEST": f"{BUCKET}/{run_id}",
        "VR14_SHA256": checksum,
        "VR14_SMOKE": str(int(smoke)),
        "VR14_RESUME": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONFAULTHANDLER": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    worker = (ROOT / "gcp/vr_exp14_worker.sh").read_text()
    finalize = (ROOT / "gcp/vr_exp14_finalize.sh").read_text()
    cap = 3600 if smoke else 21600
    task = {
        "computeResource": {"cpuMilli": 16000, "memoryMib": 15360},
        "maxRetryCount": 0,
        "maxRunDuration": f"{cap}s",
        "environment": {"variables": env},
        "runnables": [
            {"script": {"text": worker}, "timeout": f"{cap - 1200}s"},
            {"script": {"text": finalize}, "timeout": "1100s", "alwaysRun": True},
        ],
    }
    policy = {
        "machineType": "n2-custom-16-16384",
        "provisioningModel": "STANDARD",
        "bootDisk": {"sizeGb": 50, "type": "pd-balanced"},
    }
    return {
        "taskGroups": [{"taskCount": 1, "parallelism": 1, "taskSpec": task}],
        "allocationPolicy": {"instances": [{"policy": policy}], "serviceAccount": {"email": SA}},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {
            "workload": "vr-exp14",
            "run_id": run_id,
            "stage": "smoke" if smoke else "evaluation",
        },
    }


def preflight():
    info = json.loads(cloud("storage", "buckets", "describe", BUCKET, "--format=json"))
    spec.require(
        info["location"].lower() == "europe-west1"
        and info.get("location_type", info.get("locationType", "")).lower() == "region",
        "Expected a regional europe-west1 bucket",
    )
    account = json.loads(cloud("iam", "service-accounts", "describe", SA, "--format=json"))
    spec.require(account["email"] == SA and not account.get("disabled"), "Runner unavailable")
    listing = cloud(
        "storage",
        "ls",
        "--long",
        *[r["uri"] for r in spec.POLICIES.values()],
        *[BUCKET + "/" + path for path in spec.metadata_files()],
    )
    sizes = {
        line.split()[-1]: int(line.split()[0])
        for line in listing.splitlines()
        if line.strip() and line.split()[0].isdigit() and "gs://" in line
    }
    for row in spec.POLICIES.values():
        spec.require(sizes.get(row["uri"]) == row["size_bytes"], f"Missing policy {row['uri']}")
    for path in spec.metadata_files():
        spec.require(sizes.get(BUCKET + "/" + path, 0) > 0, f"Missing source metadata {path}")
    print("Checked runner, regional bucket and 50 source objects. VM checks all hashes.")


def fingerprint(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


def restore(destination, job_name):
    request = json.loads(cloud("storage", "cat", destination + "/inputs/request.json"))
    job = json.loads(cloud("storage", "cat", destination + "/inputs/job.json"))
    env = job["taskGroups"][0]["taskSpec"]["environment"]["variables"]
    spec.require(
        request["job_sha256"] == fingerprint(job)
        and env["VR14_SMOKE"] == "0"
        and request["schedule"] == spec.SCHEDULE_SHA
        and env["VR14_DEST"] == destination
        and job["allocationPolicy"]["serviceAccount"]["email"] == SA
        and request["bundle_sha256"] == env["VR14_SHA256"],
        "Incompatible recovery job",
    )
    spec.require(
        not cloud("storage", "ls", destination + "/analysis/SUCCESS.json", absent_ok=True),
        "Production already complete",
    )
    env.update(VR14_RESUME="1", VR14_WORK="/workspace/" + job_name)
    return job


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["dry-run", "preflight", "run", "smoke-only", "status", "resume"]
    )
    parser.add_argument("--run-id", default=os.getenv("RUN_ID"))
    args = parser.parse_args(argv)
    for key, value in (
        ("PROJECT_ID", PROJECT),
        ("REGION", REGION),
        ("BUCKET", BUCKET),
        ("SA_EMAIL", SA),
    ):
        if os.environ.get(key, value).rstrip("/") != value:
            parser.error(f"Experiment 14 requires {key}={value}")
    run_id = args.run_id
    if args.action in ("preflight", "dry-run") and not run_id:
        run_id = "vr14-eval-preview"
    if not re.fullmatch("vr14-[a-z0-9][a-z0-9-]{0,39}[a-z0-9]", run_id or ""):
        parser.error("Use --run-id vr14-eval-YYYYMMDD-HHMMSS")
    destination = f"{BUCKET}/{run_id}"
    name = run_id
    if args.action != "dry-run":
        jobs = json.loads(
            cloud(
                "batch",
                "jobs",
                "list",
                "--location",
                REGION,
                "--filter",
                f"labels.run_id={run_id}",
                "--format=json",
            )
        )
        if args.action == "status":
            print(json.dumps([(j["name"], j["status"]["state"]) for j in jobs], indent=2))
            return
        preflight()
        if args.action == "preflight":
            return
        if args.action == "resume":
            spec.require(
                all(j["status"]["state"] in ("FAILED", "SUCCEEDED") for j in jobs),
                "An active Batch job owns this run",
            )
            name += "-r" + datetime.now(UTC).strftime("%m%d%H%M%S")
        else:
            spec.require(
                not jobs and not cloud("storage", "ls", destination + "/**", absent_ok=True),
                "Run ID already used. Choose a new ID or resume the original job.",
            )

    with tempfile.TemporaryDirectory(prefix="vr14-") as temporary:
        folder = Path(temporary)
        if args.action == "resume":
            job = restore(destination, name)
        else:
            checksum = bundle(folder / "source.tar.gz")
            job = build_job(run_id, checksum, args.action == "smoke-only")
            request = {
                "schedule": spec.SCHEDULE_SHA,
                "job_sha256": fingerprint(job),
                "bundle_sha256": checksum,
                "suite_commit": spec.PLAN["suite_commit"],
                "experiment": 14,
                "region": REGION,
                "project": PROJECT,
            }
            (folder / "request.json").write_text(json.dumps(request, indent=2))
        (folder / "job.json").write_text(json.dumps(job, indent=2))
        if args.action == "dry-run":
            print(
                json.dumps(
                    {
                        "request": request,
                        "job": job,
                        "matches": len(spec.PLAN["matches"]),
                        "hands": spec.PLAN["scored_hands"],
                    },
                    indent=2,
                )
            )
            return
        if args.action != "resume":
            for item in ("source.tar.gz", "job.json", "request.json"):
                cloud(
                    "storage",
                    "cp",
                    "--if-generation-match=0",
                    str(folder / item),
                    f"{destination}/inputs/{item}",
                )
        print(
            cloud(
                "batch",
                "jobs",
                "submit",
                name,
                "--location",
                REGION,
                "--config",
                str(folder / "job.json"),
            )
        )
        print(f"Submitted {name}. Results in {destination}/")


if __name__ == "__main__":
    main()
