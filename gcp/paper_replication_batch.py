"""Shared Batch specification; building/importing it never launches a job."""

import json

from exp1_vr_deep_pdcfr_24h_batch import cloud


def verify_regions(args):
    if args.region != "us-central1":
        raise ValueError("New paper replication jobs use us-central1")
    result = cloud(args, "storage", "buckets", "describe", args.bucket,
                   "--format=json(location,location_type)", capture=True)
    bucket = json.loads(result.stdout)
    if (bucket.get("location", "").lower() != "europe-west1" or
            bucket.get("location_type", "").lower() != "region"):
        raise ValueError("Outputs require a regional europe-west1 bucket")


def specification(number, variant):
    module = f"experiments.fhp.exp{number}_vr_deep_{variant}_paper_72h"
    return dict(
        number=number, module=module,
        algorithm_id=f"paper_fhp_vr_deep_{variant}_plus_ray8_72h",
        batch_script=f"gcp/exp{number}_vr_deep_{variant}_paper_72h_batch.py",
        label=f"fhp-vr-exp{number}-paper72",
        default_region="us-central1",
        default_bucket="gs://clever-overview-399515-fhp-vr-deep-results",
        worker_resources=dict(machine_type="n2-custom-16-32768", cpu_milli=16000,
                              memory_mib=30000, boot_disk_gib=100),
        stage_seconds=dict(train=120 * 3600, controller=144 * 3600),
        extra_requirements="requirements-ray.txt", preflight_hook=verify_regions,
        skip_efficiency_benchmark=True,
        test_files=("tests/test_packed_replay.py", "tests/test_paper_packed_parallel.py",
                    "tests/test_replication_training_state.py", "tests/test_paper_replication_experiments.py"),
    )
