"""Fixed workload, source provenance and deterministic duplicate-deal streams."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

EXPERIMENT = 14
PROTOCOL = "vr14-v1"
DEFAULT_SECONDS = 18000
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCHEDULE = HERE / "schedule.json"
SCHEDULE_SHA = "de1af3eea705066ced9c3f7ffb341b9e50197455517e89669d5702ccda61f91e"
SUITE_SHA = "f0c9d8ed869bd75b6bc8c235f1e2e95baa29eeae5b0892e639874d26fb746921"
SUITE = Path(os.environ.get("EVALUATION_SUITE_ROOT", ROOT.parents[1] / "fhp-evaluation-suite"))
HOURS = (12, 24, 36, 48, 60, 72)
MATCHED = (24, 48, 72)
SEEDS = range(3)
SUMMARIES = {
    "vr8-rich48-20261101-234215": "31d0b46003cd01f3d3a9d418da72bb51e109a80c649a922b9914f8f5e57cfefb",
    "vr13-rich72-20261220-164750": "b635a190041bc6e26bbde5a035a2728301577aacdc3d5ce1f2ca88e1b9f6ce3a",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_json(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"Checksum mismatch: {path}")
    return json.loads(data)


PLAN = checked_json(SCHEDULE, SCHEDULE_SHA)
SCHEDULE_BYTES = SCHEDULE.read_bytes()
POLICIES = PLAN["policies"]
RULES = PLAN["rule_agents"]
BUCKET = PLAN["output_bucket"]
PROJECT = PLAN["project"]


def verify_suite(root=SUITE):
    package = root.resolve() / "fhp_evaluation"
    files = {p.name: sha(p) for p in package.glob("*.py")}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    require(digest == SUITE_SHA, f"Expected FHP suite {PLAN['suite_commit']} at {root}")
    return package


def use_suite():
    package = verify_suite()
    sys.path.insert(0, str(package.parent))
    import fhp_evaluation as suite

    require(Path(suite.__file__).resolve().parent == package, "Wrong FHP suite on sys.path")
    require(list(suite.PUBLISHED_AGENT_NAMES) == RULES, "Unexpected benchmark opponents")


def policy_path(root, row):
    return root / Path(row["uri"]).name


def metadata_files(policies=POLICIES):
    files = {v["manifest_uri"]: v["manifest_sha256"] for v in policies.values()}
    files.update({f"{BUCKET}/{run}/analysis/seed_summary.json": h for run, h in SUMMARIES.items()})
    return {uri.removeprefix(BUCKET + "/"): h for uri, h in files.items()}


def fetch(root, policies=POLICIES):
    """Only average policies, training manifests and the two continuation summaries."""

    def copy(uri, dest, expected):
        if dest.exists():
            require(sha(dest) == expected, f"Existing input mismatch: {dest}")
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        subprocess.run(
            ["gcloud", "storage", "cp", "--project", PROJECT, "--verbosity=error", uri, str(tmp)],
            check=True,
            timeout=180,
        )
        require(sha(tmp) == expected, f"Source checksum mismatch: {uri}")
        tmp.replace(dest)

    for relative, expected in metadata_files(policies).items():
        copy(f"{BUCKET}/{relative}", root / relative, expected)
    for row in policies.values():
        copy(row["uri"], policy_path(root, row), row["sha256"])


def validate_metadata(root, policies=POLICIES):
    files = {
        name: checked_json(root / name, expected)
        for name, expected in metadata_files(policies).items()
    }
    original, resumed = [
        {r["seed"]: r for r in files[f"{run}/analysis/seed_summary.json"]} for run in SUMMARIES
    ]
    for s in SEEDS:
        before, after = original[s], resumed[s]
        link = after["continuation_source"]
        frozen = PLAN["study_c"]["rich_continuation_by_seed"][str(s)]
        require(
            link["run_id"] == policies[f"vr13_48h_s{s}"]["source_run"]
            and link["manifest_sha256"]
            == before["final_training_state_sha256"]
            == frozen["source_48h_manifest_sha256"]
            and link["iteration"] == before["final_outer_iteration"] == frozen["resume_iteration"]
            and link["actual_active_seconds"]
            == before["final_training_elapsed_seconds"]
            == frozen["resume_active_seconds"]
            and link["episode"] == frozen["source_episodes"]
            and link["nodes_touched"]
            == before["final_nodes_touched"]
            == frozen["source_nodes_touched"]
            and before["final_policy_sha256"] == policies[f"vr13_48h_s{s}"]["sha256"]
            and after["final_policy_sha256"] == policies[f"vr13_72h_s{s}"]["sha256"]
            and before["final_training_state_verified"]
            and after["final_training_state_verified"],
            f"Broken Experiment 8 continuation for seed {s}",
        )
    return files


def validate_sources(root, metadata, policies=POLICIES):
    from fhp_vr_deep.game import serialisable_game_definition
    from fhp_vr_deep.rich_ae import provenance
    from vr_deep_cfr.policy_snapshots import load_policy_snapshot_payload

    provenance()
    files = validate_metadata(metadata, policies)
    for label, row in policies.items():
        path = policy_path(root, row)
        m = files[row["manifest_uri"].removeprefix(BUCKET + "/")]
        require(
            path.stat().st_size == row["size_bytes"] and sha(path) == row["sha256"],
            f"Invalid policy file: {label}",
        )
        data = load_policy_snapshot_payload(path)
        cp = data["checkpoint"]
        rich = row["experiment"] == 13
        require(
            not m["is_smoke"]
            and m["experiment_id"] == row["source_experiment"]
            and m["repository_commit"] == row["training_commit"]
            and m.get("driver_commit") == row.get("driver_commit")
            and m["training_config_sha256"] == row["training_config_sha256"]
            and m["game"] == data["game"] == serialisable_game_definition()
            and m["training_config"] == data["authors_parameterisation"]
            and m["algorithm_id"] == data["algorithm_id"] == row["algorithm_id"]
            and m["seed"] == data["seed"] == row["seed"]
            and m.get("feature_encoder") == data.get("feature_encoder")
            and data["input_size"] == (231 if rich else 190)
            and data["policy_network_layers"] == [64 if rich else 128] * 3
            and data["num_actions"] == 3
            and cp["checkpoint_target_seconds"] == row["hours"] * 3600
            and cp["training_elapsed_seconds"] == row["active_seconds"]
            and data["iteration"] == row["iterations"]
            and data["episode"] == row["episodes"]
            and data["nodes_touched"] == row["nodes"],
            f"Inconsistent snapshot identity: {label}",
        )


def stream_seed(key, shard, smoke, namespace=PROTOCOL):
    mode = "smoke" if smoke else "production"
    value = f"{namespace}|{mode}|{key}|{shard}".encode()
    return int(hashlib.sha256(value).hexdigest()[:15], 16)


def tasks(root, smoke, plan=PLAN):
    result = []
    for match in plan["matches"]:
        for k in range(1 if smoke else match["shards"]):
            result.append(
                {
                    "id": f"{match['match_id']}__{k:03d}",
                    "match_id": match["match_id"],
                    "kind": match["kind"],
                    "a": match["policy_a"],
                    "b": match["opponent"],
                    "path": str(root.resolve()),
                    "shard": k,
                    "smoke": smoke,
                    "count": 2 if smoke else plan["pairs_per_shard"],
                    "seed": stream_seed(
                        match["stream_key"], k, smoke, plan.get("protocol", PROTOCOL)
                    ),
                }
            )
    return result
