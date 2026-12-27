"""Apply the pinned Experiment 14 A/B design separately to each PDCFR+ cohort."""

import hashlib
import json
from pathlib import Path

from ..exp14_vr_deep_evaluation import protocol as base

HERE = Path(__file__).resolve().parent
EXPERIMENT = 15
PROTOCOL = "vr15-v1"
DEFAULT_SECONDS = 9 * 3600
GROUPS = {12: "VR-DeepPDCFR+ (raw)", 13: "VR-DeepPDCFR+ (rich AE)"}
INVENTORY = HERE / "policies.json"
INVENTORY_SHA = "f58aec07435148c304d693aad1577c797856305b49e36f0b62374b63eb07c308"
POLICIES = base.checked_json(INVENTORY, INVENTORY_SHA)
PRIMARY = ["rule_suite_72h_minus_48h", "temporal_72h_vs_48h"]
INTERVALS = {
    **base.PLAN["intervals"],
    "method": "Conservative 99% intervals across four primary contrasts (two per cohort)",
}


def cohort_plan(group):
    """Keep the exact pairing, budgets and ordering from Studies A and B."""
    prefix = f"vr{group}_"
    policies = {key: row for key, row in POLICIES.items() if row["experiment"] == group}
    base.require(len(policies) == 18, "Expected six checkpoints per training trajectory")
    for h in base.HOURS:
        for s in base.SEEDS:
            label = f"{prefix}{h}h_s{s}"
            row = policies[label]
            source = 8 if group == 13 and h <= 48 else group
            base.require(
                (row["source_experiment"], row["hours"], row["seed"]) == (source, h, s)
                and (h not in base.MATCHED or row == base.POLICIES[label]),
                f"Unexpected policy lineage for {label}",
            )

    matches = []
    for ref in base.PLAN["matches"]:
        kind = ref["kind"]
        if kind not in ("rule", "temporal"):
            continue
        left = ref["policy_a"].replace("vr11_", prefix)
        right = ref["opponent"].replace("vr11_", prefix)
        name = f"{kind}__{left}__{right}"
        # Pair deals across benchmark hours, never across different configurations.
        key = prefix + ref["stream_key"] if kind == "rule" else name
        matches.append(dict(ref, match_id=name, policy_a=left, opponent=right, stream_key=key))
    return {
        "experiment": EXPERIMENT,
        "protocol": PROTOCOL,
        "group": group,
        "configuration": GROUPS[group],
        "policies": policies,
        "matches": matches,
        "primary_contrasts": PRIMARY,
        "intervals": INTERVALS,
        "pairs_by_kind": {k: base.PLAN["pairs_by_kind"][k] for k in ("rule", "temporal")},
        "pairs_per_shard": base.PLAN["pairs_per_shard"],
    }


COHORTS = {g: cohort_plan(g) for g in GROUPS}
MATCHES = [m for cohort in COHORTS.values() for m in cohort["matches"]]
PAIRS = sum(m["duplicate_pairs"] for m in MATCHES)
PLAN = {
    "experiment": EXPERIMENT,
    "study": "FHP VR-Deep Experiment 15",
    "protocol": PROTOCOL,
    "reference_schedule_sha256": base.SCHEDULE_SHA,
    "inventory_sha256": INVENTORY_SHA,
    "cohorts": GROUPS,
    **{
        k: base.PLAN[k]
        for k in (
            "project",
            "region",
            "output_bucket",
            "output_bucket_region",
            "suite_commit",
            "rule_agents",
            "metric",
            "proposed_practical_margin_mbb_per_hand",
            "pairs_per_shard",
        )
    },
    "rich_continuation_by_seed": base.PLAN["study_c"]["rich_continuation_by_seed"],
    "stream_protocol": base.PLAN["stream_protocol"].replace(base.PROTOCOL, PROTOCOL),
    "primary_contrasts_by_cohort": {g: PRIMARY for g in GROUPS},
    "intervals": INTERVALS,
    "policies": POLICIES,
    "matches": MATCHES,
    "pairs_by_kind": {
        k: sum(c["pairs_by_kind"][k] for c in COHORTS.values()) for k in ("rule", "temporal")
    },
    "scored_duplicate_pairs": PAIRS,
    "scored_hands": 2 * PAIRS,
    "shards": sum(m["shards"] for m in MATCHES),
}
SCHEDULE_BYTES = (json.dumps(PLAN, sort_keys=True, indent=2) + "\n").encode()
SCHEDULE_SHA = hashlib.sha256(SCHEDULE_BYTES).hexdigest()


def tasks(root, smoke):
    return base.tasks(root, smoke, PLAN)
