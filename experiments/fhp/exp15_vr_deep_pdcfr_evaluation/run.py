"""Score all Experiment 15 matches in a single resumable job. Analyse cohorts separately."""

import time

from ..exp14_vr_deep_evaluation import run as runner
from ..exp14_vr_deep_evaluation.protocol import require
from . import protocol


def score(task):
    from ..exp14_vr_deep_evaluation import gameplay

    return gameplay.score(task, protocol.POLICIES, protocol.PROTOCOL)


def report(source, output, expected, results, smoke, signature, start):
    from fhp_evaluation.cohort import write_json

    from ..exp14_vr_deep_evaluation import analysis, gameplay
    from ..exp14_vr_deep_evaluation.report import bounds, publish, write_csv

    require(len(expected) == len(results), "Incomplete Experiment 15")
    output.mkdir(parents=True, exist_ok=True)
    matches = []
    cohorts = {}
    lines = ["# Experiment 15 — VR-DeepPDCFR+ training duration", ""]
    if smoke:
        lines.append("Unscored compatibility check. No strength evidence.")
    else:
        lines.extend(
            [
                "Payoffs are in mbb/hand. Positive values favour the later checkpoint.",
                "",
                "| Experiment | Comparison | Mean | Deal 99% | Seed 99% |",
                "|---|---|---:|---:|---:|",
            ]
        )

    for group, plan in protocol.COHORTS.items():
        selected = [i for i, task in enumerate(expected) if task["a"] in plan["policies"]]
        tasks = [expected[i] for i in selected]
        rows = [results[i] for i in selected]
        # The numerical keys in the paired vectors have no cohort dimension.
        # Partition before pooling so both the vectors and the panels stay distinct.
        group_matches, paired, panel = gameplay.collect(tasks, rows, plan)
        summary, changes = analysis.analyse(group_matches, paired, smoke=smoke, plan=plan)
        require(smoke or len(panel) == 9000, "Invalid cohort decision count")
        tv = gameplay.stability(source, panel, group, plan["policies"])
        summary.update(
            scoring_worker_seconds=sum(r["elapsed_seconds"] for r in rows),
            decision_positions=len(panel),
            shards=len(rows),
            signature=signature,
        )
        publish(output / f"vr{group}", summary, group_matches, changes, panel, tv)
        matches.extend(dict(group=group, **r) for r in group_matches)
        cohorts[str(group)] = {
            key: summary[key]
            for key in (
                "configuration",
                "matchups",
                "hands",
                "duplicate_pairs",
                "pairs_by_kind",
                "shards",
                "decision_positions",
                "primary",
                "late_training",
            )
        }
        if not smoke:
            for row in summary["primary"]:
                lines.append(
                    f"| {group} | {row['name'].replace('_', ' ')} | {row['mean_mbb']:+.2f} "
                    f"| {bounds(row['deal_ci99'])} | {bounds(row['seed_ci99'])} |"
                )

    lines.append("")
    for group, label in protocol.GROUPS.items():
        lines.append(f"- [Experiment {group} · {label}](vr{group}/analysis_summary.md)")
    combined = {
        "experiment": protocol.EXPERIMENT,
        "signature": signature,
        "smoke": smoke,
        "strength_evidence": not smoke,
        "exact_exploitability": False,
        "units": "mbb/hand",
        "cohorts": cohorts,
        "intervals": protocol.INTERVALS,
        "pairs_by_kind": {
            kind: sum(c["pairs_by_kind"][kind] for c in cohorts.values())
            for kind in protocol.PLAN["pairs_by_kind"]
        },
        "scoring_worker_seconds": sum(r["elapsed_seconds"] for r in results),
        "invocation_seconds": time.monotonic() - start,
        **{
            key: sum(c[key] for c in cohorts.values())
            for key in ("hands", "matchups", "duplicate_pairs", "decision_positions", "shards")
        },
    }
    require(combined["shards"] == len(results), "Unassigned or duplicated shard")
    require(combined["matchups"] == len(protocol.MATCHES), "Missing matchup")
    write_csv(output / "matchups.csv", matches)
    write_json(output / "summary.json", combined)
    (output / "analysis_summary.md").write_text("\n".join(lines) + "\n")
    return combined


def main():
    runner.main(spec=protocol, scorer=score, report=report)


if __name__ == "__main__":
    main()
