"""Prespecified comparisons. Deals and repeated training trajectories are different units."""

from itertools import combinations

import numpy as np
from scipy.stats import norm, t

from .protocol import HOURS, MATCHED, PLAN, RULES, SEEDS, require

PRIMARY = PLAN["primary_contrasts"]
DRAW_COUNT = PLAN["intervals"]["bootstrap_draws"]
GROUPS = (11, 12, 13)


def interval(mean, se, critical):
    return [float(mean - critical * se), float(mean + critical * se)]


def estimate(name, mean, se, *, seeds=None, draws=None, sensitivity=None):
    """Deal SE conditions on all trained networks. Seed intervals omit deal uncertainty."""
    result = {
        "name": name,
        "primary": name in PRIMARY,
        "mean_mbb": float(mean),
        "deal_se": float(se),
    }
    if seeds is not None:
        result.update(seed_means=seeds.tolist(), seed_se=float(seeds.std(ddof=1) / np.sqrt(3)))
    for level in [95, 99] if result["primary"] else [95]:
        q = (1 + level / 100) / 2
        result[f"deal_ci{level}"] = interval(mean, se, norm.ppf(q))
        if seeds is not None:
            bounds = interval(mean, result["seed_se"], t.ppf(q, df=2))
        else:
            bounds = np.quantile(draws, [1 - q, q]).tolist()
        result[f"seed_ci{level}"] = bounds
        if sensitivity is not None:
            result[f"shared_seed_ci{level}"] = np.quantile(sensitivity, [1 - q, q]).tolist()
    return result


def rule_scores(paired):
    """Take differences *before* estimating deal dispersion for the common rule streams."""
    levels, changes, raw_changes = [], [], {}
    for h in MATCHED:
        for earlier in (None, *(j for j in MATCHED if j < h)):
            cells = {}
            for s in SEEDS:
                for opponent in RULES:
                    v = paired[h, s, opponent]
                    if earlier is not None:
                        old = paired[earlier, s, opponent]
                        require(old.shape == v.shape, "Unpaired duplicate deals")
                        v = v - old
                        raw_changes[f"{h}h_minus_{earlier}h_s{s}_{opponent}"] = v
                    cells[s, opponent] = (v.mean(), v.var(ddof=1) / len(v))
            for opponent in [*RULES, "suite"]:
                agents = RULES if opponent == "suite" else [opponent]
                seeds = np.array([np.mean([cells[s, o][0] for o in agents]) for s in SEEDS])
                se = np.sqrt(sum(cells[s, o][1] for s in SEEDS for o in agents)) / (3 * len(agents))
                name = f"rule_{opponent}_{h}h"
                if earlier is not None:
                    name += f"_minus_{earlier}h"
                row = estimate(name, seeds.mean(), se, seeds=seeds)
                row.update(hours=h, earlier=earlier, opponent=opponent)
                (levels if earlier is None else changes).append(row)
    return levels, changes, raw_changes


def bootstrap_weights():
    # One set of weights per training cohort, reused across times and opponents.
    rng = np.random.default_rng(140072)
    return {g: rng.multinomial(3, [1 / 3] * 3, size=DRAW_COUNT) / 3 for g in GROUPS}


def matrix_score(index, left, right, weights):
    a, h = left
    b, old = right
    temporal = a == b
    name = f"temporal_{h}h_vs_{old}h" if temporal else f"algorithm_{a}_vs_{b}_at_{h}h"
    rows = [index[f"vr{a}_{h}h_s{i}", f"vr{b}_{old}h_s{j}"] for i in SEEDS for j in SEEDS]
    means = np.array([r["mean_mbb"] for r in rows]).reshape(3, 3)
    errors = np.array([r["deal_se"] for r in rows]).reshape(3, 3)
    w = weights[a]
    draws = np.einsum("di,ij,dj->d", w, means, weights[b])
    matched = None if temporal else np.einsum("di,ij,dj->d", w, means, w)
    row = estimate(name, means.mean(), np.linalg.norm(errors) / 9, draws=draws, sensitivity=matched)
    row.update(
        group_a=a,
        group_b=b,
        hours=h,
        opponent_hours=old,
        matrix=means.tolist(),
        seat0_mbb=float(np.mean([r["seat0_mbb"] for r in rows])),
        seat1_mbb=float(np.mean([r["seat1_mbb"] for r in rows])),
    )
    if temporal:
        diag = means.diagonal()
        row["same_trajectory"] = estimate(
            name + "_diagonal", diag.mean(), np.linalg.norm(errors.diagonal()) / 3, draws=w @ diag
        )
        row["other_trajectories_mean_mbb"] = float(means[~np.eye(3, dtype=bool)].mean())
    return row


def round_robin(rows):
    out = {}
    for h in MATCHED:
        table = [[None for _ in GROUPS] for _ in GROUPS]
        for row in rows:
            if row["hours"] == h:
                i, j = GROUPS.index(row["group_a"]), GROUPS.index(row["group_b"])
                table[i][j], table[j][i] = row["mean_mbb"], -row["mean_mbb"]
        edges = [table[0][1], table[1][2], table[2][0]]
        out[str(h)] = {
            "order": list(GROUPS),
            "matrix": table,
            "point_estimate_cycle": bool(min(edges) > 0 or max(edges) < 0),
        }
    return out


def assess_late(rows):
    """Screen the joint evidence, never infer equivalence from failure to reject zero."""
    names = [
        "rule_suite_72h_minus_48h",
        "temporal_72h_vs_48h",
        "temporal_60h_vs_48h",
        "temporal_72h_vs_60h",
    ]

    def limits(name):
        r = rows[name]
        level = 99 if r["primary"] else 95
        intervals = [r[f"{kind}_ci{level}"] for kind in ("deal", "seed")]
        return [min(x[0] for x in intervals), max(x[1] for x in intervals)]

    bounds = {name: limits(name) for name in names}
    out = {}
    for margin in (10, 5):
        fits = {k: lo >= -margin and hi <= margin for k, (lo, hi) in bounds.items()}
        if all(fits.values()):
            verdict = "Practical plateau on the measured payoffs"
        elif all(bounds[k][0] > margin for k in names[:2]):
            verdict = "Continued improvement beyond the margin"
        elif all(bounds[k][0] > 0 for k in names[:2]):
            verdict = "Positive gains, practical magnitude uncertain"
        elif all(bounds[k][1] < 0 for k in names[:2]):
            verdict = "Decline against both the predecessor and the benchmark"
        else:
            verdict = "Mixed or inconclusive"
        out[str(margin)] = {"inside": fits, "interpretation": verdict}
    return out


def analyse(matches, paired, *, smoke, plan=PLAN):
    group = plan.get("group", 11)
    levels, changes, raw_changes = rule_scores(paired)
    index = {(r["policy_a"], r["opponent"]): r for r in matches}
    require(len(matches) == len(index) == len(plan["matches"]), "Duplicate or incomplete matchups")
    w = bootstrap_weights()
    temporal = [
        matrix_score(index, (group, h), (group, earlier), w)
        for earlier, h in combinations(HOURS, 2)
    ]
    algorithms = []
    if "algorithm" in plan["pairs_by_kind"]:
        algorithms = [
            matrix_score(index, (a, h), (b, h), w)
            for h in MATCHED
            for a, b in combinations(GROUPS, 2)
        ]
    rows = {r["name"]: r for r in changes + temporal + algorithms}
    totals = {
        kind: sum(r["pairs"] for r in matches if r["kind"] == kind)
        for kind in plan["pairs_by_kind"]
    }
    require(smoke or totals == plan["pairs_by_kind"], "Unexpected production budget")
    summary = {
        "experiment": plan.get("experiment", 14),
        "smoke": smoke,
        "strength_evidence": not smoke,
        "exact_exploitability": False,
        "units": "mbb/hand",
        "matchups": len(matches),
        "pairs_by_kind": totals,
        "duplicate_pairs": sum(totals.values()),
        "hands": 2 * sum(totals.values()),
        "bootstrap_draws": DRAW_COUNT,
        "rule_scores": levels,
        "rule_changes": changes,
        "temporal": temporal,
        "primary": [rows[k] for k in plan["primary_contrasts"]],
        "late_training": {} if smoke else assess_late(rows),
        "intervals": plan["intervals"],
        "training": [
            {
                "policy": key,
                "group": v["experiment"],
                "seed": v["seed"],
                "hours": v["hours"],
                "active_seconds": v["active_seconds"],
                "episodes": v["episodes"],
                "nodes": v["nodes"],
                "iterations": v["iterations"],
                "source_run": v["source_run"],
            }
            for key, v in plan["policies"].items()
        ],
    }
    if algorithms:
        summary.update(algorithm=algorithms, round_robin=round_robin(algorithms))
    else:
        summary.update(group=group, configuration=plan["configuration"])
    return summary, raw_changes
