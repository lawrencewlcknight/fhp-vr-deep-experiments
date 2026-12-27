"""Portable analysis files and figures. Plot only completed production scores."""

import csv
import json
from pathlib import Path

import numpy as np

from .analysis import GROUPS
from .protocol import HOURS, MATCHED, RULES, SEEDS

BLUE, GREEN, RED = "#24609a", "#037569", "#b24a32"


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, allow_nan=False) if isinstance(v, (list, dict)) else v
                    for k, v in row.items()
                }
            )


def heat(ax, data, labels, title, bound):
    matrix = np.array(data, dtype=float)
    im = ax.imshow(matrix, cmap="RdBu", vmin=-bound, vmax=bound)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
    )
    for (i, j), v in np.ndenumerate(matrix):
        if np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:+.1f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(v) > 0.55 * bound else "#1c293a",
            )
    return im


def plot(out, summary, tv):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.savefig(out / name, dpi=165, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for i, (h, color) in enumerate(zip(MATCHED, (BLUE, GREEN, RED))):
        rows = [r for r in summary["rule_scores"] if r["hours"] == h]
        means = np.array([r["mean_mbb"] for r in rows])
        ax.errorbar(
            np.arange(6) + 0.22 * (i - 1),
            means,
            yerr=[r["seed_ci95"][1] - r["mean_mbb"] for r in rows],
            fmt="o",
            capsize=3,
            color=color,
            label=f"{h}h",
        )
    ax.axhline(0, lw=0.8, color="#888888")
    ax.set(
        xticks=range(6),
        xticklabels=[o.replace("_", "\n").title() for o in RULES] + ["Suite"],
        ylabel=f"Experiment {summary.get('group', 11)} net mbb/hand",
        title="Rule benchmark · 95% training-seed intervals",
    )
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    save(fig, "rule_benchmark.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    m = np.full((6, 6), np.nan)
    for r in summary["temporal"]:
        m[HOURS.index(r["hours"]), HOURS.index(r["opponent_hours"])] = r["mean_mbb"]
    heat(left, m, HOURS, "Later policy payoff (mbb/hand)", max(1, np.nanmax(abs(m))))
    left.set(xlabel="Earlier checkpoint (hours)", ylabel="Later checkpoint (hours)")
    adjacent = [r for r in summary["temporal"] if r["hours"] - r["opponent_hours"] == 12]
    right.axhspan(-10, 10, color="#edf2f6", label="±10 mbb/hand")
    right.axhline(0, lw=0.8, color="#888888")
    for j, (kind, color) in enumerate([("seed", GREEN), ("deal", BLUE)]):
        x = np.arange(5) + (j - 0.5) * 0.12
        lo, hi = np.array([r[kind + "_ci95"] for r in adjacent]).T
        right.vlines(x, lo, hi, color=color)
        right.scatter(
            x, [r["mean_mbb"] for r in adjacent], color=color, label=kind.title() + " 95%"
        )
    right.set(
        xticks=range(5),
        xticklabels=[f"{h} vs {h - 12}" for h in HOURS[1:]],
        title="Gains over the preceding 12 hours",
        ylabel="mbb/hand",
        xlabel="Checkpoint hours",
    )
    right.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=9)
    save(fig, "duration.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained", sharey=True)
    for ax, split in zip(axes, ("all", "preflop", "flop")):
        for seed in SEEDS:
            rows = [
                r
                for r in tv
                if r["round"] == split and r["seed"] == seed and r["later"] - r["earlier"] == 12
            ]
            ax.plot(
                [r["later"] for r in rows],
                [r["mean_tv"] for r in rows],
                marker="o",
                color=[BLUE, GREEN, RED][seed],
                label=f"Seed {seed}",
            )
        ax.set(title=split.title(), xticks=HOURS[1:], xlabel="Later checkpoint (hours)")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Mean total variation distance")
    axes[-1].legend()
    fig.suptitle("Change in action probabilities over each 12-hour interval")
    save(fig, "policy_stability.png")

    if "algorithm" in summary:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        bound = max(1, max(abs(r["mean_mbb"]) for r in summary["algorithm"]))
        for ax, h in zip(axes, MATCHED):
            heat(ax, summary["round_robin"][str(h)]["matrix"], GROUPS, f"{h} hours", bound)
            ax.set(xlabel="Opponent", ylabel="Row policy")
        fig.suptitle("Row payoff (mbb/hand) · 11 DCFR+ / 12 PDCFR+ / 13 PDCFR+ rich AE")
        save(fig, "round_robin.png")
    for section, shape, name in (
        ("algorithm", (3, 3), "algorithm_seeds.png"),
        ("temporal", (5, 3), "duration_seeds.png"),
    ):
        if section not in summary:
            continue
        fig, axes = plt.subplots(*shape, figsize=(11, shape[0] * 3.45), layout="constrained")
        bound = max(1, np.max(np.abs([r["matrix"] for r in summary[section]])))
        for ax, row in zip(axes.flat, summary[section], strict=True):
            label = (
                f"{row['hours']}h vs {row['opponent_hours']}h"
                if section == "temporal"
                else f"{row['group_a']} vs {row['group_b']} · {row['hours']}h"
            )
            heat(ax, row["matrix"], SEEDS, label, bound)
        fig.suptitle("Row seed vs column seed · first policy payoff (mbb/hand)")
        save(fig, name)


def bounds(x):
    return f"[{x[0]:+.2f}, {x[1]:+.2f}]"


def markdown(s, tv):
    title = f"# Experiment {s['experiment']}"
    if "group" in s:
        title += f" — Experiment {s['group']} {s['configuration']}"
    if s["smoke"]:
        return f"{title} smoke check\n\nUnscored compatibility check. No strength evidence.\n"
    lines = [
        title if "group" in s else title + " — Frozen FHP policies",
        "",
        (
            f"{s['matchups']} matchups and {s['hands']:,} seat-swapped hands. "
            "Payoffs are net milli-big-blinds per hand (mbb/hand)."
        ),
        "",
        "## Primary comparisons",
        "",
        "| Positive favours the first policy or later time | Mean | Deal 95% | Seed 95% | Deal 99% | Seed 99% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in s["primary"]:
        cis = " | ".join(
            bounds(row[f"{k}_ci{level}"]) for level in (95, 99) for k in ("deal", "seed")
        )
        lines.append(f"| {row['name'].replace('_', ' ')} | {row['mean_mbb']:+.2f} | {cis} |")
    lines.extend(
        [
            "",
            (
                f"{s['intervals']['method']}. Conditional deal "
                "uncertainty and training-seed sensitivity are separate. Only three trajectories "
                "per configuration support seed inference. The bootstrap intervals are exploratory."
            ),
            "",
            "## Late training",
            "",
        ]
    )
    for margin, record in s["late_training"].items():
        lines.append(
            f"- At ±{margin} mbb/hand the assessment is **{record['interpretation'].lower()}**."
        )
    lines.extend(
        [
            "",
            "| Later vs earlier | All seed pairs | Own predecessor | Deal 95% | Seed 95% | Mean policy change |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in s["temporal"]:
        h, old = row["hours"], row["opponent_hours"]
        if h - old != 12:
            continue
        drift = np.mean(
            [
                v["mean_tv"]
                for v in tv
                if v["round"] == "all" and v["later"] == h and v["earlier"] == old
            ]
        )
        lines.append(
            f"| {h}h vs {old}h | {row['mean_mbb']:+.2f} | "
            f"{row['same_trajectory']['mean_mbb']:+.2f} | {bounds(row['deal_ci95'])} | "
            f"{bounds(row['seed_ci95'])} | {drift:.4f} |"
        )
    lines.extend(
        [
            "",
            (
                "Intervals apply to the all-seed mean. Policy change is the mean total "
                "variation distance between legal action distributions on the fixed panel."
            ),
        ]
    )
    lines.extend(
        [
            "",
            (
                "The screen checks both interval types for the rule-suite change and the "
                "72h vs 48h, 60h vs 48h and 72h vs 60h matches. See the policy-stability plot "
                "for behaviour on the sampled panel. Stable payoffs cannot establish Nash convergence."
            ),
            "",
            "## Rule benchmark",
            "",
            "| Opponent | 24h | 48h | 72h |",
            "|---|---:|---:|---:|",
        ]
    )
    for opp in [*RULES, "suite"]:
        scores = [r["mean_mbb"] for r in s["rule_scores"] if r["opponent"] == opp]
        lines.append(
            f"| {opp.replace('_', ' ').title()} | " + " | ".join(f"{x:+.2f}" for x in scores) + " |"
        )
    if "round_robin" not in s:
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            "",
            "## Direct play",
            "",
            (
                "11 is DCFR+, 12 is PDCFR+ and 13 is PDCFR+ with rich features. "
                "Each cell is the row payoff against the column policy. These equal-time comparisons "
                "also differ in training throughput, architecture or learning settings. They cannot "
                "isolate an input feature effect. See training.csv for actual episodes and nodes."
            ),
        ]
    )
    for h, block in s["round_robin"].items():
        lines.extend(["", f"### {h} hours", "", "| Row | 11 | 12 | 13 |", "|---|---:|---:|---:|"])
        for g, values in zip(GROUPS, block["matrix"]):
            lines.append(
                f"| {g} | " + " | ".join("—" if x is None else f"{x:+.2f}" for x in values) + " |"
            )
        if block["point_estimate_cycle"]:
            lines.extend(["", "The point estimates form a cycle. Each policy beats one opponent."])
    return "\n".join(lines) + "\n"


def publish(out: Path, summary, matches, changes, panel, tv):
    out.mkdir(exist_ok=True, parents=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (out / "analysis_summary.md").write_text(markdown(summary, tv))
    write_csv(out / "matchups.csv", matches)
    for key in ("rule_scores", "rule_changes", "algorithm", "temporal", "training"):
        if key in summary:
            write_csv(out / f"{key}.csv", summary[key])
    write_csv(out / "policy_stability.csv", tv)
    with (out / "decision_panel.jsonl").open("w") as stream:
        for r in panel:
            stream.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
    np.savez_compressed(out / "paired_rule_changes.npz", **changes)
    if not summary["smoke"]:
        plot(out, summary, tv)
