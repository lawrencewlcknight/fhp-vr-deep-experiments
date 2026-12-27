"""Score frozen policies with the suite's split chance/action streams and duplicate hands."""

from __future__ import annotations

import heapq
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .protocol import HOURS, PLAN, POLICIES, PROTOCOL, SEEDS, policy_path, require, stream_seed

LOADER = "fhp_vr_deep.evaluation_adapter:load_policy_for_evaluation"
PANEL_SIZE = 100


def load(root, label, policies=POLICIES):
    from fhp_evaluation.cohort import load_policy

    row = policies[label]
    return load_policy(LOADER, str(policy_path(Path(root), row)), row["sha256"])


class Observe:
    """Independent priority samples, mergeable across shards without bias toward short hands."""

    def __init__(self, policy, task, namespace=PROTOCOL):
        self.policy = policy
        self.rng = np.random.default_rng(
            stream_seed("panel_" + task["match_id"], task["shard"], task["smoke"], namespace)
        )
        self.sample = [[], []]
        self.index = 0

    def action_probabilities(self, state, player):
        heap = self.sample[player]
        priority = float(self.rng.random())
        self.index += 1
        if len(heap) < PANEL_SIZE or priority > heap[0][0]:
            # Read the public board from OpenSpiel even for a rich-feature policy.
            x = np.asarray(state.information_state_tensor(player), dtype=np.uint8)
            row = {
                "priority": priority,
                "seat": player,
                "deal": self.deal,
                "decision": self.index,
                "information": state.information_state_string(player),
                "round": "flop" if x[54:106].any() else "preflop",
                "legal": state.legal_actions(player),
            }
            encoder = getattr(self.policy, "feature_encoder", None)
            if encoder is None:
                row["bits"] = np.packbits(x, bitorder="little").tobytes().hex()
            else:
                # Rich observations contain fractional values. Preserve the network's
                # exact float32 input for all checkpoints that replay this position.
                values = np.asarray(encoder.information_state(state, player), dtype="<f4")
                row["features_f32le"] = values.tobytes().hex()
            heapq.heappush(heap, (priority, self.index, row))
            if len(heap) > PANEL_SIZE:
                heapq.heappop(heap)
        return self.policy.action_probabilities(state, player)


def score(task, policies=POLICIES, namespace=PROTOCOL):
    from fhp_evaluation.cohort import portable
    from fhp_evaluation.duplicate import play_hand
    from fhp_evaluation.game import MILLI_BIG_BLINDS_PER_CHIP
    from fhp_evaluation.rule_agents import published_rule_agents

    start = time.monotonic()
    game, a = load(task["path"], task["a"], policies)
    rule = task["kind"] == "rule"
    if rule:
        a = Observe(a, task, namespace)
        b = published_rule_agents(game)[task["b"]]
    else:
        _, b = load(task["path"], task["b"], policies)
    # Match cohort.duplicate_samples, retaining seats and the rule-pair alignment.
    n = task["count"]
    rng = np.random.default_rng(task["seed"])
    chance = rng.integers(0, 2**63 - 1, size=n, dtype=np.int64)
    action = rng.integers(0, 2**63 - 1, size=n, dtype=np.int64)
    seats = np.empty((n, 2))
    for i, (c, s) in enumerate(zip(chance, action)):
        if rule:
            a.deal = i
        seats[i, 0] = play_hand(game, (a, b), chance_seed=int(c), action_seed=int(s))[0]
        seats[i, 1] = play_hand(game, (b, a), chance_seed=int(c), action_seed=int(s))[1]
    seats *= MILLI_BIG_BLINDS_PER_CHIP
    values = seats.mean(axis=1)
    return {
        "task": portable(task),
        "seat_sum": seats.sum(axis=0).tolist(),
        "total": float(values.sum()),
        "squares": float(values @ values),
        "paired": values.tolist() if rule else [],
        "sample": [r for heap in a.sample for _, _, r in heap] if rule else [],
        "elapsed_seconds": time.monotonic() - start,
    }


def collect(tasks, results, plan=PLAN):
    """Pool sums, never shard means. Preserve rule vectors in deal order for paired tests."""
    from fhp_evaluation.cohort import portable

    require(len(results) == len(tasks), "Incomplete results")
    groups = defaultdict(list)
    for task, row in zip(tasks, results, strict=True):
        require(portable(task) == row["task"], "Wrong, duplicate or out-of-order shard")
        require(
            math.isclose(sum(row["seat_sum"]) / 2, row["total"])
            and math.isfinite(row["squares"])
            and row["squares"] >= row["total"] ** 2 / task["count"],
            "Bad moments",
        )
        if task["kind"] == "rule":
            v = np.asarray(row["paired"])
            require(
                len(v) == task["count"] and v.sum() == row["total"] and v @ v == row["squares"],
                "Invalid rule samples",
            )
        groups[task["match_id"]].append(row)

    matches, paired, panel = [], {}, []
    smoke = tasks[0]["smoke"]
    policies = plan["policies"]
    for spec in plan["matches"]:
        group = groups[spec["match_id"]]
        require(
            [r["task"]["shard"] for r in group] == list(range(1 if smoke else spec["shards"])),
            "Missing or duplicate shard",
        )
        t = group[0]["task"]
        a, b = policies[t["a"]], policies.get(t["b"])
        n = sum(r["task"]["count"] for r in group)
        require(n == (2 if smoke else spec["duplicate_pairs"]), "Unfinished matchup")
        total = sum(r["total"] for r in group)
        ss = sum(r["squares"] for r in group) - total**2 / n
        se = math.sqrt(max(0, ss) / (n - 1) / n)
        seat = np.sum([r["seat_sum"] for r in group], axis=0) / n
        matches.append(
            {
                "match_id": t["match_id"],
                "kind": t["kind"],
                "policy_a": t["a"],
                "opponent": t["b"],
                "seed": a["seed"],
                "hours": a["hours"],
                "opponent_seed": b["seed"] if b else None,
                "opponent_hours": b["hours"] if b else None,
                "pairs": n,
                "hands": 2 * n,
                "seat0_mbb": float(seat[0]),
                "seat1_mbb": float(seat[1]),
                "mean_mbb": total / n,
                "mean_chips": total / n / 10,
                "deal_se": se,
                "deal_low95": total / n - 1.96 * se,
                "deal_high95": total / n + 1.96 * se,
            }
        )
        if b is None:
            paired[a["hours"], a["seed"], t["b"]] = np.concatenate([r["paired"] for r in group])
            for seat_id in range(2):
                candidates = [
                    dict(item, shard=r["task"]["shard"], match_id=t["match_id"])
                    for r in group
                    for item in r["sample"]
                    if item["seat"] == seat_id
                ]
                selected = heapq.nlargest(PANEL_SIZE, candidates, key=lambda r: r["priority"])
                require(smoke or len(selected) == PANEL_SIZE, "Short decision panel")
                panel.extend(selected)
    require(len(groups) == len(matches) == len(plan["matches"]), "Unexpected matchup")
    return matches, paired, panel


def panel_input(row, rich):
    if rich:
        values = np.frombuffer(bytes.fromhex(row["features_f32le"]), dtype="<f4")
        require(values.size == 231 and np.isfinite(values).all(), "Invalid rich panel input")
        return values
    return np.unpackbits(
        np.frombuffer(bytes.fromhex(row["bits"]), dtype=np.uint8), bitorder="little", count=190
    )


def stability(root, panel, group=11, policies=POLICIES):
    """Evaluate one cohort's 18 policies on the same fixed decision panel."""
    import torch

    x = np.stack([panel_input(r, group == 13) for r in panel])
    inputs = torch.tensor(x, dtype=torch.float32)
    legal = torch.tensor([[i in r["legal"] for i in range(3)] for r in panel])
    rounds = np.array([r["round"] for r in panel])
    rows = []
    with torch.inference_mode():
        for s in SEEDS:
            probs = {}
            for h in HOURS:
                _, policy = load(root, f"vr{group}_{h}h_s{s}", policies)
                logits = torch.cat([policy.model(batch) for batch in inputs.split(1024)])
                probs[h] = torch.softmax(logits.masked_fill(~legal, -1e21), dim=1).numpy()
                require(np.isfinite(probs[h]).all(), "Invalid probabilities")
                for earlier in HOURS:
                    if earlier >= h:
                        break
                    tv = 0.5 * np.abs(probs[h] - probs[earlier]).sum(axis=1)
                    for name in ("all", "preflop", "flop"):
                        v = tv if name == "all" else tv[rounds == name]
                        if len(v):
                            rows.append(
                                {
                                    "seed": s,
                                    "earlier": earlier,
                                    "later": h,
                                    "round": name,
                                    "positions": len(v),
                                    "mean_tv": float(v.mean()),
                                    "p90_tv": float(np.quantile(v, 0.9)),
                                }
                            )
    return rows
