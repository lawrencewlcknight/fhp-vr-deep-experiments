"""Exercise Experiment 15 with no cloud access or training weights."""

import json
import subprocess
import tarfile
from collections import Counter, defaultdict
from itertools import combinations, product
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.fhp.exp14_vr_deep_evaluation import gameplay
from experiments.fhp.exp14_vr_deep_evaluation import protocol as reference
from experiments.fhp.exp14_vr_deep_evaluation import run as runner
from experiments.fhp.exp15_vr_deep_pdcfr_evaluation import protocol, run
from gcp import exp14_evaluation_batch as batch
from gcp import exp15_evaluation_batch as launcher


@pytest.fixture(scope="module")
def suite():
    reference.use_suite()
    from fhp_evaluation import cohort

    return cohort


def test_frozen_policies_and_ab_only(tmp_path):
    p = protocol.POLICIES
    assert len(p) == len({r["sha256"] for r in p.values()}) == 36
    assert len(reference.metadata_files(p)) == 11
    assert (
        protocol.SCHEDULE_SHA == "20aee0041e06b62bd7d8c2deb6a6b6ea284f15171c255624d21b91a9f69db169"
    )
    expected = set()
    for g in [12, 13]:
        for s in range(3):
            sources = [p[f"vr{g}_{h}h_s{s}"]["source_experiment"] for h in range(12, 73, 12)]
            assert sources == ([12] * 6 if g == 12 else [8, 8, 8, 8, 13, 13])
            for h in (24, 48, 72):
                key = f"vr{g}_{h}h_s{s}"
                assert p[key] == reference.POLICIES[key]
                expected.update((key, opponent, 10000) for opponent in reference.RULES)
        for old, h in combinations(range(12, 73, 12), 2):
            expected.update(
                (f"vr{g}_{h}h_s{i}", f"vr{g}_{old}h_s{j}", 50000)
                for i, j in product(range(3), repeat=2)
            )
    actual = {(m["policy_a"], m["opponent"], m["duplicate_pairs"]) for m in protocol.MATCHES}
    assert actual == expected and len(actual) == len(protocol.MATCHES) == 360
    full = protocol.tasks(tmp_path, False)
    smoke = protocol.tasks(tmp_path, True)
    assert len({t["id"] for t in full}) == len(full) == 2880
    assert sum(t["count"] * 2 for t in full) == protocol.PLAN["scored_hands"] == 28800000
    assert sum(t["count"] * 2 for t in smoke) == 1440
    streams = Counter(t["seed"] for t in full)
    assert Counter(streams.values()) == {3: 60, 1: 2700}
    assert not streams.keys() & {t["seed"] for t in reference.tasks(tmp_path, False) + smoke}
    groups = defaultdict(set)
    for t in full:
        if t["kind"] == "rule":
            row = p[t["a"]]
            groups[row["experiment"], row["seed"], t["b"], t["shard"]].add(t["seed"])
    assert len(groups) == 60 and all(len(v) == 1 for v in groups.values())


def test_rich_decisions_roundtrip_without_quantisation(tmp_path):
    from fhp_vr_deep.game import load_fhp_game
    from fhp_vr_deep.rich_ae import make_encoder

    state = load_fhp_game().new_initial_state()
    while state.is_chance_node():
        state.apply_action(state.chance_outcomes()[0][0])
    player = state.current_player()
    encoder = make_encoder()
    values = encoder.information_state(state, player)
    assert len(values) == 231 and np.any((values > 0) & (values < 1))
    policy = SimpleNamespace(feature_encoder=encoder, action_probabilities=lambda *_: {1: 1.0})
    task = next(t for t in protocol.tasks(tmp_path, True) if t["a"].startswith("vr13_"))
    observer = gameplay.Observe(policy, task, protocol.PROTOCOL)
    observer.deal = 0
    assert observer.action_probabilities(state, player) == {1: 1.0}
    row = observer.sample[player][0][2]
    assert "bits" not in row
    np.testing.assert_array_equal(gameplay.panel_input(row, True), values)
    with pytest.raises(ValueError, match="rich panel"):
        gameplay.panel_input({"features_f32le": "00000000"}, True)


def fake_result(task, suite):
    # Opposite trends detect any mixing of the two rule vectors or temporal matrices.
    a = protocol.POLICIES[task["a"]]
    sign = 1 if a["experiment"] == 12 else -1
    rule = task["kind"] == "rule"
    n = task["count"]
    mu = sign * (a["hours"] if rule else 30)
    return {
        "task": suite.portable(task),
        "seat_sum": [n * mu] * 2,
        "total": n * mu,
        "squares": n * mu**2,
        "paired": [mu] * n if rule else [],
        "sample": [
            {"seat": seat, "priority": i / 200 + task["shard"] / 2}
            for seat, i in product(range(2), range(100))
        ]
        if rule
        else [],
        "elapsed_seconds": 1.0,
    }


def test_production_reports_and_nested_receipts(tmp_path, monkeypatch, suite):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))

    def stub(tasks, cache, identity, **kwargs):
        assert identity["protocol"] == "vr15-v1"
        assert kwargs["scorer"] is run.score
        return [fake_result(t, suite) for t in tasks]

    def stability(source, panel, group, policies):
        assert len(panel) == 9000 and len(policies) == 18
        assert all(r["match_id"].startswith(f"rule__vr{group}_") for r in panel)
        return [
            {"round": r, "seed": s, "later": h, "earlier": h - 12, "mean_tv": 0.04, "p90_tv": 0.1}
            for r, s, h in product(("all", "preflop", "flop"), range(3), range(24, 73, 12))
        ]

    monkeypatch.setattr(suite, "execute_tasks", stub)
    monkeypatch.setattr(gameplay, "stability", stability)
    runner.evaluate(
        tmp_path / "inputs",
        tmp_path,
        2,
        False,
        60,
        spec=protocol,
        scorer=run.score,
        report=run.report,
    )
    root = tmp_path / "analysis"
    marker = json.loads((root / "SUCCESS.json").read_text())
    assert marker["strength_evidence"] and marker["experiment"] == 15
    assert marker["hands"] == 28800000 and marker["shards"] == 2880
    assert marker["files"]["schedule.json"] == protocol.SCHEDULE_SHA
    assert all(reference.sha(root / f) == digest for f, digest in marker["files"].items())
    combined = json.loads((root / "summary.json").read_text())
    assert combined["decision_positions"] == 18000
    assert combined["pairs_by_kind"] == {"rule": 900000, "temporal": 13500000}
    for g, sign in ((12, 1), (13, -1)):
        dest = root / f"vr{g}"
        assert f"vr{g}/summary.json" in marker["files"]
        data = json.loads((dest / "summary.json").read_text())
        assert data["group"] == g and data["hands"] == 14400000
        assert len(data["temporal"]) == 15 and len(data["rule_scores"]) == 18
        assert {r["group"] for r in data["training"]} == {g}
        assert [r["mean_mbb"] for r in data["primary"]] == [24 * sign, 30 * sign]
        assert all("deal_ci99" in r and "seed_ci99" in r for r in data["primary"])
        assert "algorithm" not in data and "round_robin" not in data
        assert len(list(dest.glob("*.png"))) == 4
        assert "Experiment 11" not in (dest / "analysis_summary.md").read_text()
        with np.load(dest / "paired_rule_changes.npz") as changes:
            assert len(changes.files) == 45
            assert (changes["72h_minus_48h_s0_tight_passive"] == 24 * sign).all()


def test_batch_and_recovery(tmp_path, monkeypatch, capsys):
    launcher.main(["dry-run", "--run-id", "vr15-test"])
    preview = json.loads(capsys.readouterr().out)
    job = preview["job"]
    request = preview["request"]
    assert request["region"] == "us-central1" and request["project"] == "praxis-citron-391817"
    assert request["experiment"] == 15 and request["schedule"] == protocol.SCHEDULE_SHA
    assert preview["hands"] == 28800000 and preview["matches"] == 360
    archive = tmp_path / "source.tar.gz"
    assert batch.bundle(archive, protocol) == request["bundle_sha256"]
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    for name in ("policies.json", "run.py", "protocol.py"):
        assert f"experiments/fhp/{protocol.HERE.name}/{name}" in names
    assert not any(name.endswith(".pt") for name in names)
    assert job["labels"]["workload"] == "vr-exp15"
    task = job["taskGroups"][0]["taskSpec"]
    assert task["maxRunDuration"] == "36000s"
    env = task["environment"]["variables"]
    assert env["VR15_MODULE"] == run.__name__
    for r in task["runnables"]:
        script = r["script"]["text"]
        assert "VR15_WORK" in script and "VR14_" not in script and "VR_EVAL_" not in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)

    def fake_cloud(*args, **kwargs):
        if args[1] == "ls":
            return ""
        return json.dumps(request if args[2].endswith("request.json") else job)

    monkeypatch.setattr(batch, "cloud", fake_cloud)
    restored = batch.restore(env["VR15_DEST"], "vr15-test-r1", protocol)
    new = restored["taskGroups"][0]["taskSpec"]["environment"]["variables"]
    assert new["VR15_RESUME"] == "1" and new["VR15_SHA256"] == request["bundle_sha256"]
    request["schedule"] = reference.SCHEDULE_SHA
    with pytest.raises(ValueError, match="Incompatible"):
        batch.restore(env["VR15_DEST"], "vr15-test-r2", protocol)
    with pytest.raises(SystemExit):
        launcher.main(["dry-run", "--run-id", "vr14-other"])
