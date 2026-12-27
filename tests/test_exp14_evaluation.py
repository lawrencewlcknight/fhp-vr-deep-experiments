"""Production design and analysis checks without access to Cloud Storage or trained models."""

import json
import subprocess
import tarfile
from collections import Counter
from itertools import combinations, product

import numpy as np
import pytest

from experiments.fhp.exp14_vr_deep_evaluation import analysis, gameplay, protocol, report, run
from gcp import exp14_evaluation_batch as batch


@pytest.fixture(scope="module")
def suite():
    protocol.use_suite()
    from fhp_evaluation import cohort

    return cohort


def test_frozen_complete_design(tmp_path):
    plan = protocol.PLAN
    p = protocol.POLICIES
    assert len({row["sha256"] for row in p.values()}) == len(p) == 36
    assert len(protocol.metadata_files()) == 14
    for s in range(3):
        assert [p[f"vr13_{h}h_s{s}"]["source_experiment"] for h in (24, 48, 72)] == [8, 8, 13]
    matches = plan["matches"]
    assert Counter(m["kind"] for m in matches) == {"algorithm": 81, "temporal": 135, "rule": 45}
    expected = {
        (f"vr11_{h}h_s{s}", o, 10000)
        for h, s, o in product((24, 48, 72), range(3), plan["rule_agents"])
    }
    for first, last in combinations(range(12, 73, 12), 2):
        expected.update(
            (f"vr11_{last}h_s{i}", f"vr11_{first}h_s{j}", 50000)
            for i, j in product(range(3), repeat=2)
        )
    for a, b in combinations((11, 12, 13), 2):
        expected.update(
            (f"vr{a}_{h}h_s{i}", f"vr{b}_{h}h_s{j}", 100000)
            for h, i, j in product((24, 48, 72), range(3), range(3))
        )
    assert {(m["policy_a"], m["opponent"], m["duplicate_pairs"]) for m in matches} == expected
    full, smoke = [protocol.tasks(tmp_path, mode) for mode in (False, True)]
    assert len(full) == len({t["id"] for t in full}) == 3060
    assert sum(t["count"] * 2 for t in full) == 30600000
    assert len(smoke) == 261 and sum(t["count"] * 2 for t in smoke) == 1044
    assert not {x["seed"] for x in smoke}.intersection(t["seed"] for t in full)
    assert Counter(Counter(t["seed"] for t in full).values()) == {1: 2970, 3: 30}
    for s, o, k in product(range(3), plan["rule_agents"], range(2)):
        rows = [t for t in full if t["b"] == o and p[t["a"]]["seed"] == s and t["shard"] == k]
        assert len({t["seed"] for t in rows}) == 1 and len(rows) == 3


def fake_result(t, suite):
    a = protocol.POLICIES[t["a"]]
    rule = t["kind"] == "rule"
    n = t["count"]
    if rule:
        mu = a["hours"] + a["seed"]
    else:
        b = protocol.POLICIES[t["b"]]
        if t["kind"] == "temporal":
            mu = 90 if a["seed"] == b["seed"] else 0
        else:
            mu = -30 if (a["experiment"], b["experiment"]) == (11, 13) else 30
    v = np.tile([mu - 5.0, mu + 5.0], n // 2)
    return {
        "task": suite.portable(t),
        "total": float(v.sum()),
        "squares": float(v @ v),
        "seat_sum": [(mu - 1) * n, (mu + 1) * n],
        "paired": v.tolist() if rule else [],
        "sample": [
            {"seat": seat, "priority": (100 * t["shard"] + i) / 200}
            for seat in (0, 1)
            for i in range(100)
        ]
        if rule
        else [],
        "elapsed_seconds": 1.0,
    }


def test_full_size_synthetic_aggregation_and_plots(tmp_path, suite, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    tasks = protocol.tasks(tmp_path, False)
    data = [fake_result(t, suite) for t in tasks]
    matches, vectors, panel = gameplay.collect(tasks, data)
    assert len(panel) == 9000 and all(x["shard"] == 1 for x in panel)
    assert all(x["priority"] >= 0.5 for x in panel)
    row = matches[0]
    assert row["mean_mbb"] == 24 and row["seat0_mbb"] == 23 and row["seat1_mbb"] == 25
    assert row["deal_se"] == pytest.approx(5 / np.sqrt(9999))
    s, arrays = analysis.analyse(matches, vectors, smoke=False)
    assert s["hands"] == 30600000 and len(arrays) == 45
    assert [x["name"] for x in s["primary"]] == protocol.PLAN["primary_contrasts"]
    assert all("deal_ci99" in x and "seed_ci99" in x for x in s["primary"])
    assert s["primary"][0]["seed_means"] == [24, 24, 24]
    assert s["primary"][0]["deal_se"] == 0  # All rule noise cancels on paired deals.
    assert s["primary"][1]["mean_mbb"] == 30
    assert s["primary"][1]["same_trajectory"]["mean_mbb"] == 90
    assert s["primary"][1]["other_trajectories_mean_mbb"] == 0
    assert all(x["point_estimate_cycle"] for x in s["round_robin"].values())
    assert s["round_robin"]["72"]["matrix"] == [[None, 30, -30], [-30, None, 30], [30, -30, None]]
    assert all("shared_seed_ci95" in x for x in s["algorithm"])
    assert s["late_training"]["10"]["interpretation"].startswith("Continued")
    tv = [
        {"round": r, "seed": i, "later": h, "earlier": h - 12, "mean_tv": 0.05, "p90_tv": 0.15}
        for i, h, r in product(range(3), range(24, 73, 12), ("all", "preflop", "flop"))
    ]
    report.publish(tmp_path, s, matches, arrays, panel, tv)
    first_record = (tmp_path / "decision_panel.jsonl").read_text().splitlines()[0]
    assert first_record == json.dumps(panel[0], sort_keys=True)
    assert len(list(tmp_path.glob("*.png"))) == 6
    assert "30,600,000" in (tmp_path / "analysis_summary.md").read_text()
    assert json.loads((tmp_path / "summary.json").read_text())["duplicate_pairs"] == 15300000
    with pytest.raises(ValueError, match="Incomplete"):
        gameplay.collect(tasks, data[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        gameplay.collect(tasks, [data[1], *data[1:]])
    data[0]["paired"][0] += 10
    with pytest.raises(ValueError, match="rule samples"):
        gameplay.collect(tasks, data)


def test_plateau_needs_all_four_intervals():
    keys = [
        "rule_suite_72h_minus_48h",
        "temporal_72h_vs_48h",
        "temporal_60h_vs_48h",
        "temporal_72h_vs_60h",
    ]
    rows = {k: analysis.estimate(k, 0, 1, seeds=np.array([-1.0, 0.0, 1.0])) for k in keys}
    rows[keys[0]]["deal_ci99"] = [-8, 8]
    result = analysis.assess_late(rows)
    assert result["10"]["interpretation"].startswith("Practical plateau")
    assert result["5"]["interpretation"].startswith("Mixed")
    rows[keys[-1]]["seed_ci95"] = [-15, 15]
    assert analysis.assess_late(rows)["10"]["interpretation"].startswith("Mixed")


def test_score_matches_shared_stream_and_does_not_perturb_actions(tmp_path, suite, monkeypatch):
    from fhp_evaluation import load_fhp_game, published_rule_agents

    game = load_fhp_game()
    rule = published_rule_agents(game)
    a = rule["tight_aggressive"]
    monkeypatch.setattr(gameplay, "load", lambda *args: (game, a))
    task = protocol.tasks(tmp_path, True)[0]
    task["count"] = 12
    output = gameplay.score(task)
    assert output["paired"] == suite.duplicate_samples(game, a, rule[task["b"]], 12, task["seed"])
    assert output["sample"] and output["sample"] == gameplay.score(task)["sample"]


def test_shard_integrity_and_relocation(tmp_path, suite, monkeypatch):
    monkeypatch.setattr(gameplay, "stability", lambda root, panel: [{"mean_tv": 0}])

    def stub(tasks, cache, identity, **kwargs):
        return [fake_result(t, suite) for t in tasks]

    monkeypatch.setattr(suite, "execute_tasks", stub)
    run.evaluate(tmp_path / "inputs", tmp_path, 2, True, 60)
    marker = tmp_path / "smoke/SUCCESS.json"
    assert not json.loads(marker.read_text())["strength_evidence"]
    assert not (tmp_path / "analysis").exists()
    with pytest.raises(ValueError, match="Incomplete"):
        run.evaluate(tmp_path / "other", tmp_path, 2, True, 60)
    manifest = tmp_path / "shards/smoke/manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"signature":"wrong","contract":{}}')
    with pytest.raises(ValueError, match="Resume rejected"):
        run.evaluate(tmp_path / "inputs", tmp_path, 2, True, 60)


def test_bundle_and_job(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    checksum = batch.bundle(first)
    assert checksum == batch.bundle(second)
    with tarfile.open(first) as ar:
        names = ar.getnames()
    assert "fhp_evaluation/cohort.py" in names
    assert "fhp_vr_deep/rich_ae/provenance.json" in names
    assert not any(name.endswith(".pt") for name in names)
    assert any(name.endswith("/schedule.json") for name in names)
    job = batch.build_job("vr14-eval-test", checksum, False)
    (group,) = job["taskGroups"]
    assert group["taskCount"] == 1
    assert group["taskSpec"]["maxRunDuration"] == "21600s"
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "n2-custom-16-16384"
    for r in group["taskSpec"]["runnables"]:
        subprocess.run(["bash", "-n"], input=r["script"]["text"], text=True, check=True)


def test_preflight_rejects_wrong_bucket_location(monkeypatch):
    monkeypatch.setattr(
        batch, "cloud", lambda *a: '{"location":"us-central1","location_type":"region"}'
    )
    with pytest.raises(ValueError, match="europe-west1"):
        batch.preflight()


def test_resume_keeps_original_bundle_and_rejects_smoke(monkeypatch):
    dest = batch.BUCKET + "/vr14-eval-test"
    job = batch.build_job("vr14-eval-test", "a" * 64, False)

    def fake(*args, **kw):
        if args[1] == "ls":
            return ""
        if args[2].endswith("request.json"):
            return json.dumps(
                {
                    "schedule": protocol.SCHEDULE_SHA,
                    "job_sha256": batch.fingerprint(job),
                    "bundle_sha256": "a" * 64,
                }
            )
        return json.dumps(job)

    monkeypatch.setattr(batch, "cloud", fake)
    restored = batch.restore(dest, "vr14-eval-test-r1")
    env = restored["taskGroups"][0]["taskSpec"]["environment"]["variables"]
    assert (env["VR14_SHA256"], env["VR14_RESUME"]) == ("a" * 64, "1")
    job = batch.build_job("vr14-eval-test", "a" * 64, True)
    with pytest.raises(ValueError, match="Incompatible"):
        batch.restore(dest, "vr14-eval-test-r2")
