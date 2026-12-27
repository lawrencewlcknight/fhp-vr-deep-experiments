"""Offline scoring and reporting for the fixed Experiment 14 cohort."""

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

from .protocol import (
    HERE,
    PLAN,
    ROOT,
    SCHEDULE,
    SCHEDULE_SHA,
    SUITE_SHA,
    fetch,
    metadata_files,
    require,
    sha,
    tasks,
    use_suite,
    validate_sources,
)


def native_files():
    files = [
        SCHEDULE,
        ROOT / "requirements.txt",
        ROOT / "experiments/__init__.py",
        HERE.parent / "__init__.py",
        ROOT / "fhp_vr_deep/rich_ae/provenance.json",
    ]
    for folder in (HERE, ROOT / "fhp_vr_deep", ROOT / "vr_deep_cfr"):
        files.extend(folder.rglob("*.py"))
    return {str(p.relative_to(ROOT)): p for p in sorted(files)}


def identity(smoke):
    return {
        "protocol": "vr14-v1",
        "smoke": smoke,
        "schedule": SCHEDULE_SHA,
        "suite": SUITE_SHA,
        "suite_commit": PLAN["suite_commit"],
        "source_metadata": metadata_files(),
        "code": {key: sha(path) for key, path in native_files().items()},
        "python": platform.python_version(),
        "dependencies": {
            k: importlib.metadata.version(k)
            for k in ("numpy", "torch", "open_spiel", "scipy", "matplotlib")
        },
    }


def evaluate(source, root, workers, smoke, seconds):
    from fhp_evaluation.cohort import digest, execute_tasks, portable, write_json

    from .analysis import analyse
    from .gameplay import collect, score, stability
    from .report import publish

    name = "smoke" if smoke else "analysis"
    cache = root / "shards" / name
    output = root / name
    expected = tasks(source, smoke)
    info = identity(smoke)
    signature = digest({"identity": info, "tasks": portable(expected)})
    marker = output / "SUCCESS.json"
    manifest = cache / "manifest.json"
    files = {t["id"] + ".json" for t in expected}
    existing = {p.name for p in (cache / "task_results").glob("*.json")}
    require(existing <= files, f"Unrecognised cached shards in {cache}")
    require(not existing or manifest.is_file(), "Missing shard manifest")
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        require(
            saved["signature"] == signature == digest(saved["contract"]),
            "Resume rejected: inputs, evaluator or protocol changed",
        )
    if marker.exists():
        done = json.loads(marker.read_text())
        require(
            done["signature"] == signature
            and done["smoke"] == smoke
            and done["hands"] == sum(t["count"] * 2 for t in expected)
            and done["shards"] == len(files)
            and done["status"] == "complete"
            and set(done["files"])
            == {p.name for p in output.iterdir() if p.is_file() and p != marker}
            and existing == files
            and manifest.is_file(),
            "Incomplete or incompatible completed evaluation",
        )
        for path, checksum in done["files"].items():
            require(sha(output / path) == checksum, f"Changed report file: {path}")
        require(
            {"summary.json", "schedule.json", "matchups.csv", "provenance.json"}
            <= done["files"].keys(),
            "Missing required report",
        )
        print(f"Revalidating completed {name} shards", flush=True)

    start = time.monotonic()
    results = execute_tasks(expected, cache, info, workers=workers, seconds=seconds, scorer=score)
    if marker.exists():
        return
    matches, values, panel = collect(expected, results)
    summary, changes = analyse(matches, values, smoke=smoke)
    tv = stability(source, panel)
    summary.update(
        scoring_worker_seconds=sum(r["elapsed_seconds"] for r in results),
        invocation_seconds=time.monotonic() - start,
        decision_positions=len(panel),
        shards=len(results),
        signature=signature,
    )
    require(smoke or len(panel) == 9000, "Invalid production decision count")
    publish(output, summary, matches, changes, panel, tv)
    write_json(
        output / "provenance.json", {"identity": info, "workers": workers, "signature": signature}
    )
    (output / "schedule.json").write_bytes(SCHEDULE.read_bytes())
    checksums = {
        p.name: sha(p)
        for p in sorted(output.iterdir())
        if p.is_file() and not p.name.endswith(".tmp")
    }
    write_json(
        marker,
        {
            "experiment": 14,
            "status": "complete",
            "smoke": smoke,
            "strength_evidence": not smoke,
            "signature": signature,
            "hands": summary["hands"],
            "shards": len(results),
            "files": checksums,
        },
    )
    print(
        f"{name}: {len(matches)} matchups, {summary['hands']:,} hands, {len(panel)} positions",
        flush=True,
    )


def check_batch_memory(root, workers):
    """Run immediately after the all-policy smoke in the same Batch task."""
    from fhp_evaluation.cohort import write_json

    from fhp_vr_deep.batch_diagnostics import take_snapshot

    memory = take_snapshot()["cgroup_memory"]
    write_json(root / "smoke_memory.json", {"workers": workers, "cgroup": memory})
    observed = memory.get("peak_bytes")
    if observed is not None:
        require(observed < 15360 * 2**20, "Smoke reached the Batch memory allocation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Flat policy file directory")
    parser.add_argument("--metadata", type=Path, help="Local cloud_outputs tree, defaults to input")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--download", action="store_true", help="Fetch pinned objects into input")
    parser.add_argument("--production", action="store_true", help="Run full scoring after smoke")
    parser.add_argument("--seconds", type=int, default=18000, help="Scoring timeout per invocation")
    args = parser.parse_args()
    root = args.output.resolve()
    meta = (args.metadata or args.input).resolve()
    require(args.seconds > 0 and not (args.download and args.metadata), "Invalid input options")
    for p in (args.input.resolve(), meta):
        require(
            not (root.is_relative_to(p) or p.is_relative_to(root)), "Use disjoint input and output"
        )
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    use_suite()
    if args.download:
        fetch(args.input)
    import torch

    torch.set_num_threads(1)
    validate_sources(args.input, meta)
    root.mkdir(parents=True, exist_ok=True)
    evaluate(args.input, root, args.workers, True, 1200)
    if os.environ.get("VR14_WORK"):
        check_batch_memory(root, args.workers)
    if args.production:
        evaluate(args.input, root, args.workers, False, args.seconds)


if __name__ == "__main__":
    main()
