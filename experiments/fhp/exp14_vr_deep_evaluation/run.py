"""Offline scoring and reporting for the fixed Experiment 14 cohort."""

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

from . import protocol
from .protocol import (
    HERE,
    ROOT,
    SCHEDULE,
    SUITE_SHA,
    fetch,
    metadata_files,
    require,
    sha,
    use_suite,
    validate_sources,
)


def native_files(spec=protocol):
    files = [
        SCHEDULE,
        ROOT / "requirements.txt",
        ROOT / "experiments/__init__.py",
        HERE.parent / "__init__.py",
        ROOT / "fhp_vr_deep/rich_ae/provenance.json",
    ]
    if spec.HERE != HERE:
        files.extend([spec.INVENTORY, *spec.HERE.glob("*.py")])
    for folder in (HERE, ROOT / "fhp_vr_deep", ROOT / "vr_deep_cfr"):
        files.extend(folder.rglob("*.py"))
    return {str(p.relative_to(ROOT)): p for p in sorted(files)}


def identity(smoke, spec=protocol):
    return {
        "protocol": spec.PROTOCOL,
        "smoke": smoke,
        "schedule": spec.SCHEDULE_SHA,
        "suite": SUITE_SHA,
        "suite_commit": spec.PLAN["suite_commit"],
        "source_metadata": metadata_files(spec.POLICIES),
        "code": {key: sha(path) for key, path in native_files(spec).items()},
        "python": platform.python_version(),
        "dependencies": {
            k: importlib.metadata.version(k)
            for k in ("numpy", "torch", "open_spiel", "scipy", "matplotlib")
        },
    }


def evaluate(source, root, workers, smoke, seconds, *, spec=protocol, scorer=None, report=None):
    from fhp_evaluation.cohort import digest, execute_tasks, portable, write_json

    from .gameplay import score

    name = "smoke" if smoke else "analysis"
    cache = root / "shards" / name
    output = root / name
    expected = spec.tasks(source, smoke)
    info = identity(smoke, spec)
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
            and done["experiment"] == spec.EXPERIMENT
            and done["smoke"] == smoke
            and done["hands"] == sum(t["count"] * 2 for t in expected)
            and done["shards"] == len(files)
            and done["status"] == "complete"
            and set(done["files"])
            == {
                p.relative_to(output).as_posix()
                for p in output.rglob("*")
                if p.is_file() and p != marker
            }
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
    results = execute_tasks(
        expected, cache, info, workers=workers, seconds=seconds, scorer=scorer or score
    )
    if marker.exists():
        return
    summary = (report or report_exp14)(source, output, expected, results, smoke, signature, start)
    require(summary["hands"] == sum(t["count"] * 2 for t in expected), "Incorrect hand count")
    write_json(
        output / "provenance.json", {"identity": info, "workers": workers, "signature": signature}
    )
    (output / "schedule.json").write_bytes(spec.SCHEDULE_BYTES)
    checksums = {
        p.relative_to(output).as_posix(): sha(p)
        for p in sorted(output.rglob("*"))
        if p.is_file() and not p.name.endswith(".tmp")
    }
    write_json(
        marker,
        {
            "experiment": spec.EXPERIMENT,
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
        f"{name}: {summary['matchups']} matchups, {summary['hands']:,} hands, "
        f"{summary['decision_positions']} positions",
        flush=True,
    )


def report_exp14(source, output, expected, results, smoke, signature, start):
    from .analysis import analyse
    from .gameplay import collect, stability
    from .report import publish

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
    return summary


def check_batch_memory(root, workers):
    """Run immediately after the all-policy smoke in the same Batch task."""
    from fhp_evaluation.cohort import write_json

    from fhp_vr_deep.batch_diagnostics import take_snapshot

    memory = take_snapshot()["cgroup_memory"]
    write_json(root / "smoke_memory.json", {"workers": workers, "cgroup": memory})
    observed = memory.get("peak_bytes")
    if observed is not None:
        require(observed < 15360 * 2**20, "Smoke reached the Batch memory allocation")


def main(*, spec=protocol, scorer=None, report=None):
    parser = argparse.ArgumentParser(
        description=f"Experiment {spec.EXPERIMENT} frozen FHP evaluation"
    )
    parser.add_argument("--input", type=Path, required=True, help="Flat policy file directory")
    parser.add_argument("--metadata", type=Path, help="Local cloud_outputs tree, defaults to input")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--download", action="store_true", help="Fetch pinned objects into input")
    parser.add_argument("--production", action="store_true", help="Run full scoring after smoke")
    parser.add_argument(
        "--seconds", type=int, default=spec.DEFAULT_SECONDS, help="Scoring timeout per invocation"
    )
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
        fetch(args.input, spec.POLICIES)
    import torch

    torch.set_num_threads(1)
    validate_sources(args.input, meta, spec.POLICIES)
    root.mkdir(parents=True, exist_ok=True)

    def run(smoke, seconds):
        evaluate(
            args.input, root, args.workers, smoke, seconds, spec=spec, scorer=scorer, report=report
        )

    run(True, 1200)
    if os.environ.get(f"VR{spec.EXPERIMENT}_WORK"):
        check_batch_memory(root, args.workers)
    if args.production:
        run(False, args.seconds)


if __name__ == "__main__":
    main()
