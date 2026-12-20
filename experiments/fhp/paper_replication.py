"""Shared execution for the two packed, raw-input FHP paper replications."""

import argparse
from pathlib import Path
import shutil
import subprocess

from experiments.fhp.exp1_vr_deep_pdcfr_24h import train as native
from experiments.fhp.exp1_vr_deep_pdcfr_24h import aggregate as native_aggregate
from experiments.fhp.exp6_vr_deep_ray8_48h.training_state import save_state, verify_state
from fhp_vr_deep.io_utils import read_json, sha256_file
from vr_deep_cfr.paper_replication import make_solver
from vr_deep_cfr.parallel_solver import RayTraversalPool


def run_worker(output_root, task_index, *, experiment, smoke=False, remote_uri=None,
               threads=8, pool_factory=RayTraversalPool):
    created, recovery_paths = [], []

    def factory(seed, training_config):
        solver = make_solver(seed, training_config, smoke=smoke, pool_factory=pool_factory)
        created.append(solver)
        worker = Path(output_root) / "workers" / experiment.task_name(task_index)
        native.write_json(worker / "parallel_runtime.json", solver.parallel_runtime)
        saved_targets = set()

        def recovery(active):
            # Timed checkpoint fitting has finished and its RNG is restored.
            wrote_state = False
            # A long iteration can cross several thresholds. Do not miss a
            # recovery boundary merely because the last threshold is 18h etc.
            for checkpoint, scheduled in zip(active.checkpoint_rows, experiment.schedule(smoke)):
                target = scheduled["checkpoint_target_hours"]
                if target % 12 or target in saved_targets:
                    continue
                directory = (worker / "training_state" if target == 72 else
                             worker / "recovery" / f"time_{target:02d}h")
                save_state(directory, active, training_config=training_config, seed=seed,
                           target_hours=target, elapsed_seconds=checkpoint["training_elapsed_seconds"],
                           is_smoke=smoke, experiment=experiment)
                saved_targets.add(target)
                wrote_state = True
                if target != 72:
                    recovery_paths.append(directory)
                    while len(recovery_paths) > 2:
                        shutil.rmtree(recovery_paths.pop(0))
            if wrote_state:
                if remote_uri and recovery_paths:
                    # This run's generated recovery prefix only: mirror retention.
                    subprocess.run(["gcloud", "storage", "rsync", "--recursive",
                                    "--delete-unmatched-destination-objects",
                                    str(worker / "recovery"), remote_uri.rstrip("/") + "/recovery"], check=True)
                native.publish(worker, remote_uri)

        solver.after_iteration_callback = recovery
        return solver

    def final_state(solver, worker, final, manifest):
        directory = worker / "training_state"
        meta = verify_state(directory, experiment=experiment)
        if meta["completed_target_hours"] != 72 or meta["iteration"] != solver.num_iteration:
            raise ValueError("Missing final packed training state")
        return dict(final_training_state="training_state/manifest.json",
                    final_training_state_sha256=sha256_file(directory / "manifest.json"),
                    final_training_state_bytes=sum(p.stat().st_size for p in directory.iterdir()),
                    final_training_state_verified=True,
                    retained_recovery_states=[str(p.relative_to(worker)) for p in recovery_paths])

    try:
        return native.run_worker(output_root, task_index, smoke=smoke, remote_uri=remote_uri,
                                 threads=threads, experiment=experiment, solver_factory=factory,
                                 after_training=final_state)
    finally:
        for solver in created:
            solver.close()


def aggregate(output_root, *, experiment, smoke=False):
    for index in range(1 if smoke else len(experiment.SEEDS)):
        worker = Path(output_root) / "workers" / experiment.task_name(index)
        manifest, summary, rows = native_aggregate.verify_worker(worker, smoke=smoke, experiment=experiment)
        meta = verify_state(worker / "training_state", experiment=experiment)
        runtime = read_json(worker / "parallel_runtime.json")
        expected = dict(training_config=manifest["training_config"], seed=manifest["seed"], is_smoke=smoke,
                        completed_target_hours=72, active_seconds=rows[-1]["training_elapsed_seconds"],
                        iteration=rows[-1]["iteration"], nodes_touched=rows[-1]["nodes_touched"])
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError("Final state and policy checkpoint disagree")
        if len(runtime["workers"]) != 8 or len({row["pid"] for row in runtime["workers"]}) != 8:
            raise ValueError("Expected eight distinct traversal workers")
        if (not summary.get("final_training_state_verified") or
                summary["final_training_state_sha256"] != sha256_file(worker / "training_state/manifest.json")):
            raise ValueError("Final state was not verified")
    return native_aggregate.aggregate(output_root, smoke=smoke, experiment=experiment)


def main(experiment):
    parser = argparse.ArgumentParser(description=experiment.ALGORITHM_LABEL)
    parser.add_argument("action", choices=("smoke", "worker", "aggregate"))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--task-index", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--threads", type=int, default=experiment.THREADS)
    parser.add_argument("--remote-uri")
    args = parser.parse_args()
    if args.action == "aggregate":
        result = aggregate(args.output_root, experiment=experiment)
    elif args.action == "smoke":
        run_worker(args.output_root, 0, smoke=True, experiment=experiment, threads=args.threads)
        result = aggregate(args.output_root, smoke=True, experiment=experiment)
    else:
        result = run_worker(args.output_root, args.task_index, experiment=experiment,
                            threads=args.threads, remote_uri=args.remote_uri)
    print(result)
