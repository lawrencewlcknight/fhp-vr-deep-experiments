"""Restore rich-AE state using the untouched original learner and strict checks."""

from pathlib import Path
from types import FunctionType

import torch

from experiments.fhp.exp1_vr_deep_pdcfr_24h import train as native
from experiments.fhp.exp6_vr_deep_ray8_48h import training_state as state
from experiments.fhp.exp6_vr_deep_ray8_48h.train import make_solver as dense_make_solver
from experiments.fhp.exp8_vr_deep_rich_ae_48h import config as source_config
from fhp_vr_deep.io_utils import repository_commit, sha256_file
from . import config
from .source import SOURCE_COMMIT, SOURCE_RUN_ID, SOURCE_URI, verify_source
from . import packed_state
from .packed_parallel import make_solver


def require_frozen_learner():
    if repository_commit(native.ROOT) != SOURCE_COMMIT:
        raise ValueError("Experiment 13 must execute inside its frozen Experiment 8 learner checkout")


def restore_dense_source(directory, solver, *, training_config, seed, smoke=False):
    """Bind the original Exp6 restore function to Exp8's archive identity only.

    At the original Exp8 revision, save/verify accepted an experiment argument,
    but restore still hardcoded Exp6. A private globals dictionary changes only
    those two identity bindings. Its original bytecode, strict commit/runtime/
    configuration checks and RNG-last restoration remain unchanged. Neither the
    historical module nor its files are modified.
    """
    require_frozen_learner()
    namespace = dict(state.restore_state.__globals__)
    namespace["config"] = source_config
    namespace["verify_state"] = lambda path: state.verify_state(path, experiment=source_config)
    restore = FunctionType(state.restore_state.__code__, namespace,
                           state.restore_state.__name__, state.restore_state.__defaults__,
                           state.restore_state.__closure__)
    restore.__kwdefaults__ = state.restore_state.__kwdefaults__
    return restore(directory, solver, training_config=training_config, seed=seed,
                   start_hours=config.START_HOURS, is_smoke=smoke)


def make_smoke_source(output_root, *, threads):
    """Produce actual tiny Exp8 learner state; never use production data for smoke."""
    torch.set_num_threads(threads)
    solver = dense_make_solver(0, source_config.smoke_config(), smoke=True)
    try:
        solver.training_time_checkpoint_seconds = (.001,)
        solver.solve()
        elapsed = solver.checkpoint_rows[-1]["training_elapsed_seconds"]
        directory = Path(output_root) / "smoke_source" / "training_state"
        state.save_state(directory, solver, training_config=source_config.smoke_config(), seed=0,
                         target_hours=config.START_HOURS, elapsed_seconds=elapsed,
                         is_smoke=True, experiment=source_config)
        return directory
    finally:
        solver.close()


def run_worker(output_root, task_index, *, resume_from=None, smoke=False,
               remote_uri=None, threads=config.THREADS):
    require_frozen_learner()
    config.driver_commit(required=True)
    config.task_name(task_index)
    if smoke and (resume_from is not None or task_index != 0):
        raise ValueError("Smoke creates its own tiny seed-0 source; it cannot load production state")
    if not smoke and resume_from is None:
        raise ValueError("Production continuation requires --resume-from with the pinned complete Exp8 state")
    if threads < 1 or (not smoke and threads != config.THREADS):
        raise ValueError("Production continuation uses eight learner threads")
    if smoke:
        resume_from = make_smoke_source(output_root, threads=threads)
    source_directory = Path(resume_from)
    seed = config.SEEDS[task_index]
    meta = verify_source(source_directory, seed, smoke=smoke)
    # Conversion validates the original archive in bounded memory and leaves it
    # unchanged. The learner then allocates only the packed full-capacity replay.
    packed_directory = Path(output_root) / "packed_source" / config.task_name(task_index)
    converted = packed_state.convert_source(source_directory, packed_directory, seed=seed, smoke=smoke)
    parent = dict(run_id=SOURCE_RUN_ID if not smoke else "local-exp8-smoke",
                  source_uri=SOURCE_URI if not smoke else None,
                  source_commit=SOURCE_COMMIT,
                  manifest_sha256=sha256_file(source_directory / "manifest.json"),
                  completed_target_hours=config.START_HOURS,
                  actual_active_seconds=meta["active_seconds"],
                  iteration=meta["iteration"], episode=meta["episode"],
                  nodes_touched=meta["nodes_touched"], is_smoke=smoke)
    spec = config.RunSpec(smoke_source_active_seconds=meta["active_seconds"] if smoke else 0.0)
    if not smoke and not config.START_HOURS * 3600 <= meta["active_seconds"] < config.CHECKPOINT_SECONDS[0]:
        raise ValueError("Source must complete 48 hours without crossing the 54-hour checkpoint")
    created = []

    def factory(active_seed, training_config):
        solver = make_solver(active_seed, training_config, smoke=smoke)
        created.append(solver)
        solver.max_wall_clock_seconds = config.TRAIN_MAX_SECONDS
        packed_state.restore_source(packed_directory, solver, training_config=training_config,
                                    seed=active_seed, smoke=smoke)
        worker = Path(output_root) / "workers" / config.task_name(task_index)
        native.write_json(worker / "parallel_runtime.json", solver.parallel_runtime)
        native.write_json(worker / "continuation_source.json", parent)
        return solver

    def final_state(solver, worker, final, manifest):
        elapsed = final["training_elapsed_seconds"]
        additional_seconds = elapsed - parent["actual_active_seconds"]
        additional_nodes = solver.nodes_touched - parent["nodes_touched"]
        if additional_seconds <= 0 or additional_nodes <= 0 or solver.num_iteration <= parent["iteration"]:
            raise ValueError("Continuation must advance active time, iterations and nodes")
        directory = worker / "training_state"
        packed_state.save_state(directory, solver, training_config=manifest["training_config"], seed=seed,
                                target_hours=config.TARGET_HOURS, elapsed_seconds=elapsed,
                                is_smoke=smoke, parent=parent,
                                storage_migration=converted["storage_migration"], experiment=config)
        return dict(final_training_state="training_state/manifest.json",
                    final_training_state_sha256=sha256_file(directory / "manifest.json"),
                    final_training_state_bytes=sum(p.stat().st_size for p in directory.iterdir()),
                    final_training_state_verified=True, continuation_source=parent,
                    replay_storage=packed_state.STORAGE,
                    learner_commit=SOURCE_COMMIT, driver_commit=config.driver_commit(required=True),
                    additional_active_seconds=additional_seconds,
                    additional_nodes_touched=additional_nodes,
                    additional_outer_iterations=solver.num_iteration - parent["iteration"],
                    additional_episodes=solver.episode - parent["episode"],
                    additional_nodes_per_training_second=additional_nodes / additional_seconds,
                    training_counter_scope="cumulative_source_and_continuation",
                    wall_clock_scope="continuation_segment_only")

    try:
        return native.run_worker(output_root, task_index, smoke=smoke, remote_uri=remote_uri,
                                 threads=threads, experiment=spec, solver_factory=factory,
                                 after_training=final_state)
    finally:
        for solver in created:
            solver.close()
