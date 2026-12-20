"""Production-capacity memory gate on the actual 16 GiB smoke VM.

This checks allocation, packed decoding and eight-process transport, without
running a throughput benchmark or spending a production training budget.
"""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


@pytest.mark.skipif(os.environ.get("FHP_RUN_MEMORY_TESTS") != "1",
                    reason="production-capacity gate runs on the 16 GiB cloud smoke VM")
def test_full_capacity_packed_replay_on_16gib_vm(tmp_path):
    from experiments.fhp.exp13_vr_deep_rich_ae_72h import config
    from experiments.fhp.exp13_vr_deep_rich_ae_72h.packed_parallel import make_solver, replay_bytes
    from experiments.fhp.exp13_vr_deep_rich_ae_72h.packed_replay import FEATURE_ENCODING
    from fhp_vr_deep.batch_diagnostics import _cgroup_memory, _system_memory

    assert sys.platform == "linux", "The memory gate must run on the production Linux VM"
    system = _system_memory()
    assert 15 * 1024**3 <= system["memtotal_bytes"] <= 17 * 1024**3, (
        "Run the memory gate on a 16 GiB VM, not a larger test machine")
    previous_threads = torch.get_num_threads()
    solver = None
    references = []
    try:
        torch.set_num_threads(config.THREADS)
        # Keep every production capacity, traversal partition and Ray object
        # store size. No solver iteration or model fitting is performed here.
        solver = make_solver(0, config.TRAINING_CONFIG, smoke=False)
        assert replay_bytes(solver) == 3_096_000_000
        for trainer in (*solver.regret_trainers, solver.ave_policy_trainer, solver.q_value_trainer):
            assert trainer.buffer.buffer_size == 1_000_000
            for value in vars(trainer.buffer).values():
                if isinstance(value, np.ndarray):
                    value.fill(0)
            # Touch decoded minibatches as well as their compressed backing
            # pages; zero is a valid exact representation in every field.
            for tensor in trainer.buffer.gather(slice(0, 2048)):
                assert torch.isfinite(tensor).all()

        pool = solver.pool
        health = pool.ray.get([worker.touch_replay_capacity.remote() for worker in pool.workers], timeout=300)
        assert len({row["pid"] for row in health}) == 8
        assert all(row["replay_feature_encoding"] == FEATURE_ENCODING for row in health)
        assert sum(row["replay_capacity_bytes"] for row in health) == 866_880_000
        assert pool.metadata["object_store_bytes"] == 2 * 1024**3

        # Materialize 75% of the fixed 2 GiB object store, retaining references
        # while all central and actor buffers are resident. Reuse one bounded
        # sender array so the test does not invent a second full-size replay.
        transport_chunk = np.ones(64 * 1024**2, dtype=np.uint8)
        references = [pool.ray.put(transport_chunk) for _ in range(24)]
        assert all(pool.ray.get(reference)[-1] == 1 for reference in references)
        memory = _cgroup_memory()
        report = dict(central_replay_capacity_bytes=replay_bytes(solver),
                      actor_replay_capacity_bytes=sum(row["replay_capacity_bytes"] for row in health),
                      object_store_materialized_bytes=24 * transport_chunk.nbytes,
                      system_memory=system, cgroup_memory=memory,
                      workers=health, throughput_benchmark=False)
        output = Path(os.environ.get("EXP13_MEMORY_REPORT", str(tmp_path / "packing_memory_gate.json")))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, sort_keys=True))
        assert memory.get("current_bytes") is not None and memory.get("peak_bytes") is not None
        assert not any(memory.get("events", {}).get(key, 0) for key in ("oom", "oom_kill", "failcnt"))
        swap = memory.get("swap_current_bytes") or 0
        if memory.get("version") == 1 and swap:
            # The frozen v1 monitor's memsw counter includes resident RAM.
            swap = max(0, swap - memory["current_bytes"])
        assert swap == 0
        # Leave at least 1 GiB within the 15 GiB task request. A failure blocks
        # all three production jobs rather than silently increasing their RAM.
        assert memory["current_bytes"] < 14 * 1024**3
        assert memory["peak_bytes"] < 14 * 1024**3
    finally:
        references.clear()
        if solver is not None:
            solver.close()
        torch.set_num_threads(previous_threads)
