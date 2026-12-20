# Experiment 13: continue Experiment 8 from 48 to 72 active hours

This experiment resumes all three saved Experiment 8 trajectories, seeds
**0, 1 and 2**, and extends their cumulative active training budget from
**48 to 72 hours**. It preserves Experiment 8's VR-DeepPDCFR+ learning rules and
rich AE features, with lossless replay packing to reduce memory. It is a
continuation of the existing seeds, not three fresh runs.
This directory defines the experiment; it contains no completed production
results and does not imply that any cloud job has been submitted.

## Selected source and continuation contract

The source is the completed run **`vr8-rich48-20261101-234215`**, originally
trained with repository commit **`70abec44561c5e141edf870512ec4237cf9fe4ad`**.
The source artifacts have been migrated to
`gs://praxis-citron-391817-fhp-vr-deep-results/vr8-rich48-20261101-234215`.
The continuation reads those artifacts without modifying them and writes to
a new Experiment 13 run prefix in the same bucket.

Each seed restores its complete final training state: networks, optimisers,
replay data and retention counters, iteration and node counters, random-number
states and cumulative active clock. Loading a playable average-policy snapshot
alone is insufficient. Source identity, completion records, runtime and state
integrity are checked before continuation; incomplete or mismatched sources
must fail rather than restart from scratch.

The endpoint is **72 cumulative active hours**, with new playable checkpoints
at **54, 60, 66 and 72 hours**. The original run stopped at the first completed
iteration crossing 48 hours, so its saved clock already includes a small
overshoot. The added nominal budget is therefore `72h - saved_active_time`,
slightly less than 24 hours. The continuation again stops at an iteration
boundary and records its final overshoot. It does not reset the clock or add
24 hours on top of the original overshoot.

| Setting | Continuation value |
|---|---|
| Algorithm | Experiment 8 VR-DeepPDCFR+ |
| Seeds | Existing seeds 0, 1, 2 |
| Player / critic inputs | Continuous rich AE, 231 / 359 values |
| Hidden layers | 64–64–64 |
| Traversal workers | Eight Ray actors per seed |
| Learner threads | Eight |
| Replay | Lossless mixed-feature packing; original capacities and retention rules |
| Sampling, fitting and discounting | Original Experiment 8 implementation |
| Endpoint | 72 cumulative active training hours |
| New policy exports | 54, 60, 66, 72 cumulative active hours |
| Final state | Complete, integrity-checked continuation archive |

Only the binary prefixes of the rich AE vectors are packed: the first **138 of
231 player features** and **190 of 359 critic features**. Remaining continuous
features retain their original float32 bytes. Sampling reconstructs the exact
original float32 inputs; targets, masks, actions, rewards, iteration weights and
retention counters keep their original values and types. This is a storage
change, not a change to the feature representation or learning rules.

A separate frozen checkout at the source commit executes the learner; only the
Experiment 13 continuation and packing adapters and their tests are overlaid.
Dense source replay is streamed into packed storage after source integrity
checks, and final continuation archives use the new packed representation.
The original dense source archive remains unchanged. Artifacts retain the
historical learner `repository_commit` and record the new driver revision
separately through `EXP13_DRIVER_COMMIT`. The paper-configuration changes from
Experiments 11 and 12 do not apply here.
The Python 3.11 patch version comes from the source runtime contract; the
launcher installs that exact version and the source's pinned dependencies.
It switches to the frozen source checkout before installing those dependencies.

Active time includes traversal collection and learner fitting. Ray startup,
source downloads, checkpoint policy fitting, persistence, verification, uploads
and downtime remain excluded, following Experiment 8's clock. The extension is
not a fixed wall-clock allocation or an independent replication.
Packing and the smaller VM may change execution speed, so the number of
iterations completed within the remaining active-time budget can change.
Bitwise preservation of stored inputs is not a claim of identical performance
or an identical time-limited trajectory.

## Local functional checks

The launcher has a stdlib-only cloud contract suite:

```sh
cd "/Users/lawrenceknight/Documents/deep_cfr_v3/fhp_vr_deep/fhp-vr-deep-experiments"
python3 -m pytest -q tests/test_exp13_batch.py
```

Learner tests run in a separate historical checkout, with the new continuation
package overlaid. After installing the repository's test dependencies locally,
prepare that checkout as follows:

```sh
export EXP13_DRIVER_COMMIT="$(git rev-parse HEAD)"
export EXP13_LOCAL_ROOT="$(mktemp -d /tmp/fhp-vr-exp13-check.XXXXXX)"
python3 gcp/exp13_vr_deep_rich_ae_72h_batch.py prepare-local --directory "$EXP13_LOCAL_ROOT/learner"
cd "$EXP13_LOCAL_ROOT/learner"
python3 -m pytest -q tests/test_exp13_packed_replay.py tests/test_exp13_vr_deep_rich_ae_72h.py
```

These local functional checks do not download production replay archives or
certify the 16 GiB Linux allocation. Cloud smoke uses the exact source runtime,
real Ray actors and a full-capacity memory gate before permitting production
continuation. The helper requires a new destination directory and leaves the
working repository unchanged.

## Resources and locations

Each production seed and the cloud smoke use **`n2-custom-16-16384`: 16 vCPUs and
16 GiB RAM**, with a **15,360 MiB** Batch memory request and a 200 GiB
`pd-balanced` boot disk. Eight traversal actors and eight learner threads are
retained. The original Experiment 8 allocation remains recorded as 64 GiB;
this experiment records the smaller continuation allocation separately.

At the configured one-million-row capacities, replay storage is:

| Replay arrays | Packed bytes per row | Full-capacity bytes |
|---|---:|---:|
| Player 0 regret | 418 | 418,000,000 |
| Player 1 regret | 418 | 418,000,000 |
| Average policy | 418 | 418,000,000 |
| Critic, including separate next-player inputs | 1,842 | 1,842,000,000 |
| **Total** | **3,096 across four buffers** | **3,096,000,000 = 2.883 GiB** |

The original dense arrays require 6,704,000,000 bytes, or 6.244 GiB. This
calculation covers replay arrays, not total process memory. Networks, fitting
scratch space, traversal processes, the Ray object store and file cache require
additional memory. Cloud smoke allocates and touches full-capacity central
buffers and all eight actors' staging buffers, materializes 75% of the fixed
2 GiB Ray object store, and decodes minibatches. It requires whole-job current
and peak memory below **14 GiB**, with no OOM events or swap, and saves
`smoke/packing_memory_gate.json`. The gate must pass on the 16 GiB VM before
production begins; local functional success alone does not establish that
capacity. This is a memory/correctness gate, not a throughput benchmark.

The gate does not measure peak memory while restoring a full production source
archive. Source migration uses bounded streaming, and smaller restart tests
check dense-to-packed restore and continuation equivalence. Production restore
memory therefore remains an unmeasured part of the 16 GiB allocation.

The training task has a **72-hour wall-clock safety cap** and the controller a
96-hour cap; these are operational limits, not extra active training time.

Compute runs in **`praxis-citron-391817` / `us-central1`** using
`fhp-vr-deep-runner@praxis-citron-391817.iam.gserviceaccount.com`. Results go to
the regional **`europe-west1`** bucket
`gs://praxis-citron-391817-fhp-vr-deep-results`. The submitting caller verifies
bucket location during preflight; worker source checks use object access.
The source's historical location records are preserved.

## Launch and status

Commit and push the implementation before running this block. It derives a
full driver SHA from the checked-out commit; that SHA must be available on
the remote. Commands contain no standalone shell comments, so they can be
pasted into an interactive zsh session.

```sh
cd "/Users/lawrenceknight/Documents/deep_cfr_v3/fhp_vr_deep/fhp-vr-deep-experiments"
export PROJECT_ID="praxis-citron-391817"
export REGION="us-central1"
export BUCKET="gs://praxis-citron-391817-fhp-vr-deep-results"
export SA_EMAIL="fhp-vr-deep-runner@${PROJECT_ID}.iam.gserviceaccount.com"
export REPO_REF="$(git rev-parse HEAD)"
export RUN_ID="vr13-rich72-$(date -u +%Y%m%d-%H%M%S)"
python3 gcp/exp13_vr_deep_rich_ae_72h_batch.py dry-run
python3 gcp/exp13_vr_deep_rich_ae_72h_batch.py run
```

`dry-run` prints all job specifications without submitting them. `run` checks
the destination and pinned source, then submits a controller. The controller
runs correctness tests, the full-capacity memory gate and a small real-Ray
continuation smoke before the three production seeds, followed by strict
aggregation. It continues after
the submitting terminal disconnects. There is no throughput benchmark or
automatic poker-performance evaluation.

Keep the same `RUN_ID` and environment when checking progress:

```sh
python3 gcp/exp13_vr_deep_rich_ae_72h_batch.py status
```

Outputs are written under `${BUCKET}/${RUN_ID}/`. A failed smoke stops before
production training. Failed production tasks are not silently restarted, and
aggregation requires all three completed seeds with the intended source and
72-hour endpoint. Retain the original Experiment 8 run and this continuation's
final archive together when reporting or continuing these trajectories.
