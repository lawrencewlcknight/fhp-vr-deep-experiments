# Experiment 12: VR-DeepPDCFR+ with the published FHP configuration

This experiment trains three fresh seeds (0, 1 and 2) for **72 active training
hours each**, using eight synchronous traversal workers per seed. The intended
reference is the FHP setup in the VR-Deep paper, not its smaller released default
YAML. This directory defines a new experiment; it contains no completed
production results and does not imply that a cloud job has been launched.

## Scientific configuration

The [paper](https://arxiv.org/html/2511.08174v1), particularly Head-to-Head
Evaluation and Appendix C, supplies the FHP network widths, replay capacities
and learning settings. The inherited repository's upstream source is
[DeepPDCFR](https://github.com/rpSebastian/DeepPDCFR) at
`9f156c9fcdac7f8c9bd0debf94c9432d222858d3`. The local pre-change baseline is
`b6bccf1216b68a06a0df747970c213613501a029`.

| Setting | Production value |
|---|---|
| Algorithm | VR-DeepPDCFR+ |
| Seeds | 0, 1, 2, trained from scratch |
| Stopping budget | 72 active hours per seed |
| Player / critic inputs | Original raw OpenSpiel vectors, 190 / 380 values |
| Hidden layers | 128–128–128 |
| Advantage replay | 10 million entries **per player**, reset each iteration |
| Average-policy replay | 10 million entries, reservoir sampling |
| Critic replay | 10 million entries, circular retention |
| Traversals | 10,000 per player per iteration, divided across eight workers |
| Advantage fitting | 750 configured updates per player |
| Critic fitting | Exactly 10,000 updates per player |
| Average-policy fitting | 5,000 updates from fresh weights and optimiser |
| Minibatches | 2,048 |
| Optimiser | Adam, learning rate 0.001 |
| Discounting / averaging | alpha = 2.3, gamma = 2 |
| Exploration | epsilon = 0.6 |
| Cumulative-advantage reinitialisation | Disabled; preserve weights and optimiser |
| Periodic evaluation during training | Disabled (`evaluation_frequency=0`) |
| Playable-policy checkpoints | Every six active hours through 72 hours |

PDCFR+ uses its predictive instantaneous-regret network and reinitialises that
network each iteration (`reinitialize_imm_regret_networks=True`). Its alpha of
2.3 distinguishes this algorithm configuration from Experiment 11's DCFR+ alpha
of 2.0.

The new replication factory applies the paper's discount denominator offset of
**1**, rather than the inherited DCFR+ implementation's 1.5, and runs exactly
the configured number of critic updates rather than an inclusive loop that
adds one. These choices are scoped to the new experiment path. The average
policy uses iteration-weighted probability MSE, and checkpoint fitting restores
the learner's random-number state.

The authors used **100 million sampled episodes**. Our authorised stopping
rule is 72 active hours, so this is a replication of their configuration with a
different compute budget, not a claim to reproduce their exact trajectory or
sample count. Record episodes, iterations, nodes and active hours together;
report whether 100 million episodes were reached. The 72-hour policy is the
primary endpoint. Frozen 24-, 48- and 72-hour policies can be evaluated
separately against the shared five-rule-agent suite, with results by training
seed and opponent.

## Eight-worker execution and timing

Each player iteration broadcasts a frozen network snapshot to eight
single-threaded workers. Each collects **1,250 traversals**, for 10,000 in total.
The learner waits for all workers, validates all rows, merges in worker-ID
order and performs fitting centrally before proceeding to the next player.
Replay retention is centralised; worker staging does not sample or discard
rows. Worker seeds use the established
`SeedSequence(run_seed,5102026,worker_id,iteration,player)` contract. Parallel
random streams differ from serial upstream execution even when the learning
rules are preserved.

Active time includes snapshot distribution, collection, validation, merging,
and regret/critic fitting. It excludes Ray startup, checkpoint policy fitting,
checkpoint persistence/validation, uploads and downtime. Stop at the first
completed outer iteration after 72 hours; record the overshoot. The operational
task ceiling is **120 wall-clock hours**, not an additional training budget.
Recovery states are written every 12 active hours and at completion, retaining
the latest two recovery states plus the final archive. Local and remote cleanup
is scoped to recovery-state retention; remote pruning is confined to that
worker's recovery prefix. All playable policy checkpoints are retained.

## Lossless replay storage and memory

The model still receives the original raw vectors. Only replay storage packs
binary feature values into bits (`binary_packbits_little_v1`). Validate values
are binary on insertion, use little-endian bit order, and unpack sampled rows
back to exactly the original float32 values. Targets, masks, iteration weights,
actions, player IDs, terminal flags and rewards retain their established data
types and values. This does not enable the structured or richer AE features.

At the full 10-million-entry capacity, the array allocation is:

| Replay array group | Bytes per row | Total bytes |
|---|---:|---:|
| Player 0 advantage | 24 packed features + 12 targets + 12 masks + 4 iteration weight = 52 | 520,000,000 |
| Player 1 advantage | 52 | 520,000,000 |
| Average policy | 52 | 520,000,000 |
| Critic | 48 current-history + 48 next-history + 48 integer fields + 4 reward = 148 | 1,480,000,000 |
| **All replay arrays** | **304 across four buffers** | **3,040,000,000 = 2.831 GiB** |

The critic's next-player information state is recovered exactly from the
appropriate half of its next-history vector. The six int64 fields comprise the
action, three legal-action masks, next player and terminal flag. Policy plus
critic storage alone is 2,000,000,000 bytes (1.863 GiB); advantage replay resets
rather than retaining all iterations.

**Use 16 vCPUs and 32 GiB RAM per seed** (`n2-custom-16-32768`), with a
30,000 MiB Batch allocation, eight learner threads and a 100 GiB `pd-balanced`
boot disk. All four fully populated replay arrays occupy 2.831 GiB; workers
have bounded staging, and the Ray object store is capped at 2 GiB. Existing
checkpoint code writes array slices and reloads memory-mapped columns in
chunks. Networks, optimisers, fit caches, staging, process overhead and file
cache still require additional memory.

This is an allocation estimate, **not a measured peak for the new 32 GiB VM**.
The previous rich-feature experiment's approximately 12.2 GiB whole-job peak
provides context, not proof of this new workload's peak. Validate a full-capacity
allocation through collection, fitting, checkpoint save and restore, including
actually touching allocated pages and measuring whole-job memory. Preserve
headroom and investigate unexpected whole-replay expansion; 64 GiB remains a
fallback if the full-capacity memory check requires it. There is **no throughput
benchmark gate** and no basis here for provisioning 128 GiB.

## Compute location, storage and cost

New compute runs in **`praxis-citron-391817` / `us-central1`**, using
`fhp-vr-deep-runner@praxis-citron-391817.iam.gserviceaccount.com`. Outputs use
`gs://praxis-citron-391817-fhp-vr-deep-results`, whose regional location was
verified as **`europe-west1`**. Recheck bucket metadata before launch; compute
region does not determine bucket location.

Official on-demand USD rates checked on 20 December 2026 are:

| Allocation, per seed | Hourly compute | 216 VM-hours: three seeds x 72 active hours |
|---|---:|---:|
| Custom 16 vCPUs / 32 GiB | $0.673428 | $145.46 |
| `n2-standard-16`, 64 GiB | $0.776944 | $167.82 |
| `n2-highmem-16`, 128 GiB | $1.048112 | $226.39 |

The custom calculation is `16 x $0.03319155 + 32 x $0.00444885` per hour.
These component prices **already include the 5% custom-machine premium**.
Compared with 64 GiB, 32 GiB saves about $22.36 (13.3%) per experiment; compared
with 128 GiB, it saves about $80.93 (35.7%). The two new experiments together
would require 432 active VM-hours, approximately $290.92 compute-only at
32 GiB. These are estimates, not spending caps: actual billing also includes
operational and checkpoint time, disks, storage, network and applicable taxes,
and may reflect account discounts.

Sources: [official N2 custom and standard prices](https://cloud.google.com/products/compute/pricing/general-purpose?hl=es-419),
[official N2 high-memory prices](https://cloud.google.com/products/compute/pricing/general-purpose?hl=en),
and [custom-machine pricing and supported shapes](https://docs.cloud.google.com/compute/docs/instances/creating-instance-with-custom-machine-type?hl=en).

## Worker entry point

From the repository root, after installing its pinned dependencies:

```sh
python -m experiments.fhp.exp12_vr_deep_pdcfr_paper_72h.run worker --output-root /path/to/experiment-output --task-index 0
```

Use task indices 0, 1 and 2 for the independent seeds. The worker command is a
local/process entry point, not itself a Google Cloud Batch submission. The tiny
smoke configuration uses 128-row buffers, minibatches of two, two fitting steps,
16 traversals and a one-layer width-eight network; its compressed checkpoint
clock and output must be marked as smoke, never reported as production results.

## Google Cloud Batch launch

Run from a checkout of the pushed experiment commit with authenticated gcloud.
The submitting machine needs Python 3 and gcloud; Batch installs the pinned
training dependencies. Each submission runs correctness tests and a tiny real
Ray smoke, then all three seed VMs and aggregation. No throughput benchmark is
run. The cloud controller continues after the submitting terminal disconnects.

```sh
export PROJECT_ID="praxis-citron-391817"
export REGION="us-central1"
export BUCKET="gs://praxis-citron-391817-fhp-vr-deep-results"
export SA_EMAIL="fhp-vr-deep-runner@${PROJECT_ID}.iam.gserviceaccount.com"
export REPO_REF="$(git rev-parse HEAD)"
export RUN_ID="vr12-paper72-$(date -u +%Y%m%d-%H%M%S)"
python3 gcp/exp12_vr_deep_pdcfr_paper_72h_batch.py dry-run
python3 gcp/exp12_vr_deep_pdcfr_paper_72h_batch.py run
```

Use `status` instead of `run` with the same environment to inspect the jobs.
Outputs are written beneath `${BUCKET}/${RUN_ID}/`. The launch preflight checks
the bucket's region independently of the compute region.
The launcher rejects stale project, bucket or service-account settings from
another project before making cloud requests.
