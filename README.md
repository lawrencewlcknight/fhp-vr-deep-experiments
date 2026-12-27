# FHP VR-Deep Experiments

## Shared policy evaluation

FHP snapshots are evaluated through the sibling `fhp-evaluation-suite`, not
through an algorithm-specific copy. The adapter is
`fhp_vr_deep.evaluation_adapter`. Install it from this directory with
`python -m pip install -e ../../fhp-evaluation-suite`; then run
`fhp-evaluate benchmark SNAPSHOT --deals 10000 --seed 2026` or
`fhp-evaluate lbr SNAPSHOT --deals 1000 --seed 2026`.

Those generic CLI commands apply to raw-input snapshots. For Experiment 2's
encoded snapshots, use `fhp_vr_deep.evaluation_adapter.evaluate_checkpoint` or
its `load_policy_for_evaluation` function with the shared evaluators. The native
versioned loader correctly handles both representations; the generic suite
loader currently assumes raw OpenSpiel inputs.

The benchmark uses both-seat duplicate deals and corrected LooseAggressive
bands `(-300,-100)`. LBR is reported as a lower bound, not exact exploitability.

This is a clean, standalone repository for VR-Deep experiments on two-player
flop hold'em poker (FHP). Its layout and result contracts follow the Leduc
`escher-architecture` repository, while the game definition is identical to the
existing canonical FHP Deep CFR repository in this workspace.

The repository supports both released VR-Deep variants:

- VR-DeepDCFR+;
- VR-DeepPDCFR+.

## Current status

**Experiment 13: prepared continuation of Experiment 8** resumes the three
completed rich-AE VR-DeepPDCFR+ seeds from their saved 48-hour training states
and trains to 72 cumulative active hours, with new 54/60/66/72-hour policies.
It preserves the historical learning rules, rich AE inputs, 64–64–64 networks
and eight traversal workers. Lossless packing of binary feature prefixes
reduces full replay storage from 6.244 to 2.883 GiB. Compute uses
`n2-custom-16-16384` (16 vCPUs / 16 GiB) in Praxis `us-central1`, with results in
its regional `europe-west1` bucket. A full-capacity cloud memory gate must pass
before production training. See
[the source pins, continuation contract and launch commands](experiments/fhp/exp13_vr_deep_rich_ae_72h/README.md).

**Experiments 11 and 12: prepared paper-configuration replications** use raw FHP
inputs, 128–128–128 networks, 10-million-entry replay capacities and lossless
binary replay packing. Each variant is configured for three fresh 72-active-hour
seeds with eight traversal workers on a 16-vCPU / 32-GiB custom N2 VM in
`praxis-citron-391817` / `us-central1`, with its VR-Deep results bucket in
`europe-west1`. These are
prepared experiments, not completed results. See
[VR-DeepDCFR+](experiments/fhp/exp11_vr_deep_dcfr_paper_72h/README.md) and
[VR-DeepPDCFR+](experiments/fhp/exp12_vr_deep_pdcfr_paper_72h/README.md).

**Experiment 7: VR-Deep 24h versus 48h evaluation** compares all three paired
Experiment 6 trajectories using head-to-head play, rule agents, LBR and a
remaining-round strategic audit. Final UCV Experiment 38 policies are included
only on common strategic positions; SD-CFR is excluded. One Batch submission
runs two resumable CPU tasks. See
[the protocol and launch guide](experiments/fhp/exp7_vr_deep_24h_48h_evaluation/README.md).

**Final 48-hour three-way evaluation** compares SD-CFR Exp6, UCV-ESCHER Exp16
and VR-Deep Exp6 at their prespecified 48 active-hour endpoints. It uses all
nine cross-seed cells for each pair, a shared rule-agent panel, a separate
pilot-first strategic-position audit (known game states), no LBR, and no
node-matched endpoint. See the
[protocol and cloud launch guide](experiments/fhp/retrospective_threeway_48h_evaluation/README.md).

**Experiment 1: selected VR-DeepPDCFR+ on FHP** trains seeds 0, 1 and 2 for
24 active hours each, on three separate `n2-standard-8` VMs. It retains playable
policies at 6, 12, 18 and 24 hours, without large full training-state archives.
A cloud smoke/equivalence gate precedes training and strict aggregation follows.
See [the experiment specification and launch instructions](experiments/fhp/exp1_vr_deep_pdcfr_24h/README.md).

**Experiment 2: lossless input representation** repeats that configuration and
budget with the exact UCV-ESCHER Experiment 2 encoder. It retains the same flat
64–64–64 networks and VR-Deep learning rules. See
[the encoder-transfer specification](experiments/fhp/exp2_vr_deep_lossless_24h/README.md).

**Experiment 3: larger VM, unchanged Experiment 2 learner** uses three
`n2-standard-16` VMs for the same 24 active hours and 6/12/18/24h checkpoints.
Eight fitting threads, sequential traversals, networks and learning settings
are unchanged. There is no performance evaluation or full-state continuation.
See [the VM-only specification and cloud smoke/full-run instructions](experiments/fhp/exp3_vr_deep_lossless_n2_standard16/README.md).

**Experiment 4: computation-thread profiling** compares 1, 2, 4, 8 and 16
threads on one `n2-standard-16`, using shared real replay, matched starting
states/minibatches and three timing repeats. It measures individual fits and
trace-controlled whole iterations, with no poker-performance evaluation.
See [the profiling protocol and cloud smoke/full-run instructions](experiments/fhp/exp4_vr_deep_thread_profile/README.md).

**Experiment 5: eight Ray traversal workers** compares against Experiment 3
on the same VMs, with the same three seeds, 24-hour budget and six-hour
checkpoints. Only traversal collection is parallelized; central fitting keeps
eight threads and unchanged learning settings. No performance evaluation is
run. See [the Ray experiment and smoke/full-run guide](experiments/fhp/exp5_vr_deep_ray8/README.md).

**Experiment 6: 48-hour Ray training** extends Experiment 5 without changing its
learning settings. Three seeds retain six-hour policy checkpoints through 48
hours and save a complete, verified final training state for later continuation.
No policy evaluation is run. See [the full run and continuation guide](experiments/fhp/exp6_vr_deep_ray8_48h/README.md).

The original two-algorithm Leduc-to-FHP transfer experiment is retained under
the `archieved_` prefix; it is not the active Experiment 1.

Archived Experiment 1 retains the approved transfer configuration for both
VR-Deep variants and paired seeds. To explicitly rerun the archived study:

```bash
python -m experiments.fhp.archieved_exp1_leduc_config_transfer.run
```

The full training, evaluation, smoke-test, GCP Batch, split-job, recovery, and
output contracts are documented in
`experiments/fhp/archieved_exp1_leduc_config_transfer/README.md`.

For one-time Google Cloud setup and the complete step-by-step Batch workflow,
see `docs/GCP_BATCH_EXPERIMENTS.md`.

## Canonical FHP contract

`fhp_vr_deep/game.py` contains the exact OpenSpiel `universal_poker`
parameters used by `fhp-poker-deep-cfr-experiments` at commit `539c05b`:

- two players, two rounds, two private cards, and a three-card flop;
- 13 ranks and four suits;
- blinds `50 100`, fixed raises `100 100`, and at most three raises per round;
- first players `1 2` in the OpenSpiel ACPC parameter convention.

Contract tests pin the complete parameter dictionary and the observed OpenSpiel
game shape so the variant cannot drift silently.

## Analysis contract

FHP's tree is too large for the exact tabular exploitability evaluation used
during Leduc training. This repository therefore retains the same experiment
identity, seed pairing, node/time accounting, CSV/JSON manifests, aggregation,
mean/standard-error reporting, and plot conventions, while policy quality is
measured by sampled, seat-swapped head-to-head play between reloadable policy
snapshots. See `docs/ANALYSIS_CONVENTIONS.md`.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -e .
pytest
```

## Provenance

The VR-Deep implementation is adapted from `rpSebastian/DeepPDCFR` commit
`9f156c9fcdac7f8c9bd0debf94c9432d222858d3`, with the correctness corrections
already audited in the Leduc ESCHER-architecture repository. Full details and
the upstream licensing caveat are in `vr_deep_cfr/UPSTREAM.md`.

## VR-Deep retrospective evaluation

Compare Experiments 1–3 using the shared evaluation suite: all-seed rule-agent,
direct and temporal head-to-head play, with a separately cost-gated final-policy
LBR stage. See [the protocol and GCP smoke/full instructions](experiments/fhp/retrospective_exp1_exp2_exp3_evaluation/README.md).

## Experiment 8: rich AE matched-input confirmation

Three fresh 48-active-hour VR-DeepPDCFR+ runs (seeds 0/1/2), using the exact
UCV Experiment 38 AE features and the selected Experiment 6 learning recipe.
UCV is reused as a historical reference. See the [experiment contract and launch
instructions](experiments/fhp/exp8_vr_deep_rich_ae_48h/README.md).

## Experiment 14 — FHP duration and three-way evaluation

Evaluate Experiment 11 against five rule agents and its earlier checkpoints,
then play all three pairings of Experiments 11, 12 and 13 at 24, 48 and 72 hours.
The [protocol and Batch instructions](experiments/fhp/exp14_vr_deep_evaluation/README.md)
cover the frozen sources, local smoke test, cloud launch, recovery and reports.

## Experiment 15 — VR-DeepPDCFR+ training duration

Repeat Experiment 14 Studies A and B separately for Experiment 12 (raw inputs)
and Experiment 13 (rich AE inputs). Each configuration plays the five rule
agents and its own earlier checkpoints across three seeds. See the
[protocol and Batch instructions](experiments/fhp/exp15_vr_deep_pdcfr_evaluation/README.md)
for the 36 frozen policies, 28.8 million hands and separate reports.
