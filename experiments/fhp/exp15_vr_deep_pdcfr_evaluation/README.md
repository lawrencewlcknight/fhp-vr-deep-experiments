# Experiment 15 — VR-DeepPDCFR+ training duration on FHP

Repeat [Experiment 14](../exp14_vr_deep_evaluation/README.md) Studies A and B
independently for the raw and rich AE configurations. The question for each is
whether the last 24 hours of training improved the frozen average policy. No
training, policy selection or cross-configuration matches are part of this job.
The matched-time three-way comparison remains in Experiment 14 Study C.

## Checkpoints

Each row uses seeds 0, 1 and 2. Hours refer to active training time. The
[pinned policy inventory](policies.json) includes actual elapsed seconds,
episodes, iterations, nodes, source URIs and checksums.

| Configuration | Source run | Checkpoint hours | Policies |
|---|---|---|---:|
| 12 · Raw OpenSpiel | `vr12-paper72-20261220-131651` | 12, 24, 36, 48, 60, 72 | 18 |
| 13 · Rich AE before continuation | `vr8-rich48-20261101-234215` | 12, 24, 36, 48 | 12 |
| 13 · Rich AE after continuation | `vr13-rich72-20261220-164750` | 60, 72 | 6 |

The runner checks 36 average-policy files, nine training manifests and two
seed summaries. It verifies the Experiment 8 to 13 continuation for each seed
against the original 48-hour training state. All 24-, 48- and 72-hour policies
must match Experiment 14. Replay buffers and training states stay in storage.

## Workload

| Study | Matchups per configuration | Duplicate pairs per matchup | Hands per configuration |
|---|---:|---:|---:|
| A · Five rule agents | 45 | 10,000 | 900,000 |
| B · Later vs earlier | 135 | 50,000 | 13,500,000 |
| Total | 180 | | 14,400,000 |

Both configurations together play **360 matchups, 14,400,000 duplicate pairs
and 28,800,000 scored hands**. Each pair uses the same deal with seats swapped.
Net payoffs are in milli-big-blinds per hand (mbb/hand). The
[protocol](protocol.py) takes the A and B matchups from the pinned Experiment 14
schedule and assigns a distinct `vr15-v1` stream to each configuration.
The expanded schedule is saved with each report.

### Study A · Rule agents

Play the 24-, 48- and 72-hour policies against Candid Statistician, Loose
Aggressive, Loose Passive, Tight Passive and Tight Aggressive. Within each
configuration, seed and opponent, reuse deal and action streams across hours.
Compute paired changes before aggregation. Weight opponents and seeds equally.
Report all three time differences. **The primary comparison is the 72h minus
48h suite score.**

### Study B · Checkpoint matches and policy stability

Play all 15 chronological pairs of the six checkpoints. Average the nine
seed pairings equally and report the full 3 × 3 matrix, the three same-seed
predecessor matches and the six other pairings. Positive payoffs favour the
later policy. **The primary comparison is 72h against 48h.**

For each configuration, sample 100 decisions per seat from each Study A
matchup by independent random priority. Evaluate all 18 policies on those
same 9,000 positions. Preserve the exact network inputs as 190 packed bits
for raw policies or 231 little-endian float32 values for rich AE policies.
Report mean and 90th percentile total variation distance between legal action
distributions for each seed and checkpoint pair, overall and by betting round.

### Interpreting late training

Report conditional deal uncertainty separately from training-seed uncertainty.
The latter uses paired Student t intervals in A and 30,000 bootstrap draws in
B with the same trajectory weights on both sides of each matrix. Three seeds
provide limited evidence. Keep Experiment 14's 95% intervals and conservative
99% intervals for the four primary comparisons across both configurations.

Screen for a practical plateau only when both interval types fall inside
±10 mbb/hand for the suite change and the 72h vs 48h, 60h vs 48h and 72h vs 60h
matches. Use 99% bounds for the primary comparisons and 95% for the others.
Repeat at ±5 mbb/hand. Inspect policy change alongside these results.
Stable payoffs alone cannot establish Nash convergence or exact exploitability.

## Google Cloud Batch

The launcher packages the local code and verified shared suite from
`../../fhp-evaluation-suite` or `EVALUATION_SUITE_ROOT`. Use Python 3.11 and
authenticated gcloud. These checks build the job locally and verify the cloud
inputs without submitting a job.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/fhp_vr_deep/fhp-vr-deep-experiments
export PROJECT_ID=praxis-citron-391817
export REGION=us-central1
export BUCKET=gs://praxis-citron-391817-fhp-vr-deep-results
export SA_EMAIL="fhp-vr-deep-runner@${PROJECT_ID}.iam.gserviceaccount.com"
export RUN_ID="vr15-eval-$(date -u +%Y%m%d-%H%M%S)"
python3 gcp/exp15_evaluation_batch.py dry-run
python3 gcp/exp15_evaluation_batch.py preflight
```

Preflight checks the runner, the regional `europe-west1` bucket and the
47 required source objects. The VM verifies hashes. Quota and effective VM
permissions are checked only during execution.

To submit a paid run, use the same shell and save the printed run ID.

```bash
echo "$RUN_ID"
python3 gcp/exp15_evaluation_batch.py run
python3 gcp/exp15_evaluation_batch.py status
```

One standard `n2-custom-16-16384` VM in `us-central1` runs 16 single-threaded
workers with 16 GiB of RAM and a 50 GiB balanced disk. The task limit is
10 hours, including a scoring limit of nine hours per invocation to allow
for rich-feature play. Actual runtime may differ. An unscored
smoke plays two duplicate pairs per matchup (1,440 hands) before production.
For a separate paid smoke use `smoke-only` with a distinct ID.

The 2,880 production shards each cover 5,000 duplicate pairs. Completed shards
are copied periodically. Once an interrupted job has stopped, set `RUN_ID` to
the original value and run `python3 gcp/exp15_evaluation_batch.py resume`.
It reuses the original source archive and checks the cached results before
continuing. Completed production runs cannot be overwritten.

## Reports

Require `analysis/SUCCESS.json` with `experiment=15`, `smoke=false`,
`strength_evidence=true`, 2,880 shards and 28,800,000 hands. The receipt
includes checksums for both report folders. Download just the analysis tree
with the same environment.

```bash
gcloud storage ls "$BUCKET/$RUN_ID/analysis/SUCCESS.json" &&
  mkdir -p "cloud_outputs/$RUN_ID/analysis" &&
  gcloud storage rsync --recursive "$BUCKET/$RUN_ID/analysis" "cloud_outputs/$RUN_ID/analysis"
```

Start with `analysis_summary.md` and `summary.json`. The combined directory
also holds `matchups.csv`, `schedule.json` and `provenance.json`. Each of
`vr12/` and `vr13/` holds a separate report, training counts, benchmark scores,
paired changes, checkpoint matrices, policy stability, decision panel and four
figures. Smoke files and scoring caches are separate from this tree.

## Local verification

With `requirements-dev.txt` installed, run these commands from the repository root.

```bash
python3 -m pytest -q tests/test_exp14_evaluation.py tests/test_exp15_evaluation.py
python3 -m experiments.fhp.exp15_vr_deep_pdcfr_evaluation.run \
  --download --input outputs/vr15-input --output outputs/vr15-check --workers 4
```

The second command fetches just the pinned inputs and runs the unscored
smoke. With existing files, omit `--download`, use `--input` for a flat policy
directory and supply `--metadata cloud_outputs`. Full local scoring requires
`--production`. Keep input and output directories separate.
