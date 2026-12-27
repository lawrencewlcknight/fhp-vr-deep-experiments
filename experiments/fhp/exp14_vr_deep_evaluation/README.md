# Experiment 14 — FHP training duration and three-way policy evaluation

Use the [frozen schedule](schedule.json) to compare playable average policies from three
training seeds (0, 1, 2). All three studies use canonical FHP and sampled legal actions.
No policy is refitted or selected by its training loss.

| Study | Matchups | Duplicate pairs per matchup | Hands |
|---|---:|---:|---:|
| A · Experiment 11 against the five rule agents | 45 | 10,000 | 900,000 |
| B · Later against earlier Experiment 11 checkpoints | 135 | 50,000 | 13,500,000 |
| C · Three-way round robin at equal training hours | 81 | 100,000 | 16,200,000 |
| **Total** | **261** | **15,300,000 pairs overall** | **30,600,000** |

Each duplicate pair plays one deal twice with seats reversed. The reported payoff is the
average of the two results for the first policy in milli-big-blinds per hand (mbb/hand).
The conversion is 10 mbb per chip. Both seats are reported separately as well.

## Frozen policies

| Group | Source run | Hours | Number |
|---|---|---|---:|
| 11 · VR-DeepDCFR+ with raw inputs | `vr11-paper72-20261220-131644` | 12, 24, 36, 48, 60, 72 | 18 |
| 12 · VR-DeepPDCFR+ with raw inputs | `vr12-paper72-20261220-131651` | 24, 48, 72 | 9 |
| 13 · VR-DeepPDCFR+ with rich AE inputs | `vr8-rich48-20261101-234215` | 24, 48 | 6 |
| 13 · The same rich trajectories continued | `vr13-rich72-20261220-164750` | 72 | 3 |

The schedule records the original experiment and file for every checkpoint. It preserves
the approved revision 2 proposal, including the original proposal status field. Use
the run's completion receipt to determine scoring status. The evaluator checks all 36
binary hashes before loading individual policies, validates their 12 training manifests,
and verifies each 48-hour continuation against the two seed summaries. Only these 50
objects are fetched. No replay data, training states or VM images are inputs.

### A · Fixed opponents

Experiment 11 at 24, 48 and 72 hours plays Candid Statistician, Loose Aggressive,
Loose Passive, Tight Passive and Tight Aggressive. Within each seed and opponent the
same deal and action streams are used across hours. Differences are calculated per
duplicate pair before computing their conditional standard errors. Average equally
across opponents within seed, then across seeds. Report all three time differences.
The 72h minus 48h suite change is primary.

### B · Duration and policy stability

Play every chronological pair of the six checkpoints. Each of the 15 comparisons
averages all nine seed pairings. Positive values favour the later checkpoint. Also
report its own-trajectory predecessor average and the six cross-trajectory matchups.
The 72h vs 48h payoff is primary.

Sample 100 Experiment 11 decisions per seat from each Study A matchup by independent
random priorities. Merge the top priorities across shards to avoid overrepresenting
shards with fewer decisions. Retain the player's own information, public betting
history and legal actions. The raw 190-element observation uses little-endian packed
bits in hexadecimal. Apply all 18 Experiment 11 policies to the same 9,000 positions.
Report mean and 90th percentile total variation (half the sum of absolute differences
in action probabilities) for each trajectory and checkpoint pair, overall and by round.
This measures changes on the sampled panel. No extra scored hands are played.

### C · Matched-time round robin

Play **11 vs 12, 11 vs 13 and 12 vs 13** at each of 24, 48 and 72 hours. Average all
nine seed pairings per comparison with equal weights. All three 72h comparisons are
primary. Reverse entries in a configuration table are negatives of the original
payoffs. A cycle is identified from point estimates only. Inspect the uncertainty
before interpreting any ranking. These are comparisons at equal active time.
The configurations differ in actual episodes, discounting, representation, replay
capacity, network width or learner implementation. Feature effects cannot be isolated.

## Uncertainty and interpretation

Each shard uses the schedule's SHA-256 stream derivation. Deal and action draws follow
the shared suite's split stream order. Only Study A reuses streams across checkpoints.
The smoke namespace is separate. Shards and seat-swapped hands are never treated as
independent training runs.

- Conditional deal intervals use duplicate-pair dispersion and independent streams
  across cells. Study A uses paired seed differences and Student t intervals.
- Study B uses common trajectory weights at both horizons. Study C resamples rows and
  columns independently with weights shared across hours and comparisons for each
  configuration. Matched seed weights provide an additional sensitivity analysis.
  The fixed bootstrap seed is 140072 with 30,000 draws. Three trajectories give
  limited resolution. Deal and training-seed intervals are separate.
- Show 95% intervals plus 99% marginal intervals for the five primary comparisons
  (Bonferroni adjustment targeting 95% family coverage).
- For a practical plateau require both interval types inside ±10 mbb/hand for the
  rule-suite change from 48h to 72h and the 60h vs 48h, 72h vs 60h and 72h vs 48h
  matches. Use 99% intervals for primary comparisons and 95% otherwise. Repeat
  at ±5 mbb/hand. Inspect the action changes alongside these results. An interval
  spanning zero alone is inconclusive. This protocol cannot establish Nash
  convergence or exact exploitability.

## Google Cloud Batch

Launch from the VR-Deep repository root. The launcher uses the Python standard
library and authenticated gcloud. It bundles the local evaluator and native code
with the shared FHP suite pinned at `1949780a0ff7125452a2d043dfe6e63536726e74`.
The expected suite is at `../../fhp-evaluation-suite` relative to the repository.
Set `EVALUATION_SUITE_ROOT` to use an equivalent checkout elsewhere. The source archive
contains code, pins and schedule only. No repository push or Git credentials on
the VM are needed.

```bash
export PROJECT_ID=praxis-citron-391817
export REGION=us-central1
export BUCKET=gs://praxis-citron-391817-fhp-vr-deep-results
export SA_EMAIL=fhp-vr-deep-runner@praxis-citron-391817.iam.gserviceaccount.com
export RUN_ID="vr14-eval-$(date -u +%Y%m%d-%H%M%S)"
python3 gcp/exp14_evaluation_batch.py dry-run
python3 gcp/exp14_evaluation_batch.py preflight
```

The dry run only builds the job locally. Preflight is read-only and checks Batch
visibility, the runner account, the regional `europe-west1` bucket and source objects.
It cannot simulate effective IAM permissions or guarantee quota.

To submit a paid run using that environment, run the following once.

```bash
python3 gcp/exp14_evaluation_batch.py run
python3 gcp/exp14_evaluation_batch.py status
```

One standard-provisioned `n2-custom-16-16384` VM in `us-central1` runs 16 single-threaded
evaluation workers, with 15,360 MiB requested and a 50 GiB balanced disk. The six-hour
Batch limit includes setup, a smoke with two duplicate pairs per matchup, scoring
and uploads. Scoring is bounded to five hours per invocation. The smoke checks memory
where the OS exposes a cgroup peak. Its 1,044 hands are excluded from production.
For a separate paid smoke use `smoke-only` with a distinct run ID.

Each of the 3,060 production shards contains 5,000 duplicate pairs. The launcher
periodically copies completed shards and publishes receipts after the results.
If the job stops early, wait for it to terminate. Keep the same run ID and use
`python3 gcp/exp14_evaluation_batch.py resume` to reuse the original source archive,
job design and valid shards. Inconsistent inputs, cached results or code cause an
error. Reusing a completed production namespace is blocked.

Download the reports after checking for the production receipt.

```bash
gcloud storage ls "$BUCKET/$RUN_ID/analysis/SUCCESS.json" &&
  mkdir -p "cloud_outputs/$RUN_ID/analysis" &&
  gcloud storage rsync --recursive "$BUCKET/$RUN_ID/analysis" "cloud_outputs/$RUN_ID/analysis"
```

## Local verification

Use the repository's Python 3.11 environment with `requirements-dev.txt` installed.

```bash
python -m pytest -q tests/test_exp14_evaluation.py
python -m experiments.fhp.exp14_vr_deep_evaluation.run \
  --download --input outputs/vr14-input --output outputs/vr14-check --workers 4
```

The second command downloads only the 50 pinned objects and runs an unscored smoke.
For existing local inputs, omit `--download`, point `--input` at a directory with
the 36 original policy filenames and use `--metadata cloud_outputs`. The local runner
scores the full schedule only with `--production`. Keep inputs and output separate.

## Results

- `analysis/SUCCESS.json` records counts and report checksums. Require
  `smoke=false`, `strength_evidence=true`, 3,060 shards and 30,600,000 hands.
- `analysis_summary.md` and `summary.json` contain the main comparisons, rule results,
  checkpoint and configuration matrices, cycle flags and late-training assessment.
- `matchups.csv`, `training.csv`, `rule_scores.csv`, `rule_changes.csv`, `temporal.csv`
  and `algorithm.csv` contain individual and aggregate figures. The compressed
  `paired_rule_changes.npz` keeps all 45 ordered per-deal change vectors.
- `policy_stability.csv` and `decision_panel.jsonl` describe and preserve the sampled panel.
  Six PNG figures cover the benchmark, duration, stability, round robin and seed matrices.
- `schedule.json` and `provenance.json` preserve sources, code and runtime identity.
  The separate `smoke/` directory is only for functional checks. Scoring caches remain
  under `shards/` and can be omitted from an analysis download.
