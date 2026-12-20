"""Published FHP configuration with explicit 72-hour execution adaptations."""

from copy import deepcopy

from experiments.fhp.exp1_vr_deep_pdcfr_24h import config as baseline
from fhp_vr_deep.io_utils import canonical_sha256

EXPERIMENT_ID = 12
EXPERIMENT_NAME = "exp12_fhp_vr_deep_pdcfr_paper_72h"
ALGORITHM_ID = "paper_fhp_vr_deep_pdcfr_plus_ray8_72h"
ALGORITHM_LABEL = "VR-DeepPDCFR+ (paper FHP configuration, eight workers, 72h)"
BASELINE_COMMIT = "b6bccf1216b68a06a0df747970c213613501a029"
SEEDS = (0, 1, 2)
THREADS = 8
WORKER_COUNT = 8
CHECKPOINT_HOURS = tuple(range(6, 73, 6))
CHECKPOINT_SECONDS = tuple(h * 3600 for h in CHECKPOINT_HOURS)
SMOKE_SECONDS = tuple((i + 1) * 0.001 for i in range(len(CHECKPOINT_HOURS)))
ITERATION_SAFETY_CAP = 1_000_000
TRAIN_MAX_SECONDS = 120 * 3600
DEFAULT_PROJECT = "praxis-citron-391817"
DEFAULT_SERVICE_ACCOUNT = f"fhp-vr-deep-runner@{DEFAULT_PROJECT}.iam.gserviceaccount.com"
DEFAULT_REGION = "us-central1"
DEFAULT_BUCKET = f"gs://{DEFAULT_PROJECT}-fhp-vr-deep-results"
DEFAULT_BUCKET_LOCATION = "europe-west1"
REFERENCE_VM = dict(machine_type="n2-custom-16-32768", cpu_milli=16000,
                    memory_mib=30000, memory_gib=32,
                    boot_disk_gib=100, boot_disk_type="pd-balanced")
REPLAY_ENCODING = "binary_packbits_little_v1"

TRAINING_CONFIG = deepcopy(baseline.TRAINING_CONFIG)
TRAINING_CONFIG.update(
    num_layers=3, num_hiddens=128,
    advantage_buffer_size=10_000_000, ave_policy_buffer_size=10_000_000,
    baseline_buffer_size=10_000_000, evaluation_frequency=0,
    max_num_iterations=ITERATION_SAFETY_CAP,
    alpha=2.3, gamma=2.0, replication_variant="pdcfr_plus",
    replay_encoding=REPLAY_ENCODING,
)
TRAINING_CONFIG["reinitialize_imm_regret_networks"] = True
CONFIG_SHA256 = canonical_sha256(TRAINING_CONFIG)


def smoke_config():
    """Exercise all workers and fitters; these are not scientific results."""
    result = deepcopy(TRAINING_CONFIG)
    for name in ("advantage", "ave_policy", "baseline"):
        result[f"{name}_buffer_size"] = 128
        result[f"{name}_batch_size"] = 2
        result[f"{name}_network_train_steps"] = 2
    result.update(num_traversals=16, num_layers=1, num_hiddens=8)
    return result


def task_name(index):
    if index not in range(len(SEEDS)):
        raise ValueError("Task index must be 0, 1 or 2")
    return f"task_{index:03d}_{ALGORITHM_ID}_seed_{SEEDS[index]}"


def schedule(smoke=False):
    return tuple(dict(checkpoint_id=f"time_{h:02d}h", checkpoint_target_hours=h,
                      checkpoint_target_seconds=s)
                 for h, s in zip(CHECKPOINT_HOURS,
                                 SMOKE_SECONDS if smoke else CHECKPOINT_SECONDS))


def contract(smoke=False):
    training = smoke_config() if smoke else deepcopy(TRAINING_CONFIG)
    return dict(
        experiment_id=EXPERIMENT_ID, experiment_name=EXPERIMENT_NAME,
        algorithm_id=ALGORITHM_ID, algorithm_label=ALGORITHM_LABEL,
        baseline_experiment=baseline.EXPERIMENT_NAME, baseline_commit=BASELINE_COMMIT,
        is_smoke=bool(smoke), seeds=[0] if smoke else list(SEEDS),
        training_config=training, training_config_sha256=canonical_sha256(training),
        checkpoint_schedule=list(schedule(smoke)), reference_vm=deepcopy(REFERENCE_VM),
        default_compute_project=DEFAULT_PROJECT, service_account=DEFAULT_SERVICE_ACCOUNT,
        default_compute_region=DEFAULT_REGION, output_bucket=DEFAULT_BUCKET,
        output_bucket_location=DEFAULT_BUCKET_LOCATION,
        initialisation="fresh_from_scratch_no_warm_start", primary_endpoint_hours=72,
        checkpoint_boundary="first_completed_outer_iteration_after_threshold",
        training_clock="active solver time including snapshot/distribution/collection/validation/merge "
                       "and regret/critic fitting; excluding Ray startup, downtime, checkpoint policy "
                       "fitting, persistence, validation and uploads",
        seed_execution="parallel_batch_task_array_one_vm_per_seed",
        traversal_execution="eight_ray_actors_frozen_snapshot_per_player_barrier_before_fitting",
        parallel_traversal_workers=WORKER_COUNT, traversal_worker_threads=1,
        learner_threads=THREADS, central_fitting="serial_player_and_fitter_order",
        ray_version="2.51.2", ray_object_store_bytes=(256 * 1024**2 if smoke else 2 * 1024**3),
        collection_timeout_seconds=1800, actor_max_restarts=0, actor_max_task_retries=0,
        merge_order="ascending_worker_id_regret_then_policy_then_critic",
        traversal_rng="SeedSequence(run_seed,5102026,worker_id,iteration,player)",
        equivalence="paper_learning_rules_not_bitwise_same_sequential_sampling_stream",
        input_representation="raw_openspiel_information_state",
        input_dimensions=dict(player=190, critic=380),
        replay_storage=dict(
            encoding=REPLAY_ENCODING, packed_feature_dtype="uint8", bitorder="little",
            player_feature_bytes=24, critic_feature_bytes=48,
            continuous_dtype="float32", integer_dtype="int64",
            derive_critic_next_state=True, sampling="legacy_global_rng",
            conversion="validate_binary_then_pack; unpack_only_sampled_rows_to_exact_float32",
            full_capacity_bytes=(52 * (2 * training["advantage_buffer_size"]
                                       + training["ave_policy_buffer_size"])
                                 + 148 * training["baseline_buffer_size"]),
            calculation="52*(2*advantage_capacity+policy_capacity)+148*critic_capacity",
            capacity_semantics="10m_each_player_regret_plus10m_policy_plus10m_critic",
            changes_to_targets_masks_weights_rewards="none",
        ),
        paper_configuration=dict(
            source="https://arxiv.org/html/2511.08174v1",
            sections=["Head-to-Head Evaluation", "Appendix C"],
            priority="paper_over_released_default_yaml",
            sampled_episode_budget=100_000_000,
            actual_stopping_rule="72_active_training_hours_not_paper_episode_budget",
            dcfr_discount_denominator_offset=1.0,
            critic_updates_per_fit=training["baseline_network_train_steps"],
            critic_update_loop="exact_configured_count_not_inclusive_plus_one",
        ),
        checkpoint_policy_fitting="fresh_weights_and_optimizer_with_training_rng_restoration",
        periodic_evaluation="disabled_during_training; frozen_policies_evaluated_separately",
        frozen_prediction_cache="fit_local_cpu_only_with_first_minibatch_exact_check",
        artifact_retention="all_six_hour_policies_latest_two_recovery_states_and_final_archive",
        recovery_checkpoint_hours=12, local_recovery_states_retained=2,
        exact_exploitability=False, upstream=deepcopy(baseline.UPSTREAM),
        memory_validation="full_capacity_collect_fit_checkpoint_restore; no_throughput_gate",
    )
