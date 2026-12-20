"""Continue frozen Experiment 8 learning with exact mixed replay storage."""

from copy import deepcopy
import math
import os
import re

from experiments.fhp.exp8_vr_deep_rich_ae_48h import config as baseline
from fhp_vr_deep.io_utils import canonical_sha256
from .source import SOURCE_COMMIT, SOURCE_RUN_ID, SOURCE_URI
from .packed_replay import FEATURE_ENCODING, FEATURE_SPECS

EXPERIMENT_ID = 13
EXPERIMENT_NAME = "exp13_fhp_vr_deep_rich_ae_72h"
ALGORITHM_ID = "rich_ae_vr_deep_pdcfr_plus_72h"
ALGORITHM_LABEL = "VR-DeepPDCFR+ (rich AE, continued from 48 to 72 hours)"
BASELINE_COMMIT = SOURCE_COMMIT
SEEDS, THREADS = baseline.SEEDS, baseline.THREADS
REFERENCE_VM = deepcopy(baseline.REFERENCE_VM)
REFERENCE_VM.update(machine_type="n2-custom-16-16384", cpu_milli=16000, memory_mib=15360)
TRAINING_CONFIG = deepcopy(baseline.TRAINING_CONFIG)
CONFIG_SHA256 = canonical_sha256(TRAINING_CONFIG)
START_HOURS, TARGET_HOURS = 48, 72
ADDITIONAL_HOURS = TARGET_HOURS - START_HOURS
CHECKPOINT_HOURS = (54, 60, 66, 72)
CHECKPOINT_SECONDS = tuple(hour * 3600 for hour in CHECKPOINT_HOURS)
TRAIN_MAX_SECONDS = 48 * 3600


def driver_commit(*, required=False):
    value = os.environ.get("EXP13_DRIVER_COMMIT")
    if (required or value is not None) and (not value or not re.fullmatch(r"[0-9a-f]{40}", value)):
        raise ValueError("EXP13_DRIVER_COMMIT must identify the full pushed experiment-driver commit")
    return value


def smoke_config():
    return baseline.smoke_config()


def task_name(index):
    if index not in range(len(SEEDS)):
        raise ValueError("Task index must be 0, 1 or 2")
    return f"task_{index:03d}_{ALGORITHM_ID}_seed_{SEEDS[index]}"


class RunSpec:
    """Production thresholds are cumulative; smoke uses measured tiny source time."""

    EXPERIMENT_NAME = EXPERIMENT_NAME
    ALGORITHM_ID = ALGORITHM_ID
    ALGORITHM_LABEL = ALGORITHM_LABEL
    BASELINE_COMMIT = BASELINE_COMMIT
    SEEDS, THREADS = SEEDS, THREADS
    task_name = staticmethod(task_name)

    def __init__(self, *, smoke_source_active_seconds=0.0):
        value = float(smoke_source_active_seconds)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid smoke source active time")
        self.smoke_source_active_seconds = value

    def schedule(self, smoke=False):
        return tuple(dict(checkpoint_id=f"time_{hour:02d}h", checkpoint_target_hours=hour,
                          checkpoint_target_seconds=(self.smoke_source_active_seconds + (i + 1) * .001
                                                     if smoke else hour * 3600))
                     for i, hour in enumerate(CHECKPOINT_HOURS))

    def contract(self, smoke=False):
        result = baseline.contract(smoke)
        cfg = smoke_config() if smoke else deepcopy(TRAINING_CONFIG)
        result.update(
            experiment_id=EXPERIMENT_ID, experiment_name=EXPERIMENT_NAME,
            algorithm_id=ALGORITHM_ID, algorithm_label=ALGORITHM_LABEL,
            baseline_experiment=baseline.EXPERIMENT_NAME, baseline_commit=BASELINE_COMMIT,
            single_intended_change="continue_exp8_to_72_hours_with_lossless_mixed_replay_storage",
            reference_vm=deepcopy(REFERENCE_VM), baseline_reference_vm=deepcopy(baseline.REFERENCE_VM),
            training_config=cfg, training_config_sha256=canonical_sha256(cfg),
            checkpoint_schedule=list(self.schedule(smoke)), start_hours=START_HOURS,
            target_hours=TARGET_HOURS, additional_nominal_hours=ADDITIONAL_HOURS,
            resume_run_id=SOURCE_RUN_ID if not smoke else "local-exp8-smoke",
            continuation_source_uri=SOURCE_URI if not smoke else None,
            learner_commit=SOURCE_COMMIT, driver_commit=driver_commit(),
            initialisation="complete_exp8_state_continuation" if not smoke else "tiny_exp8_state_restart_smoke",
            primary_endpoint_hours=TARGET_HOURS,
            artifact_retention="new_54_60_66_72_hour_policies_and_final_full_training_state",
            final_state_schema="fhp_vr_ray_training_state_v1",
            training_clock="cumulative active solver time; excludes Ray startup, source loading, downtime, "
                           "checkpoint policy fitting, persistence, validation and uploads",
            training_counter_scope="cumulative_source_and_continuation",
            wall_clock_scope="continuation_segment_only",
            smoke_source_active_seconds=self.smoke_source_active_seconds if smoke else None,
            inference="continuation of the same three Experiment 8 seeds, not three new independent seeds")
        result["replay_storage"].update(
            feature_encoding=FEATURE_ENCODING, learner_feature_dtype="float32",
            continuous_feature_storage="verbatim_float32_bytes",
            feature_storage={str(count): dict(spec) for count, spec in FEATURE_SPECS.items()},
            migration="streamed_from_verified_original_dense_state_without_loss_or_row_reordering")
        return result


def schedule(smoke=False):
    return RunSpec().schedule(smoke)


def contract(smoke=False):
    return RunSpec().contract(smoke)
