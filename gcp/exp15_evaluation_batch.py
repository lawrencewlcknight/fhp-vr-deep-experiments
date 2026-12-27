#!/usr/bin/env python3
"""Launch or resume the two Experiment 15 PDCFR+ cohorts on one Batch VM."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.fhp.exp15_vr_deep_pdcfr_evaluation import protocol
from gcp import exp14_evaluation_batch as batch


def main(argv=None):
    batch.main(argv, spec=protocol)


if __name__ == "__main__":
    main()
