from exp1_vr_deep_pdcfr_24h_batch import main
from paper_replication_batch import specification

EXPERIMENT = specification(12, "pdcfr")

if __name__ == "__main__":
    main(experiment=EXPERIMENT)
