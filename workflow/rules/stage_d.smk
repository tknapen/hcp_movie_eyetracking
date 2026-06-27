# Stage D — fMRI analyses (skeleton). See docs/PLAN.md Stage D.
# Aim 1 (validation + released BIDS derivative) is the `rule all` target.


rule stage_d_release:
    # Aim 1: cross-method validation + the fused, released BIDS gaze derivative.
    input:
        usability="data/processed/derivatives/stageA/usability_table.tsv",
        deepmreye="data/processed/derivatives/stageB/deepmreye",
        normative=expand(
            "data/processed/derivatives/stageC/normative/movie-{movie}_normative.parquet",
            movie=list(config["hcp_runs"]),
        ),
    output:
        "data/processed/derivatives/hcpet-gaze/dataset_description.json",
    # TODO: script: cross_method_metrics + baselines + fuse_sources + BIDS export
    #       (src/hcpet/validate.py, src/hcpet/gaze.py)
    shell:
        "echo 'Stage D aim 1 not yet implemented — see src/hcpet/validate.py' && false"


rule stage_d_nuisance_isc:
    # Aim 2 (MVP fMRI result): delta-ISC after eye-movement regression.
    output:
        "data/processed/derivatives/stageD/aim2_delta_isc.parquet",
    shell:
        "echo 'Stage D aim 2 not yet implemented — see src/hcpet/nuisance.py' && false"
