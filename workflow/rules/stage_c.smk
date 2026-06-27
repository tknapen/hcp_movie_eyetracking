# Stage C — offline replication + normative trace (skeleton). See docs/PLAN.md Stage C.


rule stage_c_normative:
    # Per-movie normative "where people look" trace (C̄) + the C-vs-C̄ ceiling.
    output:
        "data/processed/derivatives/stageC/normative/movie-{movie}_normative.parquet",
    # TODO: script: salvage truncated runs -> parse offline -> build_normative
    #       (src/hcpet/offline.py)
    shell:
        "echo 'Stage C not yet implemented — see src/hcpet/offline.py' && false"
