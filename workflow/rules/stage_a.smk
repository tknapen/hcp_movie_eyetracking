# Stage A — in-scanner EyeLink (skeleton). See docs/PLAN.md Stage A.
# TODO(tknapen, 2026-06): wire script: directives to src/hcpet/eyelink.py once implemented.


rule stage_a_gate0_summary:
    # Cheap Gate-0 usability triage from HCP *_eyetrack_summary.csv (runnable now).
    output:
        "data/generated/gate0_summary.tsv",
    shell:
        "python -m hcpet.cli gate0-summary {config[paths][hcp_raw_root]} --out {output}"


rule stage_a_usability_table:
    # The contract defining the deepMReye leave-subjects-out split.
    output:
        "data/processed/derivatives/stageA/usability_table.tsv",
    # TODO: script: "../../src/hcpet/eyelink.py" (ingest -> parse/align -> clean -> QA)
    shell:
        "echo 'Stage A not yet implemented — see src/hcpet/eyelink.py' && false"
