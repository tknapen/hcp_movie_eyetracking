# Stage B — deepMReye (skeleton). Runs in the pixi `deepmreye` environment.
# See docs/PLAN.md Stage B. GO/NO-GO #1 (eyeball FOV) gates everything here.


rule stage_b_fov_check:
    # Gate-0 GO/NO-GO #1: eyeball-FOV pre-filter over a pilot of EPIs (analysis env).
    output:
        "data/generated/gate0_fov.txt",
    params:
        glob=lambda wc: f"{config['paths']['hcp_raw_root']}/**/unprocessed/7T/tfMRI_MOVIE*/*MOVIE*.nii.gz",
    shell:
        "python -m hcpet.cli gate0-fov '{params.glob}' | tee {output}"


rule stage_b_predict:
    # deepMReye-predicted gaze for all subjects (held-out folds / ensemble).
    output:
        directory("data/processed/derivatives/stageB/deepmreye"),
    # Runs in the deepMReye env; on HPC use a container instead:
    # conda: "../envs/deepmreye.yaml"   (or)   container: "docker://deepmreye/deepmreye"
    # TODO: script chain prepare -> labels -> train -> predict (src/hcpet/deepmreye.py)
    shell:
        "echo 'Stage B: run via `pixi run -e deepmreye ...` — see src/hcpet/deepmreye.py' && false"
