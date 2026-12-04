# Group-median deepMReye training — superseded

On 2026-12-04 this combined plan was split into two phases, at the PI's request:

1. `2026-12-04-gm-phase1-gaze-reference.md`: from the `.asc` files only. It builds the ground-truth gaze paths of the GOOD subjects, cleans them conservatively, runs the checks, resamples to TRs and takes the median across subjects, and it ends at a PI checkpoint.
2. `2026-12-04-gm-phase2-training.md`: folds, labels, deepMReye 0.5.0 fine-tuning and testing against each held-out subject's own Phase-1 path. It starts only after Phase 1 is signed off.
