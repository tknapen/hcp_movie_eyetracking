# data/ — three tiers (lab-conventions/reference/project-layout.md)

The subdirectories are **gitignored**; only this README is tracked. Create them on the
server with `mkdir -p data/{raw,processed,generated}` (the README quickstart does this).

- `raw/` — **READ-ONLY**. Never write here (enforced by `.claude/settings.json` deny
  rules). Symlink to the sources:
  - `data/raw/hcp` → `$HCPET_HCP_RAW_ROOT` (e.g. `/tank/shared/2021/visual/HCP_movie_unprocessed`)
  - `data/raw/offline` → the offline replication BIDS-raw tree (the old
    `eyetracking_experiment/data/bids`, re-homed)
- `processed/` — deterministic, pipeline-produced derivatives (Snakemake outputs,
  the released BIDS gaze derivative).
- `generated/` — AI/exploratory, disposable (Gate-0 tables, scratch).

Paths are configured via `.env` (`HCPET_*`) / `configs/project.yaml`. Large data is not
committed; on a fuller setup, version `data/` with DataLad (docs/PLAN.md, v2).
