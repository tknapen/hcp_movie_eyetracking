# Notebooks

Marimo notebooks (`.py`) — thin orchestration only (lab-conventions/rules/notebooks.md):
import, call a function from `src/hcpet/`, display. Reusable logic lives in `src/`.

- `01_gate0_triage.py` — Gate-0: HCP usability triage + eyeball-FOV pre-filter.

Edit one with `just notebook 01_gate0_triage`. Outputs go to `data/generated/`.

`archive/` holds the legacy Jupyter notebooks from the original `eyetracking_experiment`
repo (`cili`-based), kept for reference. Migrate to marimo with
`marimo convert archive/<name>.ipynb -o <name>.py` and lift logic into `src/hcpet/`.
