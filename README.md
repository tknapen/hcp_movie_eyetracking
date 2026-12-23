# hcpet — HCP 7T movie eye-tracking

Reconstruct eye-tracking for the Human Connectome Project (HCP) 7T movie-watching
dataset and use it in fMRI analyses. In-scanner EyeLink is usable in only ~half of
scans, so gaze is reconstructed three complementary ways and fused:

- **Stage A** — parse the in-scanner HCP EyeLink ASCII (`.asc`) recordings (the usable ~50%).
- **Stage B** — **deepMReye**: predict gaze from eyeball fMRI voxels, trained
  leave-subjects-out on the good-EyeLink subjects, to fill in the rest.
- **Stage C** — an **offline binocular replication** (21 subjects × 4 runs on the same
  movies) → a calibrated normative "where people look" reference per movie.
- **Stage D** — fMRI analyses: (1) cross-validate the three sources + release a BIDS
  gaze derivative; (2) gaze/saccade/blink/pupil confound regression; (3) spatial-attention
  encoding/decoding (pRF-style).

See [`docs/PLAN.md`](docs/PLAN.md) for the full staged roadmap, prerequisites, risk
register, and go/no-go gates, and [`docs/data_dictionary.md`](docs/data_dictionary.md)
for the canonical gaze representation.

## Status

Scaffolded skeleton. The units/coordinate contract (`geometry`, `gaze`) and the
Gate-0 feasibility tools are implemented; Stages A–D are specified stubs to be filled
in (look for `TODO(tknapen, ...)` / `raise NotImplementedError`).

## Quickstart (on the server, after cloning)

```bash
# 0. toolchain. If the server has neither uv nor just, one script installs both
#    (uv/pixi/just are self-contained static binaries — no root, no system Python;
#    uv downloads its own CPython):
bash scripts/bootstrap.sh          # add --pixi for the deepMReye/CUDA env
# ...or by hand:
#   curl -LsSf https://astral.sh/uv/install.sh | sh   # uv (no root, no python needed)
#   export PATH="$HOME/.local/bin:$PATH"
#   uv tool install rust-just                          # just (optional; raw cmds below work too)

# 1. environment (uv for Python; pixi for CUDA/HDF5/ANTs + the deepMReye env)
just sync                 # or: uv sync  (+ pixi install if using GPU)
just hooks                # install pre-commit

# 2. point at the data (read-only)
cp .env.example .env      # edit HCPET_HCP_RAW_ROOT / HCPET_OFFLINE_RAW_ROOT
mkdir -p data/{raw,processed,generated} results/{figures,tables} logs

# 3. quality gate
just check

# 4. Gate-0 feasibility (cheap; do these first — see docs/PLAN.md)
#    With no argument these use HCPET_HCP_RAW_ROOT from .env (edit .env first).
just gate0-summary                 # HCP usability triage (eyefrac/TRcount)
just gate0-fov                     # eyeball-FOV coverage check on MOVIE EPIs
#    ...or pass an explicit path/glob:
just gate0-summary /path/to/HCP_movie_unprocessed

# 5. pipeline (Snakemake)
just pipeline-dry         # show the DAG
just pipeline             # run locally
just pipeline-slurm       # submit to SLURM
```

deepMReye runs in its own environment:

```bash
pixi run -e deepmreye python -m hcpet.deepmreye --help
```

### Without `just`

`just` only shells out to `uv`/`snakemake`, so every recipe has a raw equivalent if you
can't install it:

```bash
uv sync                                              # just sync
uv run ruff check --fix && uv run ruff format \
  && uv run ty check src && uv run pytest \
  && uv run marimo check --strict notebooks/*.py     # just check
uv run hcpet gate0-summary "$HCPET_HCP_RAW_ROOT"     # just gate0-summary ...
uv run hcpet gate0-fov "<glob of EPIs>"              # just gate0-fov ...
uv run snakemake -n                                  # just pipeline-dry
uv run snakemake --cores 8                           # just pipeline
```

See the [`justfile`](justfile) for the full list.

## Layout

```
src/hcpet/      installable package (geometry, gaze, io, eyelink, deepmreye, offline, validate, ...)
configs/        project + per-cohort geometry + QA + deepMReye config (pydantic-loaded)
workflow/       Snakemake rules (stage_a..d) + SLURM profile
notebooks/      marimo .py (thin); archive/ holds the legacy .ipynb
experiment/     PsychoPy/exptools2 offline acquisition code (Stage C)
tests/          pytest (incl. the cross-cohort geometry round-trip guard)
docs/           PLAN.md, data_dictionary.md
data/{raw,processed,generated}/   raw read-only; all gitignored
lab-conventions/                   git submodule (git submodule update --init)
lab-style/                         vendored snapshot
```

## Conventions

This repo follows the lab conventions and style (the `lab-conventions/` submodule and
`lab-style/`; see [`CLAUDE.md`](CLAUDE.md)). uv + pixi for environments, `src/` layout,
Snakemake pipelines, marimo notebooks, ruff + ty, `just` for commands.

## License

MIT — see [`LICENSE`](LICENSE).
