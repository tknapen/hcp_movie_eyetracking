#!/usr/bin/env bash
# Bootstrap the toolchain on a fresh server that has NEITHER uv NOR just.
#
# uv and pixi are self-contained static binaries (no root, no pre-existing Python —
# uv downloads its own CPython). This installs them, then sets up the project env.
#
# Usage:
#   bash scripts/bootstrap.sh            # uv + just + `uv sync` (analysis env)
#   bash scripts/bootstrap.sh --pixi     # also install pixi (for the deepMReye/CUDA env)
set -euo pipefail

WANT_PIXI=0
[[ "${1:-}" == "--pixi" ]] && WANT_PIXI=1

# Make freshly-installed tools visible in this shell session.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
    echo ">> installing uv (static binary, no root)…"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
else
    echo ">> uv already present: $(command -v uv)"
fi

if ! command -v just >/dev/null 2>&1; then
    echo ">> installing just via uv…"
    uv tool install rust-just
else
    echo ">> just already present: $(command -v just)"
fi

if [[ "$WANT_PIXI" == 1 ]] && ! command -v pixi >/dev/null 2>&1; then
    echo ">> installing pixi (for the deepMReye/CUDA env)…"
    curl -fsSL https://pixi.sh/install.sh | sh
    export PATH="$HOME/.pixi/bin:$PATH"
fi

echo ">> uv sync (downloads a managed Python if needed, installs the analysis env)…"
uv sync

# Project scaffolding the gitignored tiers need.
mkdir -p data/raw data/processed data/generated results/figures results/tables logs
[[ -f .env ]] || { cp .env.example .env; echo ">> wrote .env from .env.example — edit HCPET_* paths"; }

cat <<'EOF'

Bootstrap done. Add this to your shell rc so the tools persist:
    export PATH="$HOME/.local/bin:$HOME/.pixi/bin:$PATH"

Next:
    just check                                  # or the raw commands in README.md
    just gate0-summary "$HCPET_HCP_RAW_ROOT"
EOF
