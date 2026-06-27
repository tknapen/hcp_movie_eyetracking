"""Thin command-line entry point.

Orchestration lives in the Snakemake ``workflow/``; this CLI exposes the cheap Gate-0
feasibility tools (runnable the moment the repo is cloned on the data server) and a few
conveniences. Heavy stages run via Snakemake / the deepMReye env.
"""

import argparse
import sys
from glob import glob as _glob  # noqa: PTH207 (need shell-style absolute globs)
from pathlib import Path

import structlog

from hcpet import __version__
from hcpet.deepmreye import check_eyeball_fov
from hcpet.manifest import gate0_summary_triage


def _configure_logging() -> None:
    """Configure structlog once, at the entry point (lab-style/04-errors.md)."""
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ]
    )


def _cmd_gate0_summary(args: argparse.Namespace) -> int:
    table = gate0_summary_triage(Path(args.root))
    if table.is_empty():
        print("No *_eyetrack_summary.csv found under", args.root)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(out, separator="\t")
    print(f"{table.height} summaries -> {out}")
    print("columns:", ", ".join(table.columns))
    if "eyefrac" in table.columns:
        usable = table.filter(table["eyefrac"] >= args.eyefrac_min).height
        print(f"eyefrac >= {args.eyefrac_min}: {usable}/{table.height} runs")
    return 0


def _cmd_gate0_fov(args: argparse.Namespace) -> int:
    paths = [Path(p) for p in _glob(args.glob, recursive=True)]
    if not paths:
        print("No files matched glob:", args.glob)
        return 1
    results = check_eyeball_fov(paths)
    n_covered = sum(covered for _, _, covered in results)
    for path, box, covered in results:
        mark = "OK " if covered else "!! "
        print(f"{mark}{path.name}  y_mm={box.y_mm}  z_mm={box.z_mm}  vox={box.voxel_mm}")
    print(f"\nlikely covered (pre-filter): {n_covered}/{len(results)}")
    print("NOTE: authoritative check is the deepMReye registration QC report (Stage B).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hcpet", description="HCP 7T movie eye-tracking")
    parser.add_argument("--version", action="version", version=f"hcpet {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sum = sub.add_parser("gate0-summary", help="tabulate HCP eyetrack_summary.csv usability")
    p_sum.add_argument("root", help="HCP raw root (HCPET_HCP_RAW_ROOT)")
    p_sum.add_argument("--out", default="data/generated/gate0_summary.tsv")
    p_sum.add_argument("--eyefrac-min", type=float, default=0.70)
    p_sum.set_defaults(func=_cmd_gate0_summary)

    p_fov = sub.add_parser("gate0-fov", help="eyeball-FOV bounding-box pre-filter on EPIs")
    p_fov.add_argument("glob", help="shell glob of unprocessed 7T EPIs (quote it)")
    p_fov.set_defaults(func=_cmd_gate0_fov)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (registered as the ``hcpet`` console script)."""
    _configure_logging()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
