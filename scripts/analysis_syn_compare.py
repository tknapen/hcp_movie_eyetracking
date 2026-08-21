"""Old vs re-registered arms: did fixing the eyeball box recover gaze? (analysis env)

Compares the AP/PA models trained on the production (Similarity-registered) boxes against
the same models retrained on the Affine+SyNAggro boxes, using the identical frozen
leave-subject-out cohort and the identical scorer. The paired comparison is restricted to
runs scored in BOTH arms so neither side is flattered by a different survivor set — but that
intersection drops exactly the runs a degenerate box made unscorable, which re-registration
is meant to rescue, so coverage against the frozen cohort is reported alongside it.

    uv run python scripts/analysis_syn_compare.py
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from hcpet import padecision as pad

ARMS = [("AP", "stageB_ap", "stageB_ap_syn"), ("PA", "stageB_pa", "stageB_pa_syn")]
ROLES = [("heldout_good", "r_aplus"), ("heldout_good", "r_cbar"), ("salvage_noeyelink", "r_cbar")]


def _cohort(dirname: str) -> pl.DataFrame:
    """The frozen cohort — the true denominator, including runs an arm failed to score."""
    path = pad.GEN / dirname / "cohort.csv"
    if not path.is_file():
        return pl.DataFrame(schema={"subject": pl.String, "movie": pl.String, "role": pl.String})
    return pl.read_csv(path, infer_schema_length=None).with_columns(
        pl.col("subject").cast(pl.String)
    )


def _coverage(enc: str, old_dir: str, new_dir: str, old, new) -> None:
    """Report against the cohort, not against whichever runs each arm happened to score.

    The paired comparison silently drops runs that one arm could not score — and those are
    exactly the class re-registration is meant to rescue (a degenerate box scores nothing),
    so the intersection systematically understates the fix.
    """
    coh = _cohort(new_dir)
    if not coh.height:
        return
    print(f"\n   coverage against the frozen {enc} cohort:")
    for role in ("heldout_good", "salvage_noeyelink"):
        want = coh.filter(pl.col("role") == role).select(["subject", "movie"]).unique()
        if not want.height:
            continue
        counts = []
        for tag, t in (("old", old), ("new", new)):
            if t is None:
                counts.append(f"{tag} n/a")
                continue
            got = t.filter((pl.col("role") == role) & pl.col("r_cbar").is_finite()).select(
                ["subject", "movie"]
            )
            counts.append(f"{tag} {want.join(got, on=['subject', 'movie'], how='inner').height}")
        print(f"     {role:18s} cohort {want.height:3d} scored: {' -> '.join(counts)}")
        if old is not None and new is not None:
            o = old.filter((pl.col("role") == role) & pl.col("r_cbar").is_finite()).select(
                ["subject", "movie"]
            )
            n = new.filter((pl.col("role") == role) & pl.col("r_cbar").is_finite()).select(
                ["subject", "movie"]
            )
            gained = n.join(o, on=["subject", "movie"], how="anti")
            lost = o.join(n, on=["subject", "movie"], how="anti")
            for tag, t in (("newly scored (rescued)", gained), ("lost in the new arm", lost)):
                if t.height:
                    runs = ", ".join(
                        f"{r['subject']}_{r['movie']}" for r in t.iter_rows(named=True)
                    )
                    print(f"       {tag}: {t.height} — {runs}")


def _leakage_note(new_dir: str) -> None:
    """Salvage subjects that also appear as training subjects — an evaluation caveat."""
    coh = _cohort(new_dir)
    if not coh.height:
        return
    train = set(coh.filter(pl.col("role") == "train")["subject"].to_list())
    sv = coh.filter(pl.col("role") == "salvage_noeyelink")
    overlap = sorted({s for s in sv["subject"].to_list() if s in train})
    if overlap:
        print(
            f"   CAVEAT: {len(overlap)} salvage subject(s) also contribute TRAINING runs "
            f"({', '.join(overlap)}) — their salvage scores are not subject-blind."
        )


def _held(table: pl.DataFrame | None, role: str, key: str) -> pl.DataFrame | None:
    if table is None or key not in table.columns:
        return None
    return table.filter((pl.col("role") == role) & pl.col(key).is_finite()).select(
        ["subject", "movie", key]
    )


def main() -> int:
    any_arm = False
    for enc, old_dir, new_dir in ARMS:
        old, new = pad.load_validation(old_dir), pad.load_validation(new_dir)
        print(f"\n===== {enc}: {old_dir} (Similarity) vs {new_dir} (Affine+SyNAggro) =====")
        if new is None:
            print("   re-registered arm not scored yet; skip")
            continue
        any_arm = True
        for role, key in ROLES:
            o, n = _held(old, role, key), _held(new, role, key)
            if o is None or n is None or not o.height or not n.height:
                continue
            j = o.join(n, on=["subject", "movie"], suffix="_new")
            if not j.height:
                print(f"   {role:18s} {key:8s}: no runs scored in both arms")
                continue
            a, b = j[key].to_numpy(), j[f"{key}_new"].to_numpy()
            print(
                f"   {role:18s} {key:8s}: median {np.median(a):+.3f} -> {np.median(b):+.3f}"
                f"   mean {np.mean(a):+.3f} -> {np.mean(b):+.3f}   (n={j.height} paired)"
            )
        _coverage(enc, old_dir, new_dir, old, new)
        _leakage_note(new_dir)

        # per-run detail for the decisive metric
        o, n = _held(old, "heldout_good", "r_aplus"), _held(new, "heldout_good", "r_aplus")
        if o is not None and n is not None:
            j = o.join(n, on=["subject", "movie"], suffix="_new").sort("r_aplus")
            if j.height:
                print(f"\n   per-run held-out recovery ({enc}):")
                for r in j.iter_rows(named=True):
                    d = r["r_aplus_new"] - r["r_aplus"]
                    flag = "  <<<" if d > 0.2 else ""
                    print(
                        f"     {r['subject']} {r['movie']}: {r['r_aplus']:+.3f} -> "
                        f"{r['r_aplus_new']:+.3f}  ({d:+.3f}){flag}"
                    )
    if not any_arm:
        print("\nNothing to compare yet — train the re-registered arms first.")
        return 1
    print("\nReference: AP production held-out median was ~+0.82; PA ~+0.10.")
    print("Well-placed PA boxes already recovered at ~+0.73, which is what this should reach.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
