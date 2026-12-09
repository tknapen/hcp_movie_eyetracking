"""hcpet.preproc7t: run discovery, session keys, motion summary, topup overlap check."""

from __future__ import annotations

import numpy as np
import pytest

from hcpet.preproc7t import (
    eye_mask,
    find_runs,
    framewise_displacement,
    motion_summary,
    overlap,
    session_key,
)


def test_fd_is_power_2012():
    par = np.zeros((3, 6))
    par[1, 3] = 0.3  # 0.3 mm in x
    par[2, 3] = 0.3
    par[2, 0] = 0.01  # 0.01 rad about x -> 0.5 mm at 50 mm
    assert framewise_displacement(par) == pytest.approx([0.3, 0.5])


def test_fd_rejects_wrong_shape():
    with pytest.raises(ValueError, match="mcflirt"):
        framewise_displacement(np.zeros((5, 3)))


def test_motion_summary_is_relative_to_first_volume():
    par = np.zeros((4, 6))
    par[:, 4] = [1.0, 1.5, 0.5, 1.0]  # constant offset of 1 mm is not motion
    par[3, 2] = np.radians(2.0)
    m = motion_summary(par)
    assert m["n_vols"] == 4
    assert m["max_trans_mm"] == pytest.approx(0.5)
    assert m["max_rot_deg"] == pytest.approx(2.0)


def test_session_key_depends_on_both_fieldmaps():
    k = session_key("100610", "a" * 32, "b" * 32)
    assert k.startswith("100610_se") and len(k) == len("100610_se") + 8
    assert k == session_key("100610", "a" * 32, "b" * 32)
    assert k != session_key("100610", "a" * 32, "c" * 32)


def test_find_runs_groups_files_and_reports_missing(tmp_path):
    def touch(subject, movie, enc, *names):
        d = tmp_path / subject / "unprocessed" / "7T" / f"tfMRI_{movie}_{enc}"
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            (d / n).write_bytes(b"x")

    touch(
        "100610",
        "MOVIE1",
        "AP",
        "100610_7T_tfMRI_MOVIE1_AP.nii.gz",
        "100610_7T_tfMRI_MOVIE1_AP_SBRef.nii.gz",
        "100610_7T_SpinEchoFieldMap_AP.nii.gz",
        "100610_7T_SpinEchoFieldMap_PA.nii.gz",
    )
    touch(
        "100610",
        "MOVIE2",
        "PA",
        "100610_7T_tfMRI_MOVIE2_PA.nii.gz",
        "100610_7T_tfMRI_MOVIE2_PA_SBRef.nii.gz",
    )
    runs, skipped = find_runs(tmp_path)
    assert [r.base for r in runs] == ["100610_7T_tfMRI_MOVIE1_AP"]
    assert runs[0].sbref.name.endswith("_SBRef.nii.gz")
    assert len(skipped) == 1 and "SpinEchoFieldMap_AP" in skipped[0]


def test_eye_mask_finds_two_anterior_inferior_blobs():
    img = np.ones((40, 40, 30), np.float32)
    img[10:13, 30:33, 5:8] = 100.0  # left eye: anterior (high j), inferior (low k)
    img[26:29, 30:33, 5:8] = 100.0
    img[18:22, 5:9, 25:28] = 500.0  # brighter but posterior-superior: not an eye
    m = eye_mask(img, z_cut=20, pct=99.0)
    assert m[11, 31, 6] and m[27, 31, 6]
    assert not m[20, 7, 26]


def test_overlap_is_pearson_inside_mask():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(10, 10, 10))
    mask = np.zeros(a.shape, bool)
    mask[:5] = True
    assert overlap(a, a * 2 + 1, mask) == pytest.approx(1.0)
    assert np.isnan(overlap(a, a, np.zeros(a.shape, bool)))
