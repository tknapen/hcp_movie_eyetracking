"""deepMReye label construction — synthetic, data-free (src/hcpet/deepmreye.py)."""

import numpy as np
import polars as pl

from hcpet.deepmreye import gaze_to_label_tensor


def _trace(n_tr=5, sr=1000, *, valid=True):
    n = n_tr * sr
    t = np.arange(n) / sr
    # gaze = the TR index on x, -(TR index) on y, constant within each TR
    tr = (t // 1.0).astype(int)
    return pl.DataFrame(
        {
            "time_s": t,
            "tr": tr,
            "gaze_x_dva": tr.astype(float),
            "gaze_y_dva": -tr.astype(float),
            "valid": [valid] * n,
        }
    )


def test_label_tensor_shape_and_values():
    labels = gaze_to_label_tensor(_trace(5), 5, subtr_samples=10)
    assert labels.shape == (5, 10, 2)
    # each TR's 10 sub-samples carry that TR's gaze (x = tr, y = -tr)
    for t in range(5):
        assert np.allclose(labels[t, :, 0], t)
        assert np.allclose(labels[t, :, 1], -t)


def test_label_sign_flip_inverts_vertical_only():
    pos = gaze_to_label_tensor(_trace(5), 5, label_sign_y=1.0)
    neg = gaze_to_label_tensor(_trace(5), 5, label_sign_y=-1.0)
    assert np.allclose(pos[:, :, 0], neg[:, :, 0])  # x untouched
    assert np.allclose(pos[:, :, 1], -neg[:, :, 1])  # y flipped


def test_invalid_samples_become_nan():
    labels = gaze_to_label_tensor(_trace(3, valid=False), 3)
    assert np.isnan(labels).all()


def test_requested_more_trs_than_present_are_nan():
    labels = gaze_to_label_tensor(_trace(3), 6)  # ask for 6 TRs, trace has 3
    assert np.isfinite(labels[:3]).all()
    assert np.isnan(labels[3:]).all()
