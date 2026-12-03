"""Tests for the minimum-detectable-shift experiment (scripts/student_min_detectable_shift.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import student_min_detectable_shift as mds  # noqa: E402


def hourly(days=10, value=3.0):
    idx = pd.date_range("2019-03-28", periods=24 * days, freq="h")
    return pd.Series(value, index=idx)


def test_inject_shift_scales_only_from_start_and_copies():
    y = hourly()
    out = mds.inject_shift(y, 0.01, "2019-04-01")
    before, after = out.loc[:"2019-03-31"], out.loc["2019-04-01":]
    assert np.allclose(before, 3.0)
    assert np.allclose(after, 3.0 * 0.99)
    assert np.allclose(y, 3.0), "input must not be modified"


def test_inject_shift_zero_is_identity():
    y = hourly()
    assert mds.inject_shift(y, 0.0, "2019-04-01").equals(y)


def test_detection_and_false_alarm_rates():
    days = pd.date_range("2019-03-29", periods=6, freq="D")  # 3 before, 3 after 1 April
    daily = pd.Series([0.2, 1.5, -0.3, -2.0, 0.9, 1.1], index=days)
    det, fa = mds.detection_and_false_alarm(daily, "2019-04-01")
    assert det == 2 / 3      # -2.0 and 1.1 alarm; 0.9 does not
    assert fa == 1 / 3       # only 1.5 alarms before the start


def test_alarm_threshold_is_strict():
    days = pd.date_range("2019-04-01", periods=2, freq="D")
    det, _ = mds.detection_and_false_alarm(pd.Series([1.0, -1.0], index=days), "2019-04-01")
    assert det == 0.0


def test_min_detectable_ignores_control_and_needs_80_percent():
    g = pd.DataFrame(dict(delta_pct=[0, 0.1, 0.25, 0.5], detection_rate=[0.9, 0.5, 0.79, 0.8]))
    assert mds.min_detectable(g) == 0.5
    assert np.isnan(mds.min_detectable(g.assign(detection_rate=[1.0, 0.1, 0.2, 0.3])))


def test_shift_end_to_end_on_synthetic_residuals():
    """A pure step in the data, with a perfect model, alarms exactly when delta*f > q."""
    y = hourly(days=8, value=4.0)
    yhat = y.to_numpy()
    q = 0.01                                  # Hz
    for delta, should_alarm in [(0.001, False), (0.005, True)]:  # 0.004 Hz vs 0.02 Hz
        resid = pd.Series(mds.inject_shift(y, delta, "2019-04-01").to_numpy() - yhat, index=y.index)
        daily = mds.detection.daily_stat(resid, q)
        det, fa = mds.detection_and_false_alarm(daily, "2019-04-01")
        assert fa == 0.0
        assert det == (1.0 if should_alarm else 0.0)
