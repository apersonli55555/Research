"""YOUR EXPERIMENT: minimum detectable shift (MDS).

QUESTION: How small a change in a natural frequency can each model detect,
using its calibrated band, without too many false alarms?

WHY: The real 2019 retrofit was so large (+2 % on mode 6) that every model
caught it, so it can't tell the models apart. A deliberately small,
CLEARLY-LABELLED synthetic shift can. This is standard practice ("damage
injection"). You must always say in the paper that the shifts are synthetic.

HOW IT WORKS
  1. Fit each model on the main split (train Nov-Jan, calibrate Feb).
  2. Take the REAL pre-retrofit test data (Mar 1 - May 14).
  3. From a chosen date onward, multiply the measured frequency by (1 - delta),
     i.e. a stiffness loss. delta = 0.1 %, 0.25 %, 0.5 %, 1 %, 2 %.
  4. Compute the daily alarm statistic (already written: detection.daily_stat).
  5. Detection rate = fraction of SHIFTED days that alarm.
     False-alarm rate = fraction of UNSHIFTED days that alarm.
  6. Plot detection rate vs delta, one line per model.

Run:  python scripts/student_min_detectable_shift.py   (about 5 minutes)

STATUS (3 Dec 2026): TODOs 1-5 were completed by the AI assistant at the
owner's request, as a test run; the owner did not write them. Two additions
beyond the original TODOs: delta = 0 is included as a control (it measures
alarms on April-May days that are caused by the model, not by any shift), and
a finer grid of deltas. Results: results/student_min_detectable_shift.csv and
.md, figure: figures/fig9_min_detectable_shift.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kw51uq import conformal, data, detection, models  # noqa: E402

TRAIN = ("2018-11-01", "2019-01-31")
CAL = ("2019-02-01", "2019-02-28")
TEST = ("2019-03-01", "2019-05-14")
SHIFT_START = "2019-04-01"          # shift begins here; Mar 1-31 stays unshifted
# fractional frequency drops; 0 is the no-shift control
DELTAS = [0.0, 0.0005, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02]
ALPHA = 0.1
MODES = [3, 5, 6, 9, 13]
TARGET_DETECTION = 0.8               # "detected" = alarm on >= 80 % of shifted days
PLOT_MODELS = ["Linear(T)", "Cubic(T)", "GP", "GBM (no physics)", "Physics + GBM (proposed)"]


def fitted_model_and_band(model, d, y):
    """Already done for you: fit on TRAIN, calibrate on CAL, return model and half-width q."""
    tr, ca = d.loc[TRAIN[0]:TRAIN[1]], d.loc[CAL[0]:CAL[1]]
    model.fit(tr, tr[y].to_numpy())
    q = conformal.conformal_quantile(np.abs(ca[y].to_numpy() - model.predict(ca)), ALPHA)
    return model, q


def inject_shift(y_test: pd.Series, delta: float, start: str) -> pd.Series:
    """TODO 1: return a COPY of y_test where every value at or after `start`
    is multiplied by (1 - delta). Values before `start` stay unchanged.
    Multiplying (not subtracting Hz) makes the same delta mean the same
    relative stiffness loss for every mode: f ~ sqrt(k), so a stiffness loss
    of about 2*delta lowers every mode's frequency by the same fraction delta.
    """
    y = y_test.copy()
    y.loc[start:] = y.loc[start:] * (1 - delta)
    return y


def detection_and_false_alarm(daily: pd.Series, start: str) -> tuple[float, float]:
    """TODO 2: `daily` is the daily statistic D_d (one value per day).
    An alarm on day d means |D_d| > 1.
    Return (detection_rate, false_alarm_rate):
      detection_rate   = fraction of days ON/AFTER `start` with an alarm
      false_alarm_rate = fraction of days BEFORE `start` with an alarm
    """
    alarm = daily.abs() > 1
    after = daily.index >= pd.Timestamp(start)
    det = float(alarm[after].mean()) if after.any() else np.nan
    fa = float(alarm[~after].mean()) if (~after).any() else np.nan
    return det, fa


def min_detectable(g: pd.DataFrame) -> float:
    """Smallest injected delta (%) whose detection rate reaches TARGET_DETECTION,
    ignoring delta = 0. NaN if even the largest delta falls short."""
    hit = g[(g.delta_pct > 0) & (g.detection_rate >= TARGET_DETECTION)]
    return float(hit.delta_pct.min()) if len(hit) else np.nan


def make_figure(out: pd.DataFrame):
    """TODO 4: detection rate vs delta, one line per model, one panel per mode."""
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_figures import C, INK, MK, MUTED, save  # also applies the house style

    fig, axes = plt.subplots(1, len(MODES), figsize=(7.2, 2.5), sharey=True)
    for ax, mode in zip(np.atleast_1d(axes), MODES):
        for mname in PLOT_MODELS:
            s = out[(out["mode"] == mode) & (out.model == mname)].sort_values("delta_pct")
            ax.plot(s.delta_pct, s.detection_rate, MK[mname] + "-", color=C[mname], ms=3.5,
                    markeredgecolor="white", markeredgewidth=0.4, lw=1.2, label=mname)
        ax.axhline(TARGET_DETECTION, color=MUTED, lw=0.7, ls=":")
        ax.axvline(2.0, color=INK, lw=0.6, ls="--")
        ax.set_xscale("symlog", linthresh=0.05)
        ax.set_xticks([0, 0.1, 0.5, 2]); ax.set_xticklabels(["0", "0.1", "0.5", "2"])
        ax.set_xlim(-0.005, 2.3); ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"Mode {mode}", loc="left")
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Detection rate (shifted days)")
    fig.supxlabel("Injected frequency drop δ [%], synthetic (log scale above 0.05 %)", fontsize=8, y=-0.04)
    fig.legend(*first.get_legend_handles_labels(), frameon=False, loc="lower center",
               ncol=len(PLOT_MODELS), fontsize=6.5, bbox_to_anchor=(0.5, -0.16))
    fig.text(0.5, -0.2, "Dotted: 80 % detection.  Dashed: size of the real 2019 retrofit (2 %).  "
             "δ = 0 is the no-shift control: alarms there come from the model, not from damage.",
             ha="center", fontsize=6.5, color=MUTED)
    save(fig, "fig9_min_detectable_shift")


def write_summary(out: pd.DataFrame):
    """TODO 5 (data part): a table of minimum detectable shifts, plus the
    controls needed to read it honestly. The interpretation is in the .md file."""
    rows = []
    for (mode, mname), g in out.groupby(["mode", "model"]):
        ctrl = g[g.delta_pct == 0].iloc[0]
        rows.append(dict(mode=mode, model=mname, mds_pct=min_detectable(g),
                         alarms_with_no_shift=ctrl.detection_rate,
                         false_alarm_march=ctrl.false_alarm_rate, q_Hz=ctrl.q_Hz))
    s = pd.DataFrame(rows)
    s.to_csv(ROOT / "results" / "student_min_detectable_shift_summary.csv", index=False)
    return s


def main():
    df = data.add_features(data.load(data.download(ROOT / "data")))
    rows = []
    for mode in MODES:
        y = f"f{mode}"
        d = df.dropna(subset=[y, "T_steel"])
        te = d.loc[TEST[0]:TEST[1]]
        # TODO 3: all nine models
        for model in models.all_models(0):
            model, q = fitted_model_and_band(model, d, y)
            yhat = model.predict(te)
            for delta in DELTAS:
                y_shifted = inject_shift(te[y], delta, SHIFT_START)
                resid = pd.Series(y_shifted.to_numpy() - yhat, index=te.index)
                daily = detection.daily_stat(resid, q)
                det, fa = detection_and_false_alarm(daily, SHIFT_START)
                rows.append(dict(mode=mode, model=model.name, delta_pct=100 * delta,
                                 detection_rate=det, false_alarm_rate=fa, q_Hz=q))
                print(f"mode {mode} {model.name:28s} delta={100*delta:5.2f}%  detect={det:.2f}  false alarm={fa:.2f}")
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "student_min_detectable_shift.csv", index=False)
    make_figure(out)
    s = write_summary(out)
    with pd.option_context("display.width", 140, "display.max_rows", 100):
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
