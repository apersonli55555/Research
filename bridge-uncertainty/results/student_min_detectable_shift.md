# Minimum detectable shift: results

**Written by the AI assistant on 3 December 2026, at the owner's request, as a test run.** The owner did not write the code or this text. Numbers come from `student_min_detectable_shift.csv` and `student_min_detectable_shift_summary.csv`; the figure is `figures/fig9_min_detectable_shift.png`. Re-run with `python scripts/student_min_detectable_shift.py` (about 4 minutes).

## Setup
- Models fitted on November–January, calibrated on February (90 % split-conformal band, half-width q).
- Real pre-retrofit test data from 1 March to 14 May 2019. From 1 April, the measured frequency is multiplied by (1 − δ). **The shifts are synthetic.** No damage happened on the bridge in this period.
- Daily alarm: the daily median of residual / q is outside ±1 (on days with at least 12 hourly readings).
- Detection rate: share of the 44 shifted days (1 April to 14 May) with an alarm. False-alarm rate: share of the 31 unshifted March days.
- **δ = 0 is a control.** Nothing is injected, so any alarm on an April–May day comes from the model drifting, not from a shift.
- Minimum detectable shift (MDS): the smallest δ on the grid 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2 % that alarms on at least 80 % of shifted days.

## Results

MDS in %, and in brackets the share of April–May days that alarm with **no** shift:

| Model | Mode 3 | Mode 5 | Mode 6 | Mode 9 | Mode 13 |
|---|---|---|---|---|---|
| Physics + GBM (proposed) | 1.0 (0 %) | 1.0 (0 %) | 0.25 (0 %) | 0.25 (2 %) | 0.5 (0 %) |
| Physics only | 0.75 (0 %) | 1.0 (0 %) | 0.25 (0 %) | 0.25 (2 %) | 0.5 (0 %) |
| GBM (no physics) | 1.0 (0 %) | 1.0 (0 %) | 0.25 (0 %) | 0.25 (2 %) | 0.5 (5 %) |
| Physics (no cold) + GBM | 1.0 (9 %) | 1.0 (0 %) | 0.5 (0 %) | 0.25 (2 %) | 0.75 (14 %) |
| Linear + GBM | 1.5 (14 %) | 1.0 (0 %) | 0.5 (7 %) | 0.25 (7 %) | 0.75 (18 %) |
| GP | 1.0 (0 %) | 1.0 (0 %) | 0.25 (18 %) | 0.25 (16 %) | 0.5 (20 %) |
| GP + linear kernel | 1.5 (14 %) | 1.5 (0 %) | 0.5 (14 %) | 0.5 (16 %) | 1.0 (27 %) |
| Cubic(T) | 1.0 (16 %) | 1.5 (14 %) | 0.5 (18 %) | 0.25 (18 %) | 0.75 (16 %) |
| Linear(T) | 1.5 (16 %) | 1.5 (0 %) | 0.75 (11 %) | 0.5 (2 %) | 1.5 (16 %) |

False alarms in March (the unshifted control month) were 0 % for every model and mode, except GP (3 %, one day) and GP + linear kernel (6 %, two days) on mode 13.

## What it shows
1. **The physics-guided models have the smallest MDS on every mode and almost no false alarms.** Physics + GBM detects a 0.25 % drop on modes 6 and 9 and 0.5 % on mode 13, while alarming on at most 1 of the 44 unshifted April–May days.
2. **The real retrofit was easy to see.** It changed mode 6 by about 2 %, roughly 8 times the smallest shift the best models detect there. That is why every model caught it, and why it could not separate them.
3. **Physics does not shrink the MDS by itself.** The plain GBM, with no physics, has the same MDS on all five modes. In this experiment, what the physics adds is the low no-shift alarm rate on mode 13 (0 % against 5 %), not a narrower band.
4. **A small MDS only counts if the band is honest.** GP reaches 0.25 % on mode 6, but 18 % of its April–May days already alarm with nothing injected, so part of its "detection" is the model drifting as spring warms up. Linear, cubic, GP and GP + linear kernel models alarm on 11–27 % of unshifted days on several modes. This is the same failure as the main coverage result, seen from the alarm side: bands that under-cover outside the training temperatures produce false alarms.
5. **Modes 3 and 5 need about 1 % before anything is detected reliably,** compared with 0.25–0.5 % for modes 6, 9 and 13.

## Limits
- The shift is an abrupt, synthetic step applied to every reading from 1 April. Real damage can be gradual and can affect modes differently.
- 44 shifted days and 31 control days: one day changes a rate by 2–3 percentage points.
- One train/calibrate/test split and one random seed.
- The MDS is a grid point, so a value of 0.25 % means "between 0.1 % and 0.25 %".
- April and May are warmer than the November–January training data, so the shifted days also test models outside their temperature range. This is why the δ = 0 control is needed to read the table.
