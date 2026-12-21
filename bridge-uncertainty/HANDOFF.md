# Handoff: bridge-uncertainty (KW51)

Last updated 21 December 2026. Written so a new assistant session, with no memory of earlier chats, can pick up where the last one stopped.

**Branch with the latest work:** `claude/sleepy-ride-s62ae2` (3 commits ahead of `main`, plus this file). **No pull request is open and nothing is merged into `main`.**

The repository `apersonli55555/research` holds three projects. This handoff covers `bridge-uncertainty/` only. The other two are summarised at the end.

## 1. Project summary

**Question.** When a model trained in winter predicts a railway bridge's natural frequencies in spring, at temperatures it has never seen, do its 90 % prediction intervals still contain 90 % of the measurements? Does a small physics model of temperature-dependent steel stiffness help?

**Data.** The public KW51 railway-bridge dataset (Leuven, Belgium) by Maes & Lombaert, Zenodo record 3745914, licence CC-BY-NC-SA-4.0. Only the 13 MB `trackedmodes.mat` (inside `trackedmodes.zip`) is used: hourly natural frequencies of 14 modes, steel temperature, humidity and weather, October 2018 to January 2020, with a retrofit from 15 May to 27 September 2019. The project makes no new measurements and uses no hardware.

**Method.** Nine models (`src/kw51uq/models.py`, `all_models()`), from a linear temperature fit to the proposed "Physics + GBM" (a thermo-elastic curve with a cold-stiffening term, plus a gradient-boosted residual). Each is wrapped in split conformal prediction or adaptive conformal inference (`src/kw51uq/conformal.py`) to give 90 % intervals, and scored on coverage, width and interval score (`src/kw51uq/metrics.py`).

**Main results (before this session).** On a random split every model covers about 0.90. On a chronological split, where the test season is warmer than training, only the physics-based models keep about 0.90. On test hours above 20 °C, Physics + GBM covers 0.82–0.96 across modes, while GP, linear and cubic models fall to near 0 on several modes. On the cold side every model fails, because frozen ballast stiffens the bridge. See `results/summary.md`.

**Tech.** Python 3.13 locally. Pinned in `requirements.txt`: numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2, plus tabulate and pytest (unpinned). GitHub Actions runs the tests on Python 3.12 with unpinned packages.

**Authorship.** An AI assistant produced most of the code, results and documents. The owner has asked that this be stated wherever the work is described. See the AI notes in `README.md`, `docs/FAIR_PLAN.md` and `results/student_min_detectable_shift.md`.

## 2. What was done in this session (3–4 December 2026), in order

1. Read the repository and the planning documents (`docs/NEXT_STEPS.md`, `docs/RSI_PLAN.md`, `docs/OUTREACH_LOG.md`, `results/summary.md`) to give the owner advice on projects and goals.
2. Explained where the plan came from: git shows it arrived in commit `dac5c86` on 16 November 2026, moved from an older private repository. It was written by an earlier assistant chat around 7–16 November. No session link is recorded, because `AGENTS.md` forbids AI attribution trailers.
3. Explained the target venues already listed in the docs (science fair route GARSEF → Texas state → ISEF; the RSI summer program; NHSJS; stretch journals), and that "RSI" means two different things in this repository: the Research Science Institute program in `docs/RSI_PLAN.md`, and the journal *Review of Scientific Instruments* in `sensor-thermal-cal/docs/JOURNAL_NOTES.md`.
4. Reviewed the owner's other work and publication status at their request. The personal details are deliberately not recorded in this public file. The outcome that matters here: **the bridge project has not been submitted or published anywhere.**
5. Recommended keeping the bridge project only as a science fair entry, capped at about 15–20 hours, and shelving the rest of the old plan.
6. Verified the environment: installed `requirements.txt`, 8 tests passed, the KW51 data downloaded, and `scripts/student_min_detectable_shift.py` ran until it stopped at TODO 1 as designed.
7. Looked up GARSEF dates (only "February 2027" confirmed) and the ISEF 2026–27 rules on AI use. Wrote `docs/FAIR_PLAN.md` and added a "Paused" note to the top of `docs/NEXT_STEPS.md`. Commit `058ac29`.
8. The owner said they were probably not entering the fair and asked for the experiment to be finished as a test. **The assistant completed TODOs 1–5** of the minimum-detectable-shift (MDS) experiment, ran it on 5 modes × 9 models, made figure 9, and wrote up the results. Commit `5e4c68c`.
9. Added `tests/test_mds.py` (6 tests), added an `mds` target to `Makefile` and a line to `scripts/run_all_parallel.sh`, listed the experiment in `README.md`, and fixed the README's workflow path. It said `.github/workflows/bridge-uncertainty-tests.yml`; the real file is `.github/workflows/research-tests.yml` at the repository root. Commit `0c60a0e`.
10. Rebuilt the entire pipeline from scratch in a clean copy (`N=4 bash scripts/run_all_parallel.sh`, then the MDS script). It took 59 min 33 s on 4 cores and exited 0. **All 20 result CSVs and `results/summary.md` were identical** to the committed versions. GitHub Actions passed on all three commits.
11. Tried to open a pull request. Claude Code's auto-mode permission check blocked it ("Destructive or Unwanted Actions"). It was not retried and nothing was merged.
12. (21 December) Wrote this file.

## 3. Current status

**Works**
- `python -m pytest -q`: 14 passed (about 16 s; one harmless scikit-learn `ConvergenceWarning` from the GP kernel).
- The full pipeline rebuilds deterministically and matches the committed results exactly, with the pinned versions above.
- The MDS experiment and figure 9.
- GitHub Actions `research tests`: success on `058ac29`, `5e4c68c`, `0c60a0e`.

**MDS results** (`results/student_min_detectable_shift.md`). Physics + GBM detects a synthetic drop of 0.25 % on modes 6 and 9, 0.5 % on mode 13, and 1 % on modes 3 and 5, with at most 1 alarm in 44 unshifted April–May days. A plain GBM reaches the same limits, so here the physics term reduces false alarms rather than shrinking the detection limit. Linear, cubic, GP and GP + linear kernel models alarm on 11–27 % of unshifted days on several modes. The real retrofit (about 2 % on mode 6) is roughly 8 times the best detection limit.

**Half-done or not started**
- No pull request; `main` does not have this session's work.
- Science fair: undecided, probably not entering. Nothing registered, no Adult Sponsor, no forms.
- `docs/manuscript_draft.md` still has `[TODO]` items and does not include the MDS results.
- Z24 data not requested; LUMO email (`docs/lumo_data_request_email.md`) not sent.
- The checkboxes in `docs/NEXT_STEPS.md` are stale. It is unknown which of them the owner has done outside the repository.

**Broken (outside the code)**
- The professor emails sent on 9 November 2026 link to the old private repository, so those links fail. `docs/OUTREACH_LOG.md` gives the correct public links.

## 4. Key decisions and why

- **Finish, don't expand.** The owner has many unfinished projects. Advice was to finish one rather than start new ones. Z24, LUMO, journal submission, the PINN variant, the cross-season cold prior and new professor outreach were shelved (`docs/FAIR_PLAN.md`, "Shelved until after the fair").
- **The experiment was first left for the owner, then done by the assistant on request.** ISEF 2026–27 rules say generative AI may not write the research plan, abstract or poster, and that all materials must be in the student's own words. So the assistant at first only set things up. When the owner said they were not entering and asked for it to be finished, the assistant did it and labelled it as AI work in three places. **If the owner ever enters a fair, this experiment counts as AI work and must be disclosed.**
- **Added a δ = 0 control** (no shift injected). April–May is warmer than the November–January training data, so some models alarm with no shift at all. Without the control, those alarms would look like successful detections.
- **Finer δ grid:** 0, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2 % (the original had 5 values). Kept the original `SHIFT_START = "2019-04-01"`, train/calibrate/test windows, α = 0.1, and 80 % detection as the threshold.
- **Figure 9** shows 5 of the 9 models (`PLOT_MODELS`) to stay readable; all 9 are in the CSVs. The x-axis is symlog so δ = 0 can be plotted.
- **The full rebuild ran in a scratch copy, not in place,** so the new outputs could be compared file by file with the committed ones.
- **Commits are under the owner's identity only, with no AI co-author or session trailers,** because `AGENTS.md` requires that. This overrides Claude Code's default attribution.
- **No PR was forced** after the permission block, and nothing was merged into `main` without an explicit request.

## 5. Next steps, in priority order

1. **Decide whether to merge.** Open a PR from https://github.com/apersonli55555/research/compare/main...claude/sleepy-ride-s62ae2 and merge it if the owner wants this on `main`. Ask the owner first, and don't merge without an explicit yes.
2. **If the owner decides to enter GARSEF 2027:** follow `docs/FAIR_PLAN.md`. Ask a science teacher to be Adult Sponsor, get the school's internal deadline, and confirm GARSEF's dates and AI rules. The owner must write the research plan, abstract and board, and disclose that the AI did the MDS experiment (Form 2A).
3. **If the owner wants to be able to discuss the project** (for interviews or applications): `docs/STUDY_GUIDE.md` and `learning/oma_lab.ipynb`.
4. **Optional, only if asked:** add the MDS results to `docs/manuscript_draft.md` and resolve its `[TODO]`s; the shelved extensions in section 4.

## 6. How to run, build and test

From the `bridge-uncertainty/` folder:

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                    # 14 tests, ~15 s
python scripts/student_min_detectable_shift.py         # MDS experiment, ~4 min; downloads data on first run
make all                                               # everything, ~60 min on 4 cores
# or, without make:
N=4 bash scripts/run_all_parallel.sh                   # everything, including the MDS script
```

- The first run downloads `trackedmodes.zip` from Zenodo into `data/` (`src/kw51uq/data.py`: `ZENODO_URL`, `download()`, which checks an MD5; then `load()` and `add_features()`). `data/` is gitignored; never commit it.
- Single steps are listed in `README.md` ("Reproduce") and `Makefile` (targets `test main robustness rolling stats sensitivity figures mds`).
- `make clean` removes `data/`, `results/*.pkl` and logs.
- Tests on GitHub: `.github/workflows/research-tests.yml` (repository root) runs `python -m pytest -q` for this project and `sensor-thermal-cal` on push.
- Commit identity (required by `AGENTS.md`): `git config user.name "apersonli55555"` and `git config user.email "apersonli55555@gmail.com"`, no AI trailers. Check with `git log --format='%an <%ae> | %cn'` before pushing.

## 7. Open questions and unresolved issues

- Will the owner enter GARSEF 2027? Probably not, but undecided.
- GARSEF 2027 exact dates and submission deadline are **not confirmed**. Estimates from past years: fair around 18–19 February, submission deadline around late January.
- Whether GARSEF requires an AI prompt log is unverified. The official ISEF page did not mention one; some other fairs do. The full ISEF 2026–27 rulebook PDF was not readable.
- Status of the professor follow-ups planned for around 20 November 2026 is unknown. The draft email to Kristof Maes (KU Leuven) was never sent.
- Only the pinned local versions were checked for exact reproduction. The CI uses Python 3.12 with unpinned packages, and only runs the tests.
- The MDS uses one split and one seed, 44 shifted and 31 control days, and a coarse δ grid. A reported limit of 0.25 % means "between 0.1 % and 0.25 %".
- The GP model emits a `ConvergenceWarning` (a length scale at its bound). It's harmless for the tests and results, but worth knowing.

## 8. Important files

| File | What it does |
|---|---|
| `README.md` | Full project description, reproduction steps, method and results |
| `requirements.txt` | Pinned package versions |
| `Makefile`, `scripts/run_all_parallel.sh` | One-command rebuild |
| `src/kw51uq/data.py` | Download (MD5-checked), load and feature engineering |
| `src/kw51uq/models.py` | The 9 models (`all_models()`) plus the kink-line check model |
| `src/kw51uq/conformal.py` | Split conformal (`conformal_quantile`, `split_conformal`) and ACI |
| `src/kw51uq/metrics.py` | Coverage, width, interval score, day-block bootstrap |
| `src/kw51uq/detection.py` | Daily alarm statistic (`daily_stat`, alarm when \|D\| > 1) and a PCA baseline |
| `scripts/run_experiments.py` | Main experiments: chronological and random splits, detection |
| `scripts/run_robustness.py`, `run_rolling.py`, `paired_tests.py`, `run_sensitivity.py`, `run_kink_check.py`, `run_shared_threshold.py` | Robustness, rolling windows, statistics, sensitivity and reviewer checks |
| `scripts/make_figures.py` | Figures 1–8 and `results/summary.md`; holds the colour and style constants |
| `scripts/student_min_detectable_shift.py` | MDS experiment: `inject_shift`, `detection_and_false_alarm`, `min_detectable`, `make_figure`, `write_summary` |
| `tests/test_core.py`, `tests/test_mds.py` | 8 + 6 tests |
| `results/*.csv`, `results/summary.md` | All numbers; `summary.md` is regenerated from the CSVs |
| `results/student_min_detectable_shift.md` | MDS write-up (AI-written, labelled) |
| `figures/fig1`–`fig9` | Paper figures (PNG and PDF) |
| `docs/FAIR_PLAN.md` | Current plan: science fair checklist, dates, AI rules |
| `docs/NEXT_STEPS.md`, `docs/RSI_PLAN.md` | Older, longer plan (paused) |
| `docs/OUTREACH_LOG.md` | Professor emails sent and their status |
| `docs/PROFESSOR_REVIEW.md` | Mock critique of the project |
| `docs/manuscript_draft.md` | Paper draft with `[TODO]`s and a venue table |
| `docs/STUDY_GUIDE.md`, `learning/` | Material for the owner to learn the method |

## 9. Secrets

**This project uses no secrets.** There are no API keys, tokens, passwords or `.env` files. The KW51 data is public, and the GitHub Actions workflow uses no secrets.

To re-enter later, only if needed:
- **GitHub access** for pushing, from your own GitHub login.
- **Z24 data account (KU Leuven):** not created yet. If it is, its login is personal and its data may not be shared, so keep both out of the repository.

## Other projects in this repository (not covered here)
- `sensor-thermal-cal/`: temperature calibration of a low-cost motion sensor (MPU6050 on an ESP32 or Arduino Uno). Firmware compiles, but there are **no real measurements yet**; only simulated data exists. Start at its `README.md` and `docs/RESTART_AND_FRIDGE_RUN.md`.
- `castlab/`: a static fishing web app. Run it with `python3 -m http.server` in that folder. Local accounts store PBKDF2-hashed passwords in the browser; there are no server secrets.
