# HANDOFF: sensor-thermal-cal

Last updated 2026-12-28. This note lets someone with no memory of earlier sessions (a person or an AI assistant) pick up the project exactly where it stopped. It covers only this folder. The repo `apersonli55555/research` also holds `bridge-uncertainty/` (a finished project) and `castlab/`.

**Read first if you are an AI assistant:** `../AGENTS.md`. The owner must be the only author. Set `git config user.name "apersonli55555"` and `git config user.email "apersonli55555@gmail.com"` before committing. Add no `Co-Authored-By`, session links or "Generated with" lines. Check `git log --format='%an <%ae> | %cn'` before pushing. The owner also said, in their words: "never add claude as a contibuter". Their original rules still apply: "never fabricate data, results, citations, or novelty claims. Be honest about whether results are strong enough for each journal. Explain every method so I understand it and do real work myself." The owner is a high-school student and new to electronics, so explain steps in simple words, one at a time.

---

## 1. Project summary

**What it is:** a measurement study of a cheap MPU-6050 motion sensor (accelerometer + gyroscope). Its readings drift with temperature. The usual fix is to calibrate the drift over some temperature range and subtract it.

**The question:** when the sensor is used *outside* the temperature range it was calibrated over, do the stated error bars still hold? And can a method warn you when they don't?

**How:**
- A sensor lying still has a known true reading: zero rotation, and a gravity magnitude of 1 g. So its error can be measured directly while it warms and cools between a freezer or fridge and room temperature.
- Calibration models are fitted on 15–30 °C data and wrapped in split conformal prediction to give 90 % error bars.
- The models are then scored on colder and warmer data from separate recordings.
- Weighted conformal prediction (Tibshirani et al. 2019, arXiv:1904.06019) is tested for whether it *refuses* to give an interval where no calibration data exists.

**Goals:**
- Science fairs: GARSEF (regional), then the Texas state fair, then ISEF.
- A journal paper: NHSJS, with Review of Scientific Instruments as the stretch target. "RSI" here means **the journal**, not the summer programme.
- `docs/JOURNAL_NOTES.md` says honestly what is still missing for RSI.

**Hardware (bought and built by the owner):**
- GY-521 MPU-6050 breakout, I2C address 0x68. A second sensor at 0x69 (AD0 pin to 3.3 V) is planned but not wired.
- ESP32 DevKit, 30-pin, with a CH340 USB chip and a USB-C port.
- Breadboard and male-to-female jumper wires. Male pins join on the breadboard, because the wires can't go straight from the ESP32 to the sensor.
- Long USB-C cable to the laptop. Parts list with links: `docs/PARTS.md`.

**Software:**
- Laptop: Windows, Python 3.12 run as `py`, Arduino IDE 2.3.11 with board package **esp32 by Espressif 3.3.12**. Board setting: "ESP32 Dev Module", 115200 baud.
- Analysis: numpy, scipy, pandas, scikit-learn, matplotlib, tabulate, pytest, pyserial.
- CI: `.github/workflows/research-tests.yml` runs pytest on Python 3.12.

## 2. What was done, in order

The project grew out of a long chat that started with the bridge project.

1. **Bridge project finished.** The KW51 bridge vibration and uncertainty study was finished and moved into this repo as `bridge-uncertainty/` (manuscript v0.7).
   - It turned out Maes et al. (2022, MSSP 165, 108380) had already reported its main physics finding: a bilinear frequency–temperature relation caused by ballast frost.
   - That limited its novelty for a journal like RSI.
2. **Switch to this sensor project**, chosen by the owner. The reason: own measurements make a stronger, more original instrument paper than re-analysing a public dataset.
3. **Software built before any hardware:**
   - firmware (`firmware/thermcal_logger/thermcal_logger.ino`);
   - logger (`tools/log_serial.py`);
   - analysis package (`src/thermcal/`) and pipeline (`scripts/run_analysis.py`);
   - fake-data simulator (`scripts/make_simulated_data.py`);
   - docs: experiment plan, pre-registration, journal notes, parts list.
4. **Testing without hardware:**
   - The firmware compiles for Arduino Uno and ESP32. It also runs on a PC against a fake chip (`tests/host_mock/`).
   - The logger was tested through a pseudo serial port.
   - A recording checker was added (`tools/check_recording.py`).
   - 95 % ranges were added by resampling whole recordings.
5. **Parts:** the owner bought them. A breadboard was added to the parts list for two sensors, along with a wiring note and the voltage jumper.
6. **Wiring.** The owner wired one sensor with step-by-step help. Two mix-ups along the way:
   - male-to-female wires can't join two male pins, so matching pairs now meet on the breadboard;
   - the wrong board package ("Arduino ESP32 Boards") was installed first.

   `docs/wiring_one_sensor.png` and `docs/make_wiring_diagram.py` were added.
7. **Firmware uploaded to the real ESP32.** In the Serial Monitor the board printed about 0.99 g, a chip temperature of about 26.6 °C and gyro offsets of a few °/s.
8. **Restart and fridge-run guide written:** `docs/RESTART_AND_FRIDGE_RUN.md`.
9. **Logger fix:**
   - The problem: if the port couldn't be opened (the "could not open port COM5" error), the logger still left a stray `.json` file.
   - The fix: it now opens the port first, and on failure lists the ports it found (commit `da728c9`).
   - The ESP32 had moved to **COM8**. COM3, 4, 6 and 7 are Bluetooth.
10. **First real recording, `2026-11-26_room1`: 32 minutes at room temperature, all checks PASS.**
    - 0.0 % gaps, and 100 % of lines had n = 100.
    - Gravity 0.9553 g. Gyro mean at most 2.70 °/s. 0.8 % of seconds moving. Temperature 25.1–25.3 °C.
    - The files exist **only on the owner's laptop**. See section 7.
11. **Side project.** An "ESP32 thermostat" chat was started as a separate session, and a shopping list was given: OLED screen, AHT20 sensor, buttons, a 5 V relay and a 5 V fan.
    - That is separate from this research. The relay only ever switches the 5 V fan, never mains or house HVAC.
12. **This handoff file.**
13. **Docs session, 2026-12-28.** No new measurements and no code changes.
    - Drafted Note 1 at the bottom of `docs/PREREGISTRATION.md`, about the room test being made before signing. The original text is unchanged. The note is a **draft** until the owner checks and signs it.
    - Updated the README status, and changed COM5 to COM8 in the fridge guide.

## 3. Current status

**Works:**
- Hardware chain with one sensor (0x68) on the owner's laptop: ESP32 to USB to `log_serial.py` to CSV to `check_recording.py`. Proven by `2026-11-26_room1`.
- All 8 tests pass. Re-checked 2026-12-21 on Linux, Python 3.13: `8 passed in 26s`.
- The analysis pipeline runs end to end on **simulated** data. Coverage inside the range is 0.88–0.92 for a 0.90 target. That only shows the code is wired correctly; it says nothing about real sensors.

**Half-done:**
- Only 1 of the roughly 9–12 planned recordings exists, and it is a short room-temperature test. No fridge, freezer or warm runs yet.
- `docs/PREREGISTRATION.md` is **not signed**. It must be signed and committed before the first fridge or freezer run. There are two signature lines: the original one and the one under draft Note 1. The repo is public, so the owner may prefer to sign with their GitHub username.
- The second sensor (0x69) is not wired. The pre-registration says at least 6 runs per sensor and 2 sensors before looking at results.
- Real recordings are not in git (see section 7).

**Stale or broken:**
- `docs/EXPERIMENT_PLAN.md` line 37 still says the firmware "has never been run on real hardware". It now has, with one sensor at room temperature.
- The COM port can change again. It was last **COM8**; always check it first.
- `docs/RESTART_AND_FRIDGE_RUN.md` points to the folder `Documents → Arduino → Research-main → sensor-thermal-cal`, which is a ZIP download, not a git clone. Pulled updates won't appear there.
- The professor emails sent on 9 Nov (in `../bridge-uncertainty/`, OUTREACH_LOG) link to the old repo, which is now private, so those links are broken. Use https://github.com/apersonli55555/research instead.

## 4. Key decisions and why

- **Own measurements instead of public data:** this gives originality and a real instrument contribution, which suits RSI. The bridge project was dropped as the main RSI vehicle because of the Maes et al. (2022) overlap.
- **MPU-6050 + ESP32:** cheap (under $40 total), well documented, and has an on-chip temperature sensor. An Arduino Uno also works, and the firmware supports both.
- **Firmware averages 100 readings at 100 Hz into one line per second**, plus standard deviations. This keeps files small and lets movement be detected from the gyro standard deviation.
- **Targets:** gyro x/y/z (true value 0) and the accelerometer *magnitude* minus 1 g. Single accelerometer axes were rejected: a 1° tilt shifts them by about 17 mg.
- **Orientation doesn't matter, only stillness and consistency.** The sensor lies "naturally", tilted with gravity mostly on x. That's fine.
  - The sensor must not move during a run. The ESP32 may move, as long as it doesn't tug the sensor.
  - Logged as `--orientation natural`.
- **Preprocessing:**
  - drop the first 600 s (power-on warm-up);
  - drop seconds with gyro standard deviation > 0.5 °/s;
  - average 10-s blocks;
  - remove a per-run offset using the median over 20–30 °C.

  The offset step is needed because every power-on has its own bias.
- **Evaluation:**
  - leave one run out;
  - conformal calibration errors pooled by cross-validation over whole runs, not single seconds, because seconds within a run are not independent;
  - 95 % ranges from resampling whole recordings;
  - regions: cold < 15 °C, inside 15–30 °C, warm > 30 °C.
- **Models:** Linear, Quadratic, Cubic, Quadratic+heating-rate (thermal lag) and GBM.
- **Weighted conformal sets an infinite interval** where the calibration temperature density is below 1e-3 × its peak. This makes it refuse to extrapolate.
- **Pre-registration before data**, so the hypotheses can't be tuned to the results.
- **Heating method:** a fridge or freezer for cold, and a warm room or box for warm (45–50 °C maximum).
  - Rejected: ovens, heat guns, flames and boiling water, for safety and the risk of melting the plastic.
  - Silica gel and a sealed zip bag stop condensation when a cold board meets room air.
- **Files are never overwritten:** the logger refuses an existing run name. Raw CSVs are never edited.
- **Rejected for now:**
  - per-axis six-position accelerometer calibration;
  - other sensor models;
  - adaptive-width intervals.

  These are listed as exploratory in the pre-registration.

## 5. Next steps, in priority order

1. **Get the probe thermometer** (options in `docs/PARTS.md`), about 5 silica gel packets, a large zip bag and a small foam box or insulated lunch bag.
2. **Read and sign `docs/PREREGISTRATION.md`** and commit it before any cold run. Check draft Note 1 at the bottom, correct it if needed, delete its DRAFT line, then sign both places.
3. **First fridge run**, following `docs/RESTART_AND_FRIDGE_RUN.md` Part C. Takes about 5½ h:
   - 15 min on the table;
   - 2 h in the fridge;
   - 3 h back on the table.

   Use the current COM port and a new run name, for example `2026-11-28_fridge1` or the actual date. Run `check_recording.py` straight after. Write down times and thermometer readings in a notebook.
4. **Keep recording** until there are about 9 runs or more, mixing freezer, fridge and warm runs in mixed order.
5. **Wire the second sensor at 0x69:** AD0 to 3.3 V, sharing SDA, SCL, VCC and GND on the breadboard. Add `--unit 0x69=B` when recording. This meets the pre-registered "2 sensors" rule.
6. **Back up the data (do this first; it takes minutes):** put `data/raw/*.csv` and `*.json` in git, or at least somewhere other than one laptop (see section 7).
7. **After about 6 runs per sensor:** run `py scripts/run_analysis.py` and review `results/` and `figures/` honestly against the pre-registration.
8. **Tidy the stale docs:** the README and restart guide were done on 2026-12-28; `docs/EXPERIMENT_PLAN.md` line 37 is left (section 3).
9. **Writing:** fair board, then NHSJS, and judge whether the results are strong enough for RSI using `docs/JOURNAL_NOTES.md`. Follow-up emails to professors are optional and need the owner's explicit OK; never send them unasked.

## 6. How to run, build and test

**On the owner's Windows laptop.** Open cmd in the `sensor-thermal-cal` folder: in File Explorer, type `cmd` in the address bar.
```
py -m pip install -r requirements.txt
py -m serial.tools.list_ports -v
py tools/log_serial.py --port COM8 --run 2026-11-28_fridge1 --unit 0x68=A --orientation natural --note "fridge run 1"
py tools/check_recording.py data/raw/2026-11-28_fridge1.csv
py scripts/run_analysis.py
```
What each line does:
1. Installs the packages (once).
2. Finds the ESP32's port: look for "USB-SERIAL CH340".
3. Records. Stop with **Ctrl + C**, and close the Arduino Serial Monitor first or the port is busy.
4. Checks the recording: every line should say PASS.
5. Runs the analysis on the real recordings, only once there are enough runs.

**Logger options:** `--port` (required), `--run` (required, unique), `--orientation` (required), `--unit ADDR=NAME` (repeatable), `--note`, `--baud` (default 115200), `--out` (default `data/raw`).

**Analysis options:** `--simulated`, `--t-lo 15`, `--t-hi 30`.

**Firmware (only if it changes; it stays on the ESP32 after power-off):** Arduino IDE 2.3.11, then Boards Manager, then **esp32 by Espressif** 3.3.12. Board: ESP32 Dev Module, the right COM port. Open `firmware/thermcal_logger/thermcal_logger.ino` and click Upload.
- Serial output at 115200 baud: lines starting with `#` are comments (such as `# sensor 0x68 found`).
- Then the CSV header `ms,addr,n,ax,ay,az,gx,gy,gz,temp,sax,say,saz,sgx,sgy,sgz`.
- The firmware sends the mean of the raw counts (LSB) for each channel. Python converts them: accel ÷16384 to g, gyro ÷131 to °/s, and temperature with `io.temp_c` as raw/340 + 36.53 °C.

**Wiring (one sensor), on the breadboard's a–e side; each column holds two wires:**

| Column | Sensor wire | ESP32 wire | ESP32 pin |
|---|---|---|---|
| 1 | red (VCC) | red | 3V3 |
| 3 | black (GND) | olive-brown | GND |
| 5 | brown (SCL) | orange | D22 (GPIO22) |
| 7 | white (SDA) | yellow | D21 (GPIO21) |

**Tests and simulated pipeline (any OS; the 2 hardware-chain tests need g++ and Linux or macOS):**
```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/make_simulated_data.py
python scripts/run_analysis.py --simulated
```
- The tests should print `8 passed`.
- `make_simulated_data.py` writes FAKE data to `data/simulated/`, which git ignores.
- The simulated analysis takes about 4 minutes and writes `results/simulated/` and `figures/simulated/`.

## 7. Open questions and unresolved issues

- **Data backup:** the owner downloaded the repo as a ZIP to OneDrive (`...\Research-main\sensor-thermal-cal\data\raw\`), so `2026-11-26_room1.csv/.json` are not in git. Decide whether to:
  - clone the repo properly with Git for Windows and commit the raw data; or
  - upload the files through the GitHub web page.

  Raw data in a public repo is fine for open science, but it is the owner's call.
- **Gravity 0.9553 g is close to the checker's lower limit of 0.95.** It passes. But a run that reads slightly lower (cold can shift the scale) would show CHECK for gravity even if nothing is wrong.
  - The analysis uses the magnitude *change*, so this matters only for the checker.
  - Decide before cold runs whether to widen the limit. If you change it, write down why, and do it before the data comes in.
- **Is the first recording (32 min) analysis data or only a hardware test?** Draft Note 1 in the pre-registration proposes: a hardware test only, left out of the analysis. The owner has not confirmed this yet.
  - If confirmed, move both files out of `data/raw/` on the laptop (for example to `data/hardware_tests/`) before running `run_analysis.py`, which loads every CSV in `data/raw/`.
- **Second sensor:** the sensors came as a pack of 4 GY-521 boards (`docs/PARTS.md` item 1), so a second one should be on hand, but it hasn't been wired or tested. Wiring two on one breadboard needs AD0 on the second board tied to 3.3 V.
- **Thermometer:** the first choice was out of stock. Alternatives are in `docs/PARTS.md`. Not confirmed as ordered.
- **Fridge cable:** a flat USB cable through the fridge door seal is assumed to be fine. Check the door still closes fully.
- **No known code bugs.** The only bug found on real hardware (the stray `.json` on a port error) is fixed.

## 8. Important files

| File | What it does |
|---|---|
| `firmware/thermcal_logger/thermcal_logger.ino` | Sketch for ESP32 or Uno. Finds MPU-6050s at 0x68/0x69 and samples at 100 Hz. Each second it prints one CSV line per sensor: mean and standard deviation of 100 readings. |
| `tools/log_serial.py` | `main()`: opens the serial port first (listing ports on failure), writes `data/raw/<run>.json` (metadata: units, orientation, note, time) and `<run>.csv`. Refuses to overwrite. Ignores cut-off lines. |
| `tools/check_recording.py` | `check(path)`: per sensor, PASS/CHECK for length, one line per second, n = 100, gravity 0.95–1.05 g, mean gyro < 10 °/s, stillness (< 2 % moving), temperature range and stuck channels. |
| `src/thermcal/io.py` | `temp_c(raw)` and `load_runs(data_dir, block_s=10, warmup_s=600, max_gyro_std_dps=0.5)`: loads every run, converts units, drops warm-up and moving seconds, and makes 10-s blocks. |
| `src/thermcal/models.py` | `Poly` (degree 1–3), `QuadraticRate` (quadratic + dT/dt), `GBM`, `all_models()`. |
| `src/thermcal/conformal.py` | `quantile` (split-conformal ⌈(n+1)(1−α)⌉ rule), `density_ratio` (infinite weight outside calibration support), `weighted_halfwidths`. |
| `src/thermcal/evaluate.py` | `remove_run_offset` (median over 20–30 °C) and `evaluate(df, t_lo=15, t_hi=30, alpha=0.1)`: leave-one-run-out, coverage and width per region and model. |
| `src/thermcal/simulate.py` | `make(out_dir, n_units=2, hours=3, seed=0)`: FAKE recordings in the logger's format, for tests only. |
| `scripts/run_analysis.py` | Full pipeline: writes `results/` CSVs, `summary.md` and `figures/`, with 95 % ranges from resampling recordings. |
| `scripts/make_simulated_data.py` | Writes fake data to `data/simulated/`. |
| `tests/test_thermcal.py` | 6 tests: conformal coverage, weighted refusal, unit conversions, models, end-to-end pipeline, checker. |
| `tests/test_hardware_chain.py` + `tests/host_mock/` | 2 tests: compile the real `.ino` against a fake `Wire`/`Arduino` with g++ and compare its output; logger and loader through a pseudo serial port. |
| `docs/EXPERIMENT_PLAN.md` | Parts, wiring (including the 2-sensor note), protocol, safety, sanity checks. |
| `docs/RESTART_AND_FRIDGE_RUN.md` | Part A: restart after unplugging. Part B: what to prepare. Part C: the fridge run step by step. |
| `docs/PREREGISTRATION.md` | Hypotheses and fixed analysis choices, plus draft Note 1. **Unsigned.** |
| `docs/JOURNAL_NOTES.md` | Fit to RSI and NHSJS, and what is still missing. |
| `docs/PARTS.md` | Parts with Amazon links, including thermometer options. |
| `docs/wiring_one_sensor.png`, `docs/make_wiring_diagram.py` | Wiring picture and the script that draws it. |
| `results/simulated/`, `figures/simulated/` | Outputs from **fake** data. Never report them as results. |
| `data/raw/` | Real recordings go here. It is empty in git (`.gitkeep`). |

## 9. Secrets needed

**None.** This project uses no API keys, tokens or passwords: no `.env`, no cloud service. The serial port and Arduino IDE need no login.

The only credential involved anywhere is the owner's **GitHub sign-in**, used to push to `apersonli55555/research`, and it is never stored in the repo. Email outreach was done through the owner's own Gmail account, outside the repo.
