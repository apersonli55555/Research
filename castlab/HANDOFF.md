# CastLab: handoff for the next session

Read this first. It assumes no memory of earlier chats.

---

## 1. Project summary

**CastLab** is a free fishing website that combines everyday fishing tools with real research methods. Pick any lake or river and it:

- rates every hour of the next 7 days for fishing, with the reasons;
- shows which fish other people have reported nearby (sport fish and baitfish, with photos);
- suggests lures, line, rod and drag for the target species, matched to local baitfish and your own tackle;
- keeps a catch log and a trip log with Bayesian statistics;
- builds a 3D model of the shoreline with a water-level slider;
- simulates fishing-rod bending with a large-deflection beam model.

**Live site:** https://apersonli55555.github.io/Research/castlab/ (click "Explore with example data, no sign-up").

**Goal:** a polished, honest tool that a casual angler can use and a professor can take seriously. Nothing is faked: every number comes from a named public source, the user's own logs, or a clearly labelled simulation.

**Tech:**
- Plain HTML, CSS and JavaScript. No framework, no build step, no server, no backend.
- Vendored libraries in `castlab/vendor/`: Leaflet 1.9.4, Chart.js 4.4.7 (`chart.umd.js`), three.js r170 (`three.module.min.js`, ES module via an import map), `OrbitControls.js` and `RoomEnvironment.js` from three r170.
- Fonts from Google Fonts: Bricolage Grotesque, Instrument Sans, Instrument Serif.
- Data stays in the browser (`localStorage`, `sessionStorage`).
- Hosting: GitHub Pages, served from the `main` branch of `apersonli55555/Research`.
- Hardware: none. The 3D scenes need WebGL and degrade gracefully without it.

---

## 2. What we did, in order

1. **Started from nothing.** The Research repo held only a fall-detector page (`/index.html`); no CastLab code existed anywhere in the user's repos. The user chose to build it from scratch in `castlab/`.
2. **Built the engines with tests:** `stats.js` (Beta/Gamma functions, Bayesian logistic regression), `physics.js` (rod elastica solver, verified against Bisshopp & Drucker 1945 tables), `terrain.js` (DEM analysis, flood fill, shoreline tracing), plus `tests/run.js`.
3. **Built the app:** auth, router, dashboard, map, weather, BaitRadar, GearMatch (`app.js`), LureLab (`lurelab.js`), CastCheck twin (`castcheck.js`), rod simulator (`gearsim.js`), shared store (`store.js`).
4. **Made it reachable:** a guest mode with example data, then published to the Research repo's `main` so GitHub Pages serves it. Fixed a bug where `[hidden]` elements stayed visible (CSS `display` overrode the attribute; fixed with a global `[hidden]{display:none!important}`).
5. **Added field tools** (`field.js`, `astro.js`): Today page, fishing-time score, iNaturalist fish reports, catch log, BaitRadar and GearMatch suggestions for a spot, map click to name a water body (Nominatim).
6. **Switched best times to an hour-by-hour grid** and simplified the BaitRadar add-item form (optional details behind "More details").
7. **Visual redesign 1:** lake-chart identity (deep navy, depth-contour lines), new fonts, sentence-case labels.
8. **Removed Claude as a GitHub contributor.** Rewrote commit authorship and removed co-author lines on all branches (the user ran `git filter-branch` in Codespaces, since this session's force-push was blocked). Cleaned the `hangar` repo the same way. When the contributors sidebar stayed stale and GitHub Support declined (free plan), the user re-imported the Research repo to reset it, then re-enabled Pages. Renamed `CLAUDE.md` to `AGENTS.md`. Renamed branches to `fall-detection` and `hwm-stock-pitch`.
9. **Visual upgrades 2–4:** 48-hour score curve in the header, fish photo cards, score ring and weather icon, menu icons, 7-day outlook with sparklines, rank my spots, share image (1200×630 PNG), calendar export (.ics), Ctrl+K quick search, catch charts, auto-rotating 3D twin, installable app (PWA).
10. **Animated every part** (`motion.js`): scroll reveals, count-ups, tab transitions, charts growing in, 3D camera fly-in, one-time rod demo. All off under "reduce motion".
11. **Made the fishing-time score more accurate:** three weather models averaged with a confidence flag, water temperature from the nearest USGS gage (or estimated), species timing from iNaturalist report times, cloud cover, and a "Test it against my trips" backtest.
12. **Editorial scroll-story landing** (`story3d.js`, inspired by a screen recording of a coffee site the user liked): a procedural 3D crankbait that changes across five chapters, on warm paper with large serif type. Replaced the earlier `landing3d.js`. The app's light theme moved to warm paper to match.
13. **CS50 final-project question:** advised **not** to submit CastLab as-is (see decisions).
14. **Separate project:** prepared revision materials for a finance paper submission to Annals of Operations Research. Those files are **not** in this repo (see section 7).

---

## 3. Current status

**Works (live, tested before the last publish):**
- All pages: Today, Fishing map, Weather & best times, Catch log, BaitRadar, GearMatch, Research dashboard, LureLab, CastCheck twin, Rod physics, Methods & exports, Account & data.
- `node castlab/tests/run.js`: **65 passed, 0 failed** (Node v22.23.5).
- The browser walk-through (`tests/browser_smoke.cjs`) passed with 0 errors before the last publish, plus separate checks of every feature in this list.

**Broken or fragile:**
- **Open-Meteo returns HTTP 429** when one machine makes many requests (this happened repeatedly from the cloud test sandbox). The site retries 3 times (`U.fetchWeather` in `store.js`), caches forecasts for 15 minutes in `sessionStorage`, and shows "No forecast right now" with a clear message. Real visitors on their own connections are unlikely to hit it.
- **USGS Water Services drops connections intermittently** (seen as `000` responses and CORS errors in tests). `waterGauge()` in `field.js` falls back to the air-temperature estimate and the "Data used" panel says so.

**Half-done:** nothing mid-edit. Everything is committed and live.

---

## 4. Key decisions and why

| Decision | Why | Rejected alternatives |
|---|---|---|
| **No server; data in the browser** | Free hosting, nothing personal leaves the device | A backend (cost, accounts, privacy). Consequence: catches can't be shared between CastLab users |
| **Local accounts with PBKDF2-SHA-256** (`hashPw` in `store.js`), guest mode | Lets a visitor try everything with one click | Requiring sign-up |
| **Honest data rules** | Nothing pre-filled; simulated records tagged `source: "simulated"` and never pooled with real ones; scores labelled as rules of thumb | Claiming an accuracy figure for the score |
| **Keyless public data sources only** | No secrets to manage | Paid APIs |
| **Vendored libraries** | No runtime CDN dependency | CDN links |
| **GitHub Pages from Research `main`** | Free, one link that works | claude.ai Artifact (blocks external fetches and downloads); raw.githack.com (served an ad page in browsers) |
| **Nominatim for water-body names** | Reachable with CORS | Overpass API (unreachable from the build sandbox) |
| **Forecast API `past_days` for history** | Gives up to 92 days of past model weather | Open-Meteo archive API (unreachable from the sandbox) |
| **Fishing-time score as a transparent weighted rule** (`scoreHour` in `astro.js`; weights light 0.28, pressure 0.18, wind 0.14, moon 0.10, water temperature 0.15, species timing 0.15; missing inputs dropped and the rest renormalised) | Explainable; each input is real data | A trained model (no catch data to train on) |
| **Species timing = species share of reports ÷ all-fish share per hour** (`timingProfile`) | Removes "when people are out" bias | Raw report counts by hour |
| **Own design inspired by a video**, not a copy | The video was another studio's coffee site ("Pour/Play") | Recreating that site |
| **Commits only under the owner's name, no AI attribution** | Owner's explicit wish; rules in `/AGENTS.md` | AI co-author lines |
| **Reword AI-use disclosures in research papers** to "an AI coding assistant", not remove them | Science fairs and journals require disclosure | Deleting disclosures |
| **Don't submit CastLab to CS50x as-is** | Almost all code was AI-written; CS50 requires the essence of the work to be your own and AI use cited in code comments | Submitting it uncited |
| **From the design-skills repo** (`freshtechbro/claudedesignskills`), used only the ideas (WebGL hero, staggered reveals, micro-interactions) | The site is plain JS | Adding React, Rive, Spline or GSAP |

---

## 5. Next steps, in priority order

1. **Delete two leftover branches** in `apersonli55555/Research` by hand on GitHub (Branches page, trash icon). The owner approved both deletions, but GitHub refused them from the assistant's cloud session (HTTP 403, last tried 31 December 2026).
   - `claude/blissful-mayer-y3gaf5`: every commit is on `main`.
   - `claude/confident-mccarthy-wgqgtl`: identical to `hwm-stock-pitch`.

   **Keep the other `claude/*` branches.** Each holds commits that are not on `main`, `fall-detection` or `hwm-stock-pitch` (checked 28 December 2026):
   - `claude/beautiful-brown-gdjzcq`: vision research and paper, 143 such commits. An earlier version of this file wrongly said it was safe to delete.
   - `claude/exciting-albattani-lx4s2w`: Estuary pitch, 5 such commits.
   - `claude/sleepy-ride-s62ae2`: newer bridge project work, 4 such commits.
   - `claude/happy-meitner-opo2yj`: bridge study. Emails to professors link to it.

   Before deleting any branch, check that this prints nothing: `git log origin/<branch> --not origin/main origin/fall-detection origin/hwm-stock-pitch`.
2. **If this becomes a CS50x final project:** build a part yourself, for example a Python Flask + SQL backend that stores catches so users can see each other's reports. Cite AI use in code comments and the README.
3. Shared catch reports between CastLab users (needs that backend).
4. Validate the fishing-time score once users have logged enough trips (`backtest()` in `field.js` already does the per-user check).

---

## 6. How to run, build and test

No dependencies to install for the site itself.

```bash
git clone https://github.com/apersonli55555/Research.git
cd Research/castlab
python3 -m http.server 8000      # then open http://localhost:8000
```

Geolocation and the install-as-app button need `localhost` or HTTPS.

**Numerical tests** (Node 18 or later):

```bash
node castlab/tests/run.js        # expect: 65 passed, 0 failed
```

**Browser walk-through** (needs Playwright with Chromium; uses the network for live data):

```bash
npm install playwright           # if not already installed
node castlab/tests/browser_smoke.cjs /path/to/screenshot/folder
```

It starts its own server on port 8765. If the proxy setting `HTTPS_PROXY` is present it passes it to Chromium. Failures that mention `api.open-meteo.com` or `waterservices.usgs.gov` are usually rate limits or network drops, not code bugs; rerun.

**Publish:** commit and push to `main`. GitHub Pages redeploys in about a minute. If the live site shows "There isn't a GitHub Pages site here", re-enable it: repo **Settings → Pages → Deploy from a branch → `main`, `/ (root)` → Save**.

**Commit identity** (required by `/AGENTS.md`):

```bash
git config user.name "apersonli55555"
git config user.email "apersonli55555@gmail.com"
```

No `Co-Authored-By`, session links or "Generated with" lines.

---

## 7. Open questions and unresolved issues

- **`hangar` repo contributors sidebar** still listed "claude" even though GitHub's API (`/repos/apersonli55555/hangar/contributors`) returns only `apersonli55555` and `hangar-bot`. It's a GitHub cache problem; free accounts can't open a support ticket for it. Options: wait, ask on GitHub Community, or re-import the repo as was done for Research (that would drop its 11 pull requests and require reconnecting `hangar-bot`).
- **Is the fishing-time score useful?** Not validated beyond the per-user backtest.
- **Separate project, not in this repo:** the AOR paper revision materials (expert review PDF, 100-step tracker, drafts, `drafts.py`, `build_xlsx.py`, their own `HANDOFF.md`) were staged for a new private repo `apersonli55555/project-handoffs`. That repo had **not** been created by the end of the session (checked again on 21 December 2026), so those files were **not saved** anywhere on GitHub; recover them from the original uploads if needed. Its open questions: which repo holds the paper and code; which AI tools were used; the special issue's exact title and 15 January 2027 deadline; whether Chen et al. (arXiv 2611.10956) really compares no-trade bands; 17 reviewer-computed numbers still need rerunning in the author's pipeline.

---

## 8. Important files

All paths are inside `castlab/`.

| File | Lines | What it does |
|---|---|---|
| `index.html` | 593 | Every page's markup; landing story (`#authView`); loads all scripts |
| `css/castlab.css` | 350 | Theme tokens (light warm paper, dark navy), layout, components, story styles, animations |
| `js/store.js` | 148 | `Store` (local accounts, `register`, `login`, `guest`, collections, export/import) and `U` helpers (`fetchWeather`, `usgsSites`, `usgsSeries`, CSV, downloads, charts) |
| `js/app.js` | 310 | Router (`route`), auth UI, guest setup, `CL.SPECIES` table, dashboard, map, weather charts, BaitRadar, GearMatch (`recommend`), exports, account, simulated demo (`CL.generateDemo`) |
| `js/field.js` | 448 | Today page (`refreshHome`, `heroCurve`, `gauge`), scoring pipeline (`CL.bestTimes`, `ensemble`, `waterGauge`, `speciesTiming`, `daysOf`), week view (`timesHTML`), iNaturalist (`CL.localFish`), catch log, bait and gear advice (`CL.baitAdvice`), map lookup (`CL.mapClick`), share image, calendar, spot ranking, `backtest` |
| `js/astro.js` | 89 | Sun and moon positions and events (SunCalc-style), `scoreHour`, `tempFit` and `TEMP_PREF`, `timingProfile`, `windows` |
| `js/stats.js` | 173 | Special functions, conjugate posteriors, `logisticFit` (Newton + Laplace), scoring rules |
| `js/physics.js` | 174 | `solveRod` (elastica, RK4 shooting), `fitModulus`, `compatibility`, `optimize` |
| `js/terrain.js` | 134 | `decodeTerrarium`, `slopeDeg` (Horn), `detectWater`, `flood`, `shoreline` (marching squares), transects |
| `js/lurelab.js` | 318 | Session log, estimates, `fitModel`, predictions, experiments, `prequential` validation |
| `js/castcheck.js` | 251 | Shoreline twin (ES module): terrain loading, 2D/3D rendering, USGS stage history, GPS observations |
| `js/gearsim.js` | 184 | Rod simulator UI: comparison, animation, compatibility, optimisation, bench test |
| `js/motion.js` | 101 | Page and scroll reveals, count-ups, cursor glow, Ctrl+K palette, PWA registration, story chapter reveals |
| `js/story3d.js` | 134 | Landing story 3D scene (ES module): procedural crankbait, score tube, baitfish school, paint patterns, water ripples, all driven by scroll |
| `sw.js`, `manifest.webmanifest`, `icon.svg` | | Installable app: network-first offline cache (`castlab-shell-v1`) |
| `tests/run.js` | 101 | 65 numerical checks against closed-form and published values |
| `tests/browser_smoke.cjs` | 54 | Playwright walk-through of every section |
| `README.md` | | Feature list, data sources and verification summary |
| `HANDOFF.md` | | This file: status, decisions, next steps and how to run, for a new session |
| `/AGENTS.md` (repo root) | | Commit-attribution rules for AI assistants |

**Browser storage keys** (not secrets): `localStorage` `castlab.users.v1`, `castlab.session.v1`, `castlab.data.<userId>`, `castlab.theme`; `sessionStorage` caches `castlab.wx.*`, `castlab.ens.*`, `castlab.wt.*`, `castlab.tsp.*`, `castlab.tall.*`.

---

## 9. Secrets needed

**None.** CastLab uses only public, keyless services: Open-Meteo, USGS Water Services, iNaturalist, OpenStreetMap tiles and Nominatim, AWS Terrain Tiles, Google Fonts. There are no API keys, tokens, `.env` files or passwords in the repo, and nothing needs re-entering.

User passwords for CastLab accounts are created by each visitor and stored only as PBKDF2 hashes in their own browser.
