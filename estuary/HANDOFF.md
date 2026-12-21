# Estuary handoff

Handoff notes for the `estuary/` project in the `apersonli55555/Research` repo, so a new session can continue the work.
Last updated 21 Dec 2026, after the file audit. Branch: `claude/exciting-albattani-lx4s2w`.

## 1. Project summary

**What it is:** a rewritten version of the user's "Project Estuary" pitch deck. The original was a 16-slide PDF, `Project_Estuary_Pitch.pdf`, uploaded in chat and **not in the repo**. It pitched a Gulf Coast inshore fishing-rod brand that would be made overseas and sold in the US.

**Goal:** turn the deck into a differentiated, commercially realistic brand plan, written from the point of view of a founding partner, rod engineer, industrial designer, manufacturing specialist and investor. The user's rules:
- Challenge every unsupported assumption.
- Never invent supplier quotes, test results or customer traction.
- Make the products genuinely different from white-label rods.

**Deliverable:** one self-contained web page, `estuary/index.html`, published as a private claude.ai artifact:
https://claude.ai/artifact/JqPpUsPpvPMjY4kRMYymAh (currently version 3).

**Tech:**
- Plain HTML, CSS and JavaScript in a single file, with no build step.
- 3D: three.js **r128**, loaded from cdnjs (`https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js`).
- Camera controls: OrbitControls from jsDelivr (`https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js`). It attaches to the global `THREE`.
- Fonts from Google Fonts: Barlow Condensed (headings), Source Serif 4 (body), IBM Plex Mono (drawing labels).
- Charts are hand-written inline SVG with no chart library.
- No backend, no data storage, no API keys. The only `localStorage` use is the remembered theme (`estuary-theme`).
- No hardware.

## 2. What we did this session, in order

1. **Read the 16-page PDF deck.** It covered a thesis, competitors (Shimano Zodias B, Waterloo Salinity, Okuma Pulse Wave, Daiwa Ardito-TR, St. Croix Avid Inshore) and three rods: Flats 70M $159, Channel 72MH $179 and Transit 70M $189. It also had a $42 landed cost, $47.02 blended contribution, a $60K pilot and a $2–3M exit idea.
2. **Researched 2026 facts** with web search:
   - The Supreme Court struck down the IEEPA tariffs on 20 Feb 2026.
   - The 10% Section 122 tariff expired on 24 Jul 2026.
   - New Section 301 duties of 10–12.5% now apply to most partners. Taiwan's MFN plus §301 is capped near 10%.
   - HTS 9507.10 carries a 6% MFN rate.
   - Federal excise tax under 26 USC §4161 is 10%, capped at $10 per rod. No inflation indexing of the rod cap was found.
   - St. Croix Avid Inshore sells for about $240–320 street.
3. **Built version 1** (commit `fede190`): a dark editorial page with:
   - a three.js rod configurator with swappable parts and animations
   - a table of twelve challenged assumptions
   - a product line
   - engineering SVG drawings and a test plan
   - a competitor table
   - logo concepts, palette and packaging
   - a factory scorecard
   - an itemized cost (BOM) table and a landed-cost chart
   - an interactive financial model with a tornado chart and heatmap
   - marketing, exit scenarios and next steps
   - Published it as an artifact and committed it.
4. **The user asked to "make it look less AI"** (commit `96280c3`):
   - Restyled it as a light printed spec document: section numbers in the margin, tables on rules, native radio buttons, figure captions.
   - Rewrote all the copy in a plain first-person voice.
   - Replaced the jargon (FOB, CAC, DTC, contribution) with plain words in the labels.
   - Rebuilt the page by assembling `top.html` with the existing `<script>` using Python, in the scratchpad. Those helper scripts are gone and are not needed.
5. **The user asked for more detailed, colorful 3D and US best-seller data** (commit `8b90c2a`):
   - Added a sunrise marsh scene: sky gradient, animated water, marsh-grass instances, sun sprite and fog.
   - Added rod details: burl cork rings, butt cap with E emblem, anodized hood/nut/winding check, a signature wrap with gold bands, a detailed reel, and a two-tone lure with eyes and hook.
   - Added new option groups: hood color, reel accent, braid color and lure color, plus Redfish copper and Speckled trout blanks and gold metallic trim.
   - Added the new **section 2, "What Americans buy"**, with angler counts, a tackle sales figure, rough rod-unit math, an Amazon unit-estimate chart and an inshore price-ladder chart.
   - Added **PENN** (Carnage III and Battalion II) to the competitor and assumption tables.
   - Renumbered the sections to 1–11.
6. **Wrote this HANDOFF.md.**

Every session commit is authored as `apersonli55555`, as `AGENTS.md` requires.

## 3. Current status

**Works.** Verified in headless Chromium (Playwright with SwiftShader) at 1360 px and 400 px wide, in light and dark mode:
- No console errors.
- No horizontal page scroll on a phone (`scrollWidth` = viewport width).
- 3D views: Full rod, Handle, Guides, Tip.
- Animations: Load test, Parts apart, Unlock handle (Keel Lock only), Reel on/off, Turn slowly.
- Swapping a part animates it out and in, and updates the readouts (FOB, landed + excise, retail, profit per rod) and the cost table in section 7.
- The financial model's inputs recompute the KPIs, unit economics, three-year P&L, tornado chart and heatmap.
- The duty presets set the duty rate: base 6%, Taiwan 10%, Vietnam 18.5%, China 35%.

**Rough edges, not broken:**
- In the Full rod view the water looks fairly light teal, and the sunrise glint strip is wide. That's acceptable, but it could be tuned in `initThree` (the water `MeshPhongMaterial`, `rim` light).
- The marsh grass is simple 4-sided cones and looks spiky up close.
- In Parts apart, the handle parts separate only slightly along the rod.
- The Speckled trout blank texture has a faint seam where the UV wraps around.

**Half-done:** nothing is mid-edit. The working tree was clean before this file was added.

## 4. Key decisions and why

- **Differentiation comes from three features, not "cheaper":**
  - A per-rod measured spec card plus public batch pages, adapted from the Common Cents System.
  - Salt-service design and parts.
  - The **Keel Lock** modular handle in Phase 2, gated on fatigue and break tests.
  - Rejected: "without the luxury markup" value positioning, because Okuma and Abu Garcia own value at scale.
- **Prices raised to Flats $199 and Channel $219.** At the deck's $159/$179, wholesale leaves about $15–20 a rod. The rule is landed cost ≤ 24% of retail before selling through shops. The bench shows this as a colored gate.
- **The travel rod moved to Phase 3.** Four-piece ferrules are the hardest engineering, for an unproven market. The Keel handle became Phase 2 because it sells to existing owners.
- **Start on factory mandrels with our own layup.** Custom mandrels come later, with tooling and IP ownership written into the contract.
- **PENN Carnage III ($199.95–229.95 list) is the main rival.** The deck had missed it.
- **The name "Estuary" may be weak because it is descriptive.** Recommended: run a USPTO knockout search in Class 28 first. The fallback is a coined company name with "Estuary" as the line name. Tidewright, Brackline and Saltgauge are suggested and not cleared.
- **Logo: "Staff E",** taken from the E-pattern marks on tide gauges.
- **Honesty rules:**
  - Every estimate is labeled `[estimate]` or `[my rough math]`.
  - The spec card mock-up keeps blank fields.
  - Creators and partners are roles, with no names.
  - Unsupported claims were removed, such as "hundreds of reviews" and "$30–80" volume-rod prices.
  - The Amazon figures are third-party estimates from ASINSIGHT and are labeled as such.
- **Visual direction after the user's feedback:**
  - The dark dashboard look (rounded cards, pills, mono eyebrows, mint accent) was rejected as "looks AI".
  - It was replaced with a light document style and one brick-red accent (`--accent:#b1361e`, "gauge red").
  - The 3D scene keeps its own sunrise colors in both themes.
- **Format:** an HTML artifact rather than a PPTX, Docs or Slides file, because the user wanted an interactive 3D rod with swappable parts.
- **three.js r128 global build plus OrbitControls `examples/js`.** These are UMD builds that work in the artifact's script allowlist without ES modules.

## 5. Next steps, in priority order

These are for the user's real-world plan. Only the Lunar New Year date is fixed; the rest are targets the user set and can move.

1. **By 18 Dec 2026 (now overdue):** run a trademark knockout search on ESTUARY plus three coined alternatives at https://tmsearch.uspto.gov/ in Class 28.
2. **Send by 15 Jan 2027:** RFQ pack (Figs. 1–3, BOM, test plan, NNN agreement) to three factories in Taiwan, Vietnam and China. Ask for itemized FOB at 300, 500 and 1,000 units. Lunar New Year is 6 Feb 2027, so expect quotes in March.
3. **By 31 Jan 2027:** interview 30 anglers and 10 shops, including a price test at $179, $199 and $219.
4. **By 28 Feb 2027:** build the measuring rig and measure six borrowed benchmark rods: Avid Inshore, Salinity, Pulse Wave, Teramar and a Carnage III.
5. **Optional, July 2027:** ICAST in Orlando, only if samples are ready. It is trade-only, so check eligibility.

Possible page improvements, only if the user asks:
- Tune the water and glint.
- Improve the grass.
- Add a real fish model during the load test.
- Re-check prices and tariff status before sharing the page.

## 6. How to run, build and test

There is no build step and nothing to install for the page.

```bash
# view locally (any static server; needs internet for the CDN scripts and fonts)
cd estuary && python3 -m http.server 8000   # then open http://localhost:8000/
```

**Automated check:** `estuary/check.js` loads the page in headless Chromium at desktop (1360 px) and phone (400 px) widths, in light and dark mode. It:
- reports any page or console errors
- reports any sideways overflow (`scrollWidth` wider than the viewport)
- saves screenshots of the 3D stage (full, handle, load test) and section 2

It exits 1 if any check fails. It needs Playwright and Chromium, which the cloud container has preinstalled. Elsewhere, run `npm i playwright && npx playwright install chromium`. It also needs internet for the CDN scripts and fonts.

```bash
node estuary/check.js                 # screenshots go to estuary/check-out/ (git-ignored)
node estuary/check.js /some/other/dir # or choose where they go
```

Last run (21 Dec 2026): all four combinations had scrollWidth equal to the viewport and no errors, and it printed `CHECK PASSED`.

**To republish the artifact,** use the Artifact tool with `file_path` set to `estuary/index.html`.
- From a new conversation, also pass `url: https://claude.ai/artifact/JqPpUsPpvPMjY4kRMYymAh`, and run `action: "read"` first, or a new URL gets created.
- The artifact is private, so it must be shared from its Share menu before others can open it.

**To check the chart palette,** use the dataviz skill's `scripts/validate_palette.js`. Validated categorical palettes:
- Light: `#0b8a6c,#2d64b0,#b5651d,#a2458f`
- Dark: `#3fae94,#5b8fd6,#d08a3e,#c46bb0`

**Git rules** are in `AGENTS.md`:
- Set `git config user.name "apersonli55555"` and `user.email "apersonli55555@gmail.com"`.
- Add no AI attribution and no Co-Authored-By trailers.
- Check authorship with `git log --format='%an <%ae> | %cn'`.

## 7. Open questions and unresolved items

- All costs are unquoted estimates: FOB $34–64 for Flats as configured (base $45.20), and landed + excise about $68 at 18.5% duty. They need real RFQs.
- The duty for each country needs a licensed customs broker. The new §301 duties face legal challenges and could change.
- Whether the $10 FET cap on rods is inflation-indexed was not confirmed. Check IRS Pub 510 or the yearly Rev. Proc.
- DTC shipping cost for an ~88×4×4 in, 2 lb box is unquoted, because of long-parcel surcharges.
- Shimano's current inshore models and prices (Teramar) were not verified (`[to do]` in the competitor table).
- US rod unit sales are not public; the page shows a rough 16–40M rods a year. Real data comes from paid Southwick or Circana reports.
- The Gulf slice (~125K rods a year at $150+) rests on two guesses applied to NOAA's 2015 count of 2.5M Gulf anglers.
- The Keel Lock joint and the measured-card claims are untested. "Nobody publishes per-rod data" comes only from public product pages and must be re-checked before any "first" claim.
- Trademark status of ESTUARY and the alternatives is unknown.
- The original PDF deck is not in the repo. The user can add it if a future session needs it.

## 8. Important files

- `estuary/index.html` holds the whole product: about 1,490 lines and 137 KB. Its structure, top to bottom:
  - **Head and style:** `<title>Estuary Rod Co.</title>`, Google Fonts link, then the CSS tokens in `:root`. The page is light-first, with dark values under `prefers-color-scheme` and `[data-theme]`.
  - **Hidden SVG `<defs>`:** `#staffE` (the logo E) and `#hatch`.
  - **Bench:** `#stage` (canvas host), the toolbar buttons `data-view`, `#bLoad`, `#bExplode`, `#bDetach`, `#bReel` and `#bSway`, the option form `#cfg` with groups `#g-model`, `#g-handle`, `#g-seat`, `#g-guides`, `#g-finish`, `#g-trim`, `#g-hood`, `#g-reel`, `#g-line` and `#g-lure`, the readouts `#rFob`, `#rLand`, `#rMsrp` and `#rCon`, and `#specline`.
  - **Sections:**
    1. `#verdict`: assumption table and status table
    2. `#us-market`: charts `#amzChart` and `#ladder`
    3. `#product`: line table `#prodTable`
    4. `#engineering`: `#dwElev`, the inline cross-section, Keel joint and fixture SVGs, `#taperBody`, test plan
    5. `#competition`
    6. `#brand`: logos and the packaging SVG
    7. `#sourcing`: `#bomBody`, `#landSvg`
    8. `#model`: inputs `#fm`, `i-*`, `u0–u2`, `d0–d2`, `f0–f2`, `x0–x2`; outputs `#ueBody`, `#plBody`, `#tornado`, `#heat`
    9. `#market`
    10. `#exit`
    11. `#next`
  - Then the footer sources.
  - **Script data:** `MODELS`, `HANDLES`, `SEATS`, `GUIDES`, `FINISH`, `TRIM`, `HOOD`, `REEL`, `LINE`, `LURE`, `COMMON` and `cfg` (the current selection).
  - **Script financial model:** `BASE` (defaults), `FM` (live inputs), `DUTY` (presets), `DRIVERS` (tornado inputs).
  - **Script economics:** `unit(fob, p, msrpOverride)` returns per-rod DTC and wholesale contribution. `year(i, p)` returns a year's P&L. `configCost()` returns the BOM for the configurator.
  - **Script UI:**
    - `chips()` builds the radio groups.
    - `updateReadout()` drives the bench numbers, the BOM table and `drawLanded()`.
    - `renderModel()` drives the KPIs, the tables, `drawTornado()` and `drawHeat()`.
    - `drawMarket()` draws the section 2 charts.
    - `onConfig(key)` and `refreshAll()` handle updates.
  - **Script 3D,** inside `initThree()`:
    - scene, sky, fog, water `waves(t)`, marsh `InstancedMesh`, sun sprite, environment map via `PMREMGenerator`
    - textures `corkTex`, `evaTex`, `knurlTex`, `speckTex`, `burlTex`, `emblemTex`
    - shared materials `M.*`, flagged `userData.shared`
    - the bent blank: `computeCurve()`, `at(s)`, `radius(s)` and `updateBlank()`, with a custom `BufferGeometry` that has UVs
    - parts: `buildHandle()`, `buildSeat()`, `buildGuides()` and `buildReel()`, plus the lure
    - placement and swaps: `place()`, `swap()` (animated swap) and `setOpacity()`
    - camera: `goView()` and `VIEWS` (full, handle, guides, tip, explode)
    - `frame()`: the animation loop, with load-test bend, explode, detach, sway pivot and line through the guide rings
    - public API `three.finish()`, `three.trim()`, `three.colors()` and `three.rebuild(key)`
- `estuary/HANDOFF.md` is this file.
- `estuary/check.js` is the Playwright check script described in section 6.
- `estuary/.gitignore` ignores `check-out/`, the screenshot folder `check.js` writes by default.
- `AGENTS.md` (repo root) sets the commit-attribution rules for AI assistants.
- The repo's other projects (`castlab/`, `bridge-uncertainty/`, `sensor-thermal-cal/`, the root `index.html`) were not touched this session.

## 9. Secrets needed

**None.** The Estuary page uses no API keys, tokens or passwords. The CDN scripts and Google Fonts are public. Nothing secret is in the repo. Publishing the artifact uses the user's own claude.ai sign-in, and pushing uses the session's GitHub access. Neither is stored in the project.
