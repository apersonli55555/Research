// Visual and error check for estuary/index.html.
// Usage: node estuary/check.js [outDir]   (needs Playwright + Chromium; internet for CDN scripts and fonts)
// Prints page errors and horizontal-overflow widths, and saves screenshots of the 3D stage and the market section.
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');

const page = 'file://' + path.resolve(__dirname, 'index.html');
const out = path.resolve(process.argv[2] || path.join(__dirname, 'check-out'));
fs.mkdirSync(out, { recursive: true });

(async () => {
  const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'] });
  let failed = false;
  for (const [name, vp] of [['desktop', { width: 1360, height: 900 }], ['phone', { width: 400, height: 860 }]]) {
    for (const scheme of ['light', 'dark']) {
      const p = await b.newPage({ viewport: vp, colorScheme: scheme });
      const errs = [];
      p.on('pageerror', e => errs.push(e.message));
      p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
      await p.goto(page, { waitUntil: 'networkidle' });
      await p.waitForTimeout(2000);
      const sw = await p.evaluate(() => document.documentElement.scrollWidth);
      if (sw > vp.width || errs.length) failed = true;
      console.log(`${name}/${scheme}: scrollWidth ${sw} (viewport ${vp.width}), errors: ${errs.length ? errs.join(' | ') : 'none'}`);
      if (name === 'desktop' && scheme === 'light') {
        const st = await p.$('#stage');
        await st.screenshot({ path: path.join(out, 'stage-full.png') });
        await p.click('[data-view="handle"]'); await p.waitForTimeout(1300);
        await st.screenshot({ path: path.join(out, 'stage-handle.png') });
        await p.click('[data-view="full"]'); await p.waitForTimeout(900);
        await p.click('#bLoad'); await p.waitForTimeout(1600);
        await st.screenshot({ path: path.join(out, 'stage-load.png') });
        await (await p.$('#us-market')).screenshot({ path: path.join(out, 'market.png') });
      }
      await p.close();
    }
  }
  await b.close();
  console.log(failed ? 'CHECK FAILED' : 'CHECK PASSED', '- screenshots in', out);
  process.exit(failed ? 1 : 0);
})();
