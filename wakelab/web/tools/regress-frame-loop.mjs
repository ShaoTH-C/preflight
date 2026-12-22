// two loops on one solver die with "Buffer already has an outstanding map pending"

import { SETTLE, open } from './cdp.mjs';

const url = process.argv[2] ?? 'http://127.0.0.1:4399/';
// slow enough that the middle click lands inside a batch
const CASE = '?re=100&cells=6&lx=16&ly=10&sor=24&tstats=40&field=vorticity&view=side'
  + '&b1=circle_-_1_5_5_0_1&run=0';
const DELAYS = [10, 40, 80, 150, 300];
const REPS = 3;

const ARMS = {
  'start': 'window.__click("toggle");',
  'start-pause':
    'window.__click("toggle"); await window.__wait(D); window.__click("toggle");',
  'pause-resume':
    'window.__click("toggle"); await window.__wait(D);'
    + ' window.__click("toggle"); window.__click("toggle");',
};

const page = await open(url);
try {
  await page.goto(new URL(CASE, url).toString());
  await page.evaluate(SETTLE);
  if (!await page.evaluate('window.__ready()')) {
    console.error('the page never became ready - is serve-dist.mjs running?');
    process.exit(2);
  }

  const settled = page.events.contexts.length;

  const results = {};
  for (const [arm, body] of Object.entries(ARMS)) {
    results[arm] = [];
    for (const delay of DELAYS) {
      for (let rep = 0; rep < REPS; rep++) {
        const r = await page.evaluate(`(async () => {
          // reset clears any earlier failure; toggle() refuses to run while one
          // stands. It also carries on running if the last arm left it that way,
          // and every arm starts from a paused page.
          window.__click("reset");
          await window.__wait(60);
          await window.__ready();
          if ((await window.__settle()).running === '1') {
            window.__click("toggle");
            await window.__wait(300);
          }
          ${body.replace(/\bD\b/g, String(delay))}
          await window.__wait(2500);
          const s = window.__status();
          return { delay: ${delay}, failed: s.error === '1', text: s.text.slice(0, 120) };
        })()`);
        results[arm].push(r);
      }
    }
  }

  let bad = 0;
  console.log(`${'arm'.padEnd(16)}failures   by delay (ms)`);
  for (const [arm, runs] of Object.entries(results)) {
    const failed = runs.filter((r) => r.failed);
    bad += failed.length;
    const spread = DELAYS.map((d) => `${d}:${
      runs.filter((r) => r.delay === d && r.failed).length}/${REPS}`).join('  ');
    console.log(`${arm.padEnd(16)}${String(failed.length).padStart(4)}/${runs.length}  ${spread}`);
    if (failed.length) console.log(`${' '.repeat(16)}${failed[0].text}`);
  }

  if (page.events.crashed.length) {
    console.log(`\nrenderer: ${page.events.crashed.join(', ')}`);
    bad++;
  }
  const reloads = page.events.contexts.slice(settled);
  if (reloads.length) {
    console.log(`\nthe page reloaded during the run (${reloads.join('; ')}).`
      + ' Serve a built dist rather than the dev server; Vite reloads on save.');
    bad++;
  }

  console.log(bad === 0 ? '\nPASS: one loop, however many times Start is pressed'
    : `\nFAIL: ${bad}`);
  process.exit(bad === 0 ? 0 : 1);
} finally {
  page.close();
}
