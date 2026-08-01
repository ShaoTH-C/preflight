import { SETTLE, open } from './cdp.mjs';

const url = process.argv[2] ?? 'http://127.0.0.1:4399/';
const REBUILDS = Number(process.argv[3] ?? 30);
// three sections, so the per-body buffers are allocated too
const CASE = '?re=100&cells=8&lx=20&ly=12&sor=24&tstats=40&field=vorticity&view=side'
  + '&b1=naca_0012_1_6_6_0_1&b2=naca_0012_0.5_10_6_0_1&b3=naca_0012_0.4_14_6_-2_1';

// wrapped before the page loads, so its first device counts
const COUNTER = `
(() => {
  const g = { devices: 0, deviceFreed: 0, buffers: 0, bufferFreed: 0, lost: [] };
  window.__gpu = g;
  const request = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...args) {
    const device = await request.apply(this, args);
    g.devices++;
    device.lost.then(i => g.lost.push(i.reason + ': ' + i.message));
    const freeDevice = device.destroy.bind(device);
    device.destroy = () => { g.deviceFreed++; return freeDevice(); };
    const create = device.createBuffer.bind(device);
    device.createBuffer = (desc) => {
      const buffer = create(desc);
      g.buffers++;
      const freeBuffer = buffer.destroy.bind(buffer);
      buffer.destroy = () => { g.bufferFreed++; return freeBuffer(); };
      return buffer;
    };
    return device;
  };
})();`;

const page = await open(url);
try {
  await page.inject(COUNTER);
  await page.inject(SETTLE);
  await page.goto(new URL(CASE, url).toString());
  if (!await page.evaluate('window.__ready()')) {
    console.error('the page never became ready - is serve-dist.mjs running?');
    process.exit(2);
  }
  await page.evaluate('window.__settle()');
  const settled = page.events.contexts.length;

  const marks = [];
  for (let i = 1; i <= REBUILDS; i++) {
    const r = await page.evaluate(`(async () => {
      window.__button("Reset").click();
      await window.__wait(60);
      await window.__ready();
      const s = await window.__settle();
      return { gpu: window.__gpu, error: s.error, text: s.text.slice(0, 120) };
    })()`);
    if (r === undefined) {
      console.log(`the JS context went away at rebuild ${i}.`);
      console.log(page.events.crashed.length
        ? `renderer: ${page.events.crashed.join(', ')}`
        : 'no crash was reported, so the page most likely reloaded - serve a built'
          + ' dist rather than the dev server, which reloads on save.');
      process.exit(1);
    }
    if (r.error === '1') {
      console.log(`the page failed at rebuild ${i}: ${r.text}`);
      process.exit(1);
    }
    if (i === 1 || i % 10 === 0 || i === REBUILDS) marks.push({ i, ...r.gpu });
  }

  console.log(`${'after'.padStart(5)}   ${'devices'.padEnd(22)}${'buffers'.padEnd(24)}unreclaimed`);
  for (const m of marks) {
    const devices = `${String(m.devices).padStart(3)} made / ${String(m.deviceFreed).padStart(3)} freed`;
    const buffers = `${String(m.buffers).padStart(4)} made / ${String(m.bufferFreed).padStart(4)} freed`;
    console.log(`${String(m.i).padStart(5)}   ${devices.padEnd(22)}${buffers.padEnd(24)}`
      + `${m.buffers - m.bufferFreed} buffers, ${m.devices - m.deviceFreed} device`);
  }

  const last = marks[marks.length - 1];
  const first = marks[0];
  const problems = [];
  if (last.devices - last.deviceFreed !== 1) {
    problems.push(`${last.devices - last.deviceFreed} devices are live after ${REBUILDS}`
      + ' rebuilds, and only the one in use should be');
  }
  if (last.buffers - last.bufferFreed !== first.buffers - first.bufferFreed) {
    problems.push(`outstanding buffers grew from ${first.buffers - first.bufferFreed} to `
      + `${last.buffers - last.bufferFreed} over ${REBUILDS} rebuilds`);
  }
  const unexpected = last.lost.filter((l) => !l.startsWith('destroyed:'));
  if (unexpected.length) problems.push(`devices lost for another reason: ${unexpected.join(', ')}`);
  if (page.events.crashed.length) problems.push(`renderer: ${page.events.crashed.join(', ')}`);
  const reloads = page.events.contexts.slice(settled);
  if (reloads.length) {
    problems.push(`the page reloaded during the run (${reloads.join('; ')}),`
      + ' so these counts restarted partway - serve a built dist, not the dev server');
  }

  if (problems.length === 0) {
    console.log(`\nPASS: ${last.deviceFreed} of ${last.devices} devices released,`
      + ' outstanding buffers flat');
    process.exit(0);
  }
  for (const p of problems) console.log(`\nFAIL: ${p}`);
  process.exit(1);
} finally {
  page.close();
}
