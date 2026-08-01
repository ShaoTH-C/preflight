import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const CHROME = process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';

const argv = process.argv.slice(2);
const software = argv.includes('--swiftshader');
const shotArg = argv.indexOf('--shot');
const shot = shotArg >= 0 ? argv[shotArg + 1] : null;
// last colon, a Windows path has one too
const cut = shot ? shot.lastIndexOf(':') : -1;
const sized = cut > 1 && /^\d+x\d+$/.test(shot.slice(cut + 1));
const shotPath = sized ? shot.slice(0, cut) : shot;
const [shotW, shotH] = (sized ? shot.slice(cut + 1) : '1600x1000').split('x').map(Number);
// without the guard a missing --shot eats the url
const [url, expression] = argv.filter(
  (a, i) => !a.startsWith('--') && !(shotArg >= 0 && i === shotArg + 1),
);
if (!url || !expression) {
  console.error('usage: node tools/headless.mjs <url> "<expression>" [--shot out.png] [--swiftshader]');
  process.exit(2);
}

const profile = mkdtempSync(join(tmpdir(), 'wakelab-cdp-'));
// port 0, chrome writes the real one to DevToolsActivePort
const chrome = spawn(CHROME, [
  '--headless=new',
  '--disable-gpu-sandbox',
  '--enable-unsafe-webgpu',
  ...(software ? ['--use-webgpu-adapter=swiftshader'] : []),
  '--disable-extensions',
  '--no-first-run',
  '--remote-debugging-port=0',
  `--user-data-dir=${profile}`,
  'about:blank',
], { stdio: 'ignore' });

let cleaned = false;
const cleanup = () => {
  if (cleaned) return;
  cleaned = true;
  try {
    if (process.platform === 'win32') {
      spawnSync('taskkill', ['/pid', String(chrome.pid), '/t', '/f'], { stdio: 'ignore' });
    } else {
      process.kill(-chrome.pid, 'SIGKILL');
    }
  } catch { /* already gone */ }
  for (let i = 0; i < 5; i++) {
    try {
      rmSync(profile, { recursive: true, force: true });
      return;
    } catch {
      spawnSync(process.execPath, ['-e', 'setTimeout(()=>{},200)']);
    }
  }
};
for (const sig of ['exit', 'SIGINT', 'SIGTERM', 'uncaughtException']) {
  process.on(sig, (err) => {
    cleanup();
    if (sig === 'uncaughtException') {
      console.error(err);
      process.exit(1);
    }
  });
}

async function port() {
  for (let i = 0; i < 120; i++) {
    try {
      const line = readFileSync(join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0];
      if (line.trim()) return Number(line);
    } catch { /* not written yet */ }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error('chrome never opened a debugging port');
}

async function targetSocket() {
  const p = await port();
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${p}/json/new?${encodeURIComponent(url)}`, { method: 'PUT' });
      const t = await r.json();
      if (t.webSocketDebuggerUrl) return t.webSocketDebuggerUrl;
    } catch { /* chrome not listening yet */ }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error('chrome opened a port but never returned a target');
}

const ws = new WebSocket(await targetSocket());
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

let nextId = 1;
const pending = new Map();
const events = new Map();
ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    pending.get(msg.id)(msg);
    pending.delete(msg.id);
  } else if (msg.method && events.has(msg.method)) {
    events.get(msg.method)(msg.params);
    events.delete(msg.method);
  }
};

function send(method, params = {}) {
  const id = nextId++;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((res) => pending.set(id, res));
}

function once(method) {
  return new Promise((res) => events.set(method, res));
}

await send('Runtime.enable');
await send('Page.enable');

if (shotPath) {
  await send('Emulation.setDeviceMetricsOverride', {
    width: shotW, height: shotH, deviceScaleFactor: 1, mobile: false,
  });
}

const loaded = once('Page.loadEventFired');
await send('Page.navigate', { url });
await loaded;

const res = await send('Runtime.evaluate', {
  expression,
  awaitPromise: true,
  returnByValue: true,
  timeout: 900000,
});

if (res.result?.exceptionDetails) {
  console.error(JSON.stringify(res.result.exceptionDetails, null, 1));
  cleanup();
  process.exit(1);
}
if (shotPath) {
  const png = await send('Page.captureScreenshot', { format: 'png' });
  const data = png.result?.data;
  if (!data) {
    console.error('screenshot failed');
    cleanup();
    process.exit(1);
  }
  writeFileSync(shotPath, Buffer.from(data, 'base64'));
}

console.log(JSON.stringify(res.result?.result?.value ?? null));
cleanup();
process.exit(0);
