import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const CHROME = process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';

export async function open(url, { width = 1600, height = 1100 } = {}) {
  const profile = mkdtempSync(join(tmpdir(), 'wakelab-cdp-'));
  // port 0, chrome writes the real one to DevToolsActivePort
  const chrome = spawn(CHROME, [
    '--headless=new',
    '--disable-gpu-sandbox',
    '--enable-unsafe-webgpu',
    '--use-webgpu-adapter=swiftshader',
    '--disable-extensions',
    '--no-first-run',
    '--remote-debugging-port=0',
    `--user-data-dir=${profile}`,
    'about:blank',
  ], { stdio: 'ignore' });

  let cleaned = false;
  const close = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      // Chrome's renderers have to go too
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
  for (const sig of ['exit', 'SIGINT', 'SIGTERM']) process.on(sig, close);

  const port = await (async () => {
    for (let i = 0; i < 160; i++) {
      try {
        const line = readFileSync(join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0];
        if (line.trim()) return Number(line);
      } catch { /* not written yet */ }
      await new Promise((r) => setTimeout(r, 250));
    }
    close();
    throw new Error('chrome never opened a debugging port');
  })();

  const socket = await (async () => {
    for (let i = 0; i < 80; i++) {
      try {
        const r = await fetch(`http://127.0.0.1:${port}/json/new?${encodeURIComponent(url)}`,
          { method: 'PUT' });
        const t = await r.json();
        if (t.webSocketDebuggerUrl) return t.webSocketDebuggerUrl;
      } catch { /* chrome not listening yet */ }
      await new Promise((r) => setTimeout(r, 250));
    }
    close();
    throw new Error('chrome opened a port but never returned a target');
  })();

  const ws = new WebSocket(socket);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

  let nextId = 1;
  const pending = new Map();
  const waiters = [];
  const events = { exceptions: [], crashed: [], contexts: [], console: [] };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      pending.get(msg.id)(msg);
      pending.delete(msg.id);
      return;
    }
    if (!msg.method) return;
    switch (msg.method) {
      case 'Runtime.exceptionThrown': {
        const d = msg.params.exceptionDetails;
        events.exceptions.push(d.exception?.description ?? d.text ?? JSON.stringify(d));
        break;
      }
      case 'Inspector.targetCrashed':
        events.crashed.push('the renderer process died');
        break;
      case 'Runtime.executionContextsCleared':
        events.contexts.push('contexts cleared');
        break;
      case 'Page.frameNavigated':
        events.contexts.push(`navigated ${msg.params?.frame?.url?.slice(0, 70)}`);
        break;
      case 'Runtime.consoleAPICalled':
        events.console.push(`${msg.params.type}: ${msg.params.args
          .map((a) => a.value ?? a.description ?? a.type).join(' ')}`);
        break;
      default:
        break;
    }
    for (const fn of waiters.slice()) fn(msg);
  };

  function send(method, params = {}) {
    const id = nextId++;
    ws.send(JSON.stringify({ id, method, params }));
    return new Promise((res) => pending.set(id, res));
  }

  function once(method) {
    return new Promise((res) => {
      const fn = (msg) => {
        if (msg.method !== method) return;
        waiters.splice(waiters.indexOf(fn), 1);
        res(msg.params);
      };
      waiters.push(fn);
    });
  }

  await send('Runtime.enable');
  await send('Page.enable');
  await send('Inspector.enable');
  await send('Emulation.setDeviceMetricsOverride',
    { width, height, deviceScaleFactor: 1, mobile: false });

  return {
    events,
    send,
    once,
    close,

    // about:blank is not a secure context, so no navigator.gpu
    async goto(target) {
      const loaded = once('Page.loadEventFired');
      await send('Page.navigate', { url: target });
      await loaded;
    },
    async evaluate(expression, timeout = 600000) {
      const res = await send('Runtime.evaluate', {
        expression, awaitPromise: true, returnByValue: true, timeout,
      });
      const thrown = res.result?.exceptionDetails;
      if (thrown) throw new Error(`page threw: ${thrown.exception?.description ?? thrown.text}`);
      return res.result?.result?.value;
    },
    async inject(source) {
      await send('Page.addScriptToEvaluateOnNewDocument', { source });
    },

    async shot(path) {
      const png = await send('Page.captureScreenshot', { format: 'png' });
      if (!png.result?.data) return null;
      writeFileSync(path, Buffer.from(png.result.data, 'base64'));
      return path;
    },
  };
}

export const SETTLE = `
window.__wait = ms => new Promise(r => setTimeout(r, ms));
window.__status = () => {
  const s = document.getElementById('status');
  return s ? { text: s.textContent, error: s.dataset.error, steps: s.dataset.steps,
               running: s.dataset.running }
           : { text: 'no #status element', error: '?' };
};
// wakelabReady goes true as soon as a solver exists, which is before the first
// readback has repainted the panel, so "building" can still be on screen after it
window.__ready = async () => {
  for (let i = 0; i < 1200; i++) {
    if (window.wakelabReady) return true;
    await window.__wait(100);
  }
  return false;
};
window.__settle = async () => {
  for (let i = 0; i < 1200; i++) {
    const s = window.__status();
    if (s.steps !== '' || s.error === '1') break; // no step count: still building
    await window.__wait(100);
  }
  return window.__status();
};
window.__click = id => document.getElementById(id).click();
`;
