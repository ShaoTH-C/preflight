// airfoiltools sends no CORS header, so a file has to be pasted or dropped

import {
  MEAN_LINES, looksLikeCoordinates, parseAirfoil, parseDesignation,
} from '../geometry/shapes';
import { T } from './text';

export type AirfoilPick =
  | { kind: 'naca'; code: string }
  | { kind: 'points'; name: string; points: number[][]; fixes: string[] };

export type Reading =
  | { ok: true; pick: AirfoilPick; summary: string }
  | { ok: false; why: string };

// long enough to get past 2301 on the way to 23012
const SETTLE_MS = 400;

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, cls?: string, text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function whyNotADesignation(text: string): string {
  const m = /^\s*(?:naca[\s\-_]*)?(\d{4,5})\s*$/i.exec(text);
  if (!m) return T.notNaca;
  const code = m[1];
  if (code.endsWith('00')) return T.nacaZero(code);
  return T.nacaLine(code, Object.keys(MEAN_LINES).sort().join(', '));
}

function describe(name: string, count: number, fixes: string[]): string {
  return [T.points(name, count), ...fixes.map((f) => T.fixes[f] ?? f)].join(', ');
}

export function interpret(text: string): Reading | null {
  if (!text.trim()) return null;

  if (looksLikeCoordinates(text)) {
    try {
      const a = parseAirfoil(text);
      return {
        ok: true,
        pick: { kind: 'points', name: a.name, points: a.points, fixes: a.fixes },
        summary: describe(a.name, a.points.length, a.fixes),
      };
    } catch (e) {
      return { ok: false, why: e instanceof Error ? e.message : String(e) };
    }
  }

  const d = parseDesignation(text);
  if (d === null) return { ok: false, why: whyNotADesignation(text) };
  return {
    ok: true,
    pick: { kind: 'naca', code: d.code },
    summary: T.nacaOk(d.code),
  };
}

let seq = 0;

export interface AirfoilInput {
  root: HTMLElement;
  show(text: string): void;
  // a late pick would land on whatever body has this index by then
  dispose(): void;
}

export function createAirfoilInput(
  onPick: (p: AirfoilPick) => void, help = true,
): AirfoilInput {
  const root = el('div', 'airfoil');
  const box = el('textarea');
  box.id = `airfoil-${(seq += 1)}`;
  box.rows = 1;
  box.spellcheck = false;
  box.placeholder = T.sectionPlaceholder;
  const label = el('label', undefined, T.section);
  label.htmlFor = box.id;
  const status = el('p', 'hint');

  root.append(label, box, status);
  if (help) {
    root.append(el('p', 'hint', T.sectionHint));
  }

  let last = '';
  let timer = 0;

  const read = (now: boolean) => {
    box.rows = Math.min(8, Math.max(1, box.value.trim().split('\n').length));
    const r = interpret(box.value);
    box.classList.toggle('bad', r !== null && !r.ok);
    status.textContent = r === null ? '' : r.ok ? r.summary : r.why;
    status.classList.toggle('bad', r !== null && !r.ok);
    status.hidden = r === null;

    clearTimeout(timer);
    if (r === null || !r.ok) return;
    const fire = () => {
      // naca0021 and NACA 0021 are the same pick
      const key = JSON.stringify(r.pick);
      if (key === last) return;
      last = key;
      onPick(r.pick);
    };
    if (now) fire();
    else timer = setTimeout(fire, SETTLE_MS);
  };

  box.oninput = () => read(false);
  box.onblur = () => read(true);

  root.ondragover = (e) => {
    e.preventDefault();
    root.classList.add('over');
  };
  root.ondragleave = () => root.classList.remove('over');
  root.ondrop = (e) => {
    e.preventDefault();
    root.classList.remove('over');
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    file.text().then((text) => {
      box.value = text;
      read(true);
    }, () => {
      status.hidden = false;
      status.classList.add('bad');
      status.textContent = T.unreadable(file.name);
    });
  };

  status.hidden = true;
  return {
    root,
    show(text: string) {
      box.value = text;
      const r = interpret(text);
      if (r?.ok) last = JSON.stringify(r.pick);
      read(false);
    },
    dispose() {
      clearTimeout(timer);
    },
  };
}
