export type Tier = 'software' | 'integrated' | 'unclassified';

const SOFTWARE = [/swiftshader/, /lavapipe/, /llvmpipe/, /\bwarp\b/, /basic render/];

// Intel's discrete cards say xe-hpg, AMD reports rdna-N for both kinds
const INTEGRATED = [/\bgen-\d/, /\bxe-lp/, /\bxe2-lp/];

export function tierOf(adapterName: string): Tier {
  const s = adapterName.toLowerCase();
  if (SOFTWARE.some((r) => r.test(s))) return 'software';
  if (INTEGRATED.some((r) => r.test(s))) return 'integrated';
  return 'unclassified';
}

const WINDOWS_FIX = 'Windows chooses this per application, and the page cannot override it:'
  + ' Settings → System → Display → Graphics → the browser → Options → High performance,'
  + ' then restart the browser.';

const NOT_A_CHECK = 'This is not a validity check. Every number below is solved the same way'
  + ' on any device; what changes is how long it takes, and the advance rate under Solver'
  + ' state is what this one is doing.';

const SAID: Record<Exclude<Tier, 'unclassified'>, { lead: string; why: string }> = {
  software: {
    lead: 'Software rendering',
    why: 'The device named above is a CPU rasteriser: there is no GPU behind this solve.'
      + ' wakelab asks the browser for the high-performance adapter, and this is what came'
      + ' back, which means the browser has no usable one - either none is present or the'
      + ' real one is blocklisted. What that costs is not a fixed number, but it is large:'
      + ' the case this page opens on measured 3.2 steps/s on a CPU rasteriser against 377'
      + ' on a discrete card, one browser, one machine.',
  },
  integrated: {
    lead: 'Integrated graphics',
    why: 'wakelab asks the browser for the high-performance adapter, and this is what came'
      + ' back. If the machine also has a discrete GPU, the browser is not being given it;'
      + ' that choice belongs to the operating system, not to this page.',
  },
};

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, text: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

export function showDevice(host: HTMLElement, adapterName: string) {
  const tier = tierOf(adapterName);
  host.replaceChildren();
  host.hidden = tier === 'unclassified';
  if (tier === 'unclassified') return;
  const said = SAID[tier];
  host.append(el('b', `${said.lead}: ${adapterName}`), el('p', said.why), el('p', NOT_A_CHECK));
  if (navigator.userAgent.includes('Windows')) host.append(el('p', WINDOWS_FIX));
}
