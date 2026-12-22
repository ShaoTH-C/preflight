import { T } from './text';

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

export function showDevice(host: HTMLElement, adapterName: string) {
  const tier = tierOf(adapterName);
  host.hidden = tier === 'unclassified';
  if (tier === 'unclassified') return;
  host.textContent = [
    tier === 'software' ? T.software : T.integrated,
    navigator.userAgent.includes('Windows') ? T.windowsFix : '',
  ].filter(Boolean).join(' ');
}
