export const GHIA_CITE =
  'Ghia U., Ghia K.N., Shin C.T. (1982), High-Re solutions for incompressible '
  + 'flow using the Navier-Stokes equations and a multigrid method, '
  + 'J. Comput. Phys. 48(3) 387-411, Tables I and II';

export const CYLINDER_CITE =
  'collected laminar values for an unconfined circular cylinder; spread across '
  + 'sources is real, not a tolerance we chose';

export interface CylinderRef {
  cd: [number, number];
  st: [number, number] | null;
  recirc_len: [number, number] | null;
  sep_deg: [number, number] | null;
}

export const CYLINDER: Record<number, CylinderRef> = {
  40: { cd: [1.48, 1.62], st: null, recirc_len: [2.13, 2.35], sep_deg: [52.8, 53.8] },
  100: { cd: [1.32, 1.39], st: [0.160, 0.172], recirc_len: null, sep_deg: null },
};

export const CYLINDER_3D_ONSET_RE = 190.0;
