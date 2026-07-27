export const GHIA_CITE =
  'Ghia U., Ghia K.N., Shin C.T. (1982), High-Re solutions for incompressible '
  + 'flow using the Navier-Stokes equations and a multigrid method, '
  + 'J. Comput. Phys. 48(3) 387-411, Tables I and II';

export const CYLINDER_CITE_40 =
  'Gautier R., Biau D., Lamballais E. (2013), A reference solution of the flow '
  + 'over a circular cylinder at Re=40, Computers & Fluids 75:103-111, Table 1 '
  + '(17 published solutions collected; preprint arXiv:1310.6641)';

export const CYLINDER_CITE_100 =
  'collected laminar values for an unconfined circular cylinder at Re=100; '
  + 'no single-source reference table has been located for this one, so the range '
  + 'spans several papers and is weaker evidence than the Re=40 entry';

export interface CylinderRef {
  cd: [number, number];
  st: [number, number] | null;
  recirc_len: [number, number] | null;
  sep_deg: [number, number] | null;
}

export const CYLINDER: Record<number, CylinderRef> = {
  40: { cd: [1.48, 1.62], st: null, recirc_len: [2.13, 2.35], sep_deg: [52.7, 55.6] },
  100: { cd: [1.32, 1.39], st: [0.160, 0.172], recirc_len: null, sep_deg: null },
};

export const CYLINDER_UNVERIFIED: [number, string, string][] = [
  [40, 'sep_deg', 'upper end from a secondary source'],
];

export const CYLINDER_3D_ONSET_RE = 190.0;
