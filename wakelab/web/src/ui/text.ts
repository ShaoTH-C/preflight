// Check texts are in validity.ts, a test compares them with python

import type { Status } from '@contract';
import type { FieldName } from './controls';

export type Lang = 'en' | 'zh';

const KEY = 'wakelab-lang';

function pickLang(): Lang {
  const asked = new URLSearchParams(location.search).get('lang') ?? localStorage.getItem(KEY)
    ?? navigator.language;
  return asked.toLowerCase().startsWith('zh') ? 'zh' : 'en';
}

export const lang = pickLang();

export function switchLang() {
  localStorage.setItem(KEY, lang === 'zh' ? 'en' : 'zh');
  const url = new URL(location.href);
  url.searchParams.delete('lang');
  location.assign(url);
}

interface CheckText {
  name: string;
  need: string;
  why: string;
}

const en = {
  other: '中文',
  comma: ', ',
  lede: 'A 2D wind tunnel that runs on your graphics card. Drag the body, change the flow,'
    + ' and see which of the numbers hold up.',
  start: 'Start',
  pause: 'Pause',
  restart: 'Restart',
  try: 'Try',
  cases: { cylinder: 'cylinder', wing: 'stalled wing', tail: 'wing and tail', disc: 'propeller' },
  hint: 'Drag a body to move it, scroll to zoom, double-click to reset the view.',
  hintTouch: 'Drag a body to move it.',
  field: { vorticity: 'vorticity', speed: 'speed', pressure: 'pressure' } as Record<FieldName, string>,
  show: 'Show',
  bar: (len: string) => `bar = ${len}`,
  tooThin: 'the thinnest body is too thin to see at this zoom',
  moving: (what: string, x: number, y: number) => `${what} to x = ${x}, y = ${y}. The flow`
    + ' starts over when you let go.',
  body: (k: number) => `body ${k}`,
  disc: (k: number) => `propeller ${k}`,

  building: 'setting up',
  running: 'running',
  paused: 'paused',
  steps: (n: string) => `${n} steps/s`,
  gpu: (name: string) => `GPU: ${name}`,
  diverged: (t: string, sweeps: number | null) => `The solve blew up at t = ${t}. `
    + (sweeps === null ? 'More pressure sweeps or a finer grid usually fixes it.'
      : `${sweeps} pressure sweeps is too few; use 8 or more.`),

  noGpu: 'A 2D wind tunnel that runs on your graphics card. It needs WebGPU, which this browser'
    + ' does not offer; current versions of Chrome, Edge and Safari do. Below is a recording:'
    + ' a cylinder at Re = 100, blue and red for the two directions of spin.',

  flow: 'Flow',
  re: 'Reynolds number',
  slice: 'slice',
  side: 'side view',
  top: 'top view',
  topNote: 'A wing\'s lift points out of this plane, so there is none here.',
  bodies: 'Bodies',
  noBody: 'No body: the propellers push on open flow, so there is no drag to report.',
  addBody: 'add body',
  remove: 'remove',
  shape: 'shape',
  shapes: {
    circle: 'cylinder', square: 'square', section: 'wing section', ellipse: 'ellipse',
    rect: 'rectangle',
  },
  chord: 'size',
  x: 'x',
  y: 'y',
  aoa: 'angle of attack',
  yaw: 'yaw',
  aspect: 'width / length',
  lost: 'A pasted section does not fit in a link. Paste it again; until then this is a cylinder.',
  propellers: 'Propellers',
  addDisc: 'add propeller',
  thrust: 'thrust coefficient',
  thrustText: (m: string, d: string) => `${m} (${d} in 2D)`,
  span: 'diameter',
  direction: 'direction',
  grid: 'Grid and averaging',
  cells: 'cells per d',
  length: 'length',
  height: 'height',
  sweeps: 'pressure sweeps',
  starved: 'Below 8 the solve blows up.',
  tstats: 'start averaging at',
  cost: (cells: string, steps: string | null, t: number, wait: string | null) => `${cells} cells`
    + (steps === null ? '' : `, ${steps} steps to t = ${t}`)
    + (wait === null ? '' : `, about ${wait}`),

  section: 'section',
  sectionHint: 'A NACA code, or paste or drop a .dat file from airfoiltools.com.',
  sectionPlaceholder: 'naca2412, 23012, or a .dat',
  notNaca: 'Not a 4- or 5-digit NACA code, and too short to be a coordinate file.',
  nacaZero: (code: string) => `NACA ${code} has no thickness.`,
  nacaLine: (code: string, lines: string) => `NACA ${code} was never published. The five-digit`
    + ` mean lines are ${lines}.`,
  nacaOk: (code: string) => `NACA ${code}`,
  points: (name: string, n: number) => `${name || 'unnamed section'}, ${n} points`,
  fixes: {
    scaled: 'rescaled to unit chord', deduped: 'dropped a repeated point',
    reversed: 'reversed the winding', te_closed: 'closed a blunt trailing edge',
  } as Record<string, string>,
  unreadable: (file: string) => `Could not read ${file}.`,

  cd: 'Drag',
  cl: 'Lift',
  st: 'Shedding',
  opensIn: (wait: string) => `averaging starts in ${wait}`,
  opensAt: (t: string) => `averaging starts at t = ${t}`,
  steady: 'steady, no shedding',
  noPeak: 'no clear frequency yet',
  noBodyHere: 'no body',
  period: (p: string) => `one cycle every ${p} d/U`,
  allBodies: 'all bodies together',
  status: { OK: 'ok', MARGINAL: 'borderline', UNVALIDATED: 'unproven', INVALID: 'fails' } as
    Record<Status, string>,
  quote: {
    OK: 'every check passes', MARGINAL: 'borderline', UNVALIDATED: 'unproven',
    INVALID: 'do not quote this',
  } as Record<Status, string>,

  trust: 'Can these numbers be trusted?',
  allPass: (n: number) => `All ${n} checks pass.`,
  notAll: (bad: number, n: number) => `Not yet: ${bad} of ${n} checks do not pass.`,
  head: { check: 'check', measured: 'measured', need: 'needs', result: 'result' },
  evidence: 'Where each threshold comes from',

  perBody: 'Each body',
  perBodyHead: ['body', 'divided by', 'Cd', 'Cd rms', 'Cl', 'Cl rms'],
  history: 'Force history',
  historyEmpty: 'Appears once the solve runs.',
  historyText: (cd: string, cl: string, window: boolean) => `Cd (dark) ${cd}, Cl (blue) ${cl}`
    + `${window ? ', over the shaded averaging window' : ''}. Each has its own scale.`,
  more: 'All numbers',
  rows: {
    div: 'max |div u|', cfl: 'max CFL', rate: 'speed', window: 'averaging window',
    samples: 'samples', cdMean: 'Cd mean', cdRms: 'Cd rms', cdMax: 'Cd max', clMean: 'Cl mean',
    clRms: 'Cl rms', clMax: 'Cl max', st: 'St', ld: 'L/D', ref: 'divided by',
    latest: 'latest step',
  },
  refs: { frontal: 'frontal height', chord: 'chord', disc: 'propeller diameter' },
  notSampled: 'not yet',
  windowOpens: (t: string) => `from t = ${t}`,
  windowSpan: (a: string, b: string) => `t = ${a} to ${b}`,
  startupInWindow: 'The average includes the start-up jolt. Start averaging later.',
  triggerInWindow: (t: string) => `The average starts while the wake is still being nudged, until t = ${t}.`,
  raw: 'Raw output',
  getTxt: 'download .txt',
  getCsv: 'download .csv',

  source: 'source and method',
  software: 'The browser is solving this on the processor, not the graphics card, so it will be slow.',
  integrated: 'Running on integrated graphics. If this machine has a separate graphics card, the'
    + ' browser is not using it.',
  windowsFix: 'On Windows: Settings, System, Display, Graphics, pick the browser, High'
    + ' performance, then restart it.',

  seconds: (n: number) => `${n} s`,
  minutes: (n: number) => `${n} min`,
  hours: (n: string) => `${n} h`,
  days: 'more than two days',
  advance: (v: string) => `${v} d/U per second`,

  checks: {
    cfl: { name: 'Time step', need: 'CFL ≤ 0.5', why: 'past about 0.7 the solve blows up' },
    diffusion_number: {
      name: 'Viscous time step', need: '≤ 0.1', why: 'past 0.125 the solve blows up',
    },
    pressure_residual: {
      name: 'Leftover divergence', need: '≤ 0.01', why: 'what the pressure solve left behind',
    },
    physics_regime: {
      name: 'Flow is still 2D', need: 'Re < 190',
      why: 'above this the real wake is three-dimensional, however fine the grid',
    },
    plan_view: {
      name: 'Top view', need: 'side view', why: 'none of these are aircraft coefficients',
    },
    multi_body: {
      name: 'Several bodies', need: 'one body',
      why: 'the totals add every body up; read the table of each body instead',
    },
    actuator_disc: {
      name: 'Propeller model', need: 'nothing clears this',
      why: 'thrust only: no blades, no swirl, no tip vortices',
    },
    disc_resolution: {
      name: 'Cells across the propeller', need: '≥ 12', why: 'fewer, and the push gets lumpy',
    },
    section_regime: {
      name: 'Boundary layer / thickness', need: '≤ 0.3',
      why: 'a thicker layer buries the section and it acts like a blunt body',
    },
    resolution_body: {
      name: 'Cells across the body', need: '≥ 20', why: 'counted at its thinnest',
    },
    resolution_bl: {
      name: 'Cells in the wall layer', need: '≥ 3', why: 'with fewer, the grid sets the drag',
    },
    blockage: {
      name: 'Channel blockage', need: '≤ 5%', why: 'a tight channel inflates the drag',
    },
    domain_upstream: {
      name: 'Room ahead', need: '≥ 8 d', why: 'too close, and the inlet pushes on the body',
    },
    domain_downstream: {
      name: 'Room behind', need: '≥ 10 d', why: 'too short, and the outlet reaches the wake',
    },
    geometry: {
      name: 'Shape on the grid', need: '≤ 1% off', why: 'area the solver sees against the real one',
    },
    body_leakage: {
      name: 'Flow through the body', need: '≤ 0.5%', why: 'the drag is off by at most half of this',
    },
    statistics: {
      name: 'Averaging time', need: '≥ 10 cycles', why: 'a short average depends on where it stops',
    },
    shedding_peak: {
      name: 'One clear frequency', need: '≥ 80%', why: 'share of the lift signal in a single peak',
    },
    force_consistency: {
      name: 'Force computed twice', need: 'within 5%',
      why: 'only the Python solver has a second way to get the force',
    },
  } as Record<string, CheckText>,
};

const zh: typeof en = {
  other: 'English',
  comma: '，',
  lede: '在你的显卡上实时运行的二维风洞。拖动物体，改变来流，看哪些数字站得住。',
  start: '开始',
  pause: '暂停',
  restart: '重来',
  try: '试试',
  cases: { cylinder: '圆柱', wing: '失速机翼', tail: '机翼和尾翼', disc: '螺旋桨' },
  hint: '拖动物体可以移动它，滚轮缩放，双击恢复视图。',
  hintTouch: '拖动物体可以移动它。',
  field: { vorticity: '涡量', speed: '速度', pressure: '压力' },
  show: '显示',
  bar: (len) => `标尺 = ${len}`,
  tooThin: '最薄的物体在这个缩放下看不清',
  moving: (what, x, y) => `${what} 移到 x = ${x}，y = ${y}。松手后流动重新开始。`,
  body: (k) => `物体 ${k}`,
  disc: (k) => `螺旋桨 ${k}`,

  building: '准备中',
  running: '运行中',
  paused: '已暂停',
  steps: (n) => `每秒 ${n} 步`,
  gpu: (name) => `显卡：${name}`,
  diverged: (t, sweeps) => `计算在 t = ${t} 发散。`
    + (sweeps === null ? '增加压力迭代次数或加密网格通常可以解决。'
      : `压力迭代 ${sweeps} 次太少，至少要 8 次。`),

  noGpu: '在显卡上实时运行的二维风洞。它需要 WebGPU，这个浏览器不支持；新版的 Chrome、Edge 和'
    + ' Safari 都可以。下面是录像：Re = 100 的圆柱绕流，蓝色和红色是两个旋转方向。',

  flow: '来流',
  re: '雷诺数',
  slice: '切面',
  side: '侧视',
  top: '俯视',
  topNote: '机翼的升力垂直于这个平面，这里没有升力。',
  bodies: '物体',
  noBody: '没有物体：螺旋桨直接推动气流，没有阻力可言。',
  addBody: '添加物体',
  remove: '删除',
  shape: '形状',
  shapes: { circle: '圆柱', square: '方柱', section: '翼型', ellipse: '椭圆', rect: '矩形' },
  chord: '尺寸',
  x: 'x',
  y: 'y',
  aoa: '迎角',
  yaw: '偏航角',
  aspect: '宽 / 长',
  lost: '粘贴的翼型放不进链接，请重新粘贴；在那之前这里是圆柱。',
  propellers: '螺旋桨',
  addDisc: '添加螺旋桨',
  thrust: '推力系数',
  thrustText: (m, d) => `${m}（二维 ${d}）`,
  span: '直径',
  direction: '方向',
  grid: '网格与平均',
  cells: '每 d 网格数',
  length: '长度',
  height: '高度',
  sweeps: '压力迭代',
  starved: '低于 8 次会发散。',
  tstats: '开始平均的时刻',
  cost: (cells, steps, t, wait) => `${cells} 个网格`
    + (steps === null ? '' : `，到 t = ${t} 需 ${steps} 步`)
    + (wait === null ? '' : `，约 ${wait}`),

  section: '翼型',
  sectionHint: 'NACA 编号，或者粘贴、拖入 airfoiltools.com 的 .dat 文件。',
  sectionPlaceholder: 'naca2412、23012 或 .dat',
  notNaca: '不是四位或五位 NACA 编号，行数也不够一个坐标文件。',
  nacaZero: (code) => `NACA ${code} 厚度为零。`,
  nacaLine: (code, lines) => `NACA ${code} 没有公布过。五位数系列的中弧线只有 ${lines}。`,
  nacaOk: (code) => `NACA ${code}`,
  points: (name, n) => `${name || '未命名翼型'}，${n} 个点`,
  fixes: {
    scaled: '已缩放到单位弦长', deduped: '去掉了一个重复点', reversed: '调整了点的顺序',
    te_closed: '封闭了钝尾缘',
  },
  unreadable: (file) => `读不了 ${file}。`,

  cd: '阻力',
  cl: '升力',
  st: '涡脱落',
  opensIn: (wait) => `${wait}后开始平均`,
  opensAt: (t) => `t = ${t} 开始平均`,
  steady: '定常，没有涡脱落',
  noPeak: '还没有清楚的频率',
  noBodyHere: '没有物体',
  period: (p) => `每 ${p} d/U 一个周期`,
  allBodies: '所有物体合计',
  status: { OK: '通过', MARGINAL: '勉强', UNVALIDATED: '无依据', INVALID: '不通过' },
  quote: {
    OK: '检查全部通过', MARGINAL: '勉强可用', UNVALIDATED: '缺少依据', INVALID: '不能引用',
  },

  trust: '这些数字可信吗？',
  allPass: (n) => `${n} 项检查全部通过。`,
  notAll: (bad, n) => `还不行：${n} 项检查里有 ${bad} 项没通过。`,
  head: { check: '检查', measured: '实测', need: '要求', result: '结果' },
  evidence: '每个阈值的出处（英文）',

  perBody: '各个物体',
  perBodyHead: ['物体', '参考长度', 'Cd', 'Cd rms', 'Cl', 'Cl rms'],
  history: '受力曲线',
  historyEmpty: '开始计算后显示。',
  historyText: (cd, cl, window) => `Cd（深色）${cd}，Cl（蓝色）${cl}`
    + `${window ? '，取自阴影部分的平均窗口' : ''}。两条线各用各的刻度。`,
  more: '全部数值',
  rows: {
    div: '最大 |div u|', cfl: '最大 CFL', rate: '速度', window: '平均窗口', samples: '样本数',
    cdMean: 'Cd 平均', cdRms: 'Cd 均方根', cdMax: 'Cd 最大', clMean: 'Cl 平均',
    clRms: 'Cl 均方根', clMax: 'Cl 最大', st: 'St', ld: '升阻比', ref: '参考长度',
    latest: '最新一步',
  },
  refs: { frontal: '迎风高度', chord: '弦长', disc: '螺旋桨直径' },
  notSampled: '暂无',
  windowOpens: (t) => `从 t = ${t} 开始`,
  windowSpan: (a, b) => `t = ${a} 到 ${b}`,
  startupInWindow: '平均值里包含了启动时的冲击，请推迟开始平均的时刻。',
  triggerInWindow: (t) => `t = ${t} 之前尾流还在被人为扰动，平均开始得太早。`,
  raw: '原始输出',
  getTxt: '下载 .txt',
  getCsv: '下载 .csv',

  source: '源码与方法',
  software: '浏览器正在用处理器而不是显卡计算，会很慢。',
  integrated: '正在使用核显。如果这台机器有独立显卡，浏览器没有用上它。',
  windowsFix: 'Windows：设置 → 系统 → 屏幕 → 显示卡，选择浏览器，改为高性能，再重启浏览器。',

  seconds: (n) => `${n} 秒`,
  minutes: (n) => `${n} 分钟`,
  hours: (n) => `${n} 小时`,
  days: '两天以上',
  advance: (v) => `每秒 ${v} d/U`,

  checks: {
    cfl: { name: '时间步长', need: 'CFL ≤ 0.5', why: '超过 0.7 左右会发散' },
    diffusion_number: { name: '粘性时间步长', need: '≤ 0.1', why: '超过 0.125 会发散' },
    pressure_residual: { name: '残余散度', need: '≤ 0.01', why: '压力求解之后剩下的误差' },
    physics_regime: {
      name: '流动仍是二维', need: 'Re < 190', why: '再高，真实尾流就是三维的，网格多细都没用',
    },
    plan_view: { name: '俯视切面', need: '侧视', why: '这里的数都不是整机的气动系数' },
    multi_body: {
      name: '多个物体', need: '一个物体', why: '总数是所有物体加在一起，请看各个物体的表',
    },
    actuator_disc: {
      name: '螺旋桨模型', need: '无法通过', why: '只有推力，没有桨叶、旋流和桨尖涡',
    },
    disc_resolution: { name: '螺旋桨上的网格数', need: '≥ 12', why: '太少时推力分布不均匀' },
    section_regime: {
      name: '边界层 / 厚度', need: '≤ 0.3', why: '边界层太厚会盖住翼型，表现得像钝体',
    },
    resolution_body: { name: '物体上的网格数', need: '≥ 20', why: '按最薄处计算' },
    resolution_bl: { name: '壁面层里的网格数', need: '≥ 3', why: '太少时阻力由网格决定' },
    blockage: { name: '通道堵塞比', need: '≤ 5%', why: '通道太窄会抬高阻力' },
    domain_upstream: { name: '前方距离', need: '≥ 8 d', why: '太近时入口会影响物体' },
    domain_downstream: { name: '后方距离', need: '≥ 10 d', why: '太短时出口会影响尾流' },
    geometry: { name: '网格上的形状', need: '误差 ≤ 1%', why: '求解器看到的面积与真实面积之差' },
    body_leakage: { name: '穿过物体的流量', need: '≤ 0.5%', why: '阻力误差不超过它的一半' },
    statistics: { name: '平均时长', need: '≥ 10 个周期', why: '太短时结果取决于停在哪一刻' },
    shedding_peak: { name: '单一频率', need: '≥ 80%', why: '升力信号集中在一个峰里的比例' },
    force_consistency: {
      name: '受力的第二种算法', need: '相差 5% 以内', why: '只有 Python 版有第二种算法',
    },
  },
};

export const T = lang === 'zh' ? zh : en;
