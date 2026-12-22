import { T } from './text';

export function advanceText(advance: number): string {
  return T.advance(String(Number(advance.toPrecision(3))));
}

export function untilOpen(t: number, tStatsStart: number, advance: number): number | null {
  if (!(advance > 0) || t >= tStatsStart) return null;
  return (tStatsStart - t) / advance;
}

export function duration(seconds: number): string {
  if (seconds < 90) return T.seconds(Math.max(1, Math.round(seconds)));
  if (seconds < 90 * 60) return T.minutes(Math.round(seconds / 60));
  if (seconds < 48 * 3600) return T.hours((seconds / 3600).toFixed(1));
  return T.days;
}
