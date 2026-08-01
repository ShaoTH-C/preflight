export function advanceText(advance: number): string {
  return `${advance.toPrecision(3)} d/u per second`;
}

export function untilOpen(t: number, tStatsStart: number, advance: number): number | null {
  if (!(advance > 0) || t >= tStatsStart) return null;
  return (tStatsStart - t) / advance;
}

export function duration(seconds: number): string {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 90 * 60) return `${Math.round(seconds / 60)} min`;
  if (seconds < 48 * 3600) return `${(seconds / 3600).toFixed(1)} h`;
  return 'more than two days';
}
