/** Number formatting for the readouts. Data reads in a mono face; these are
 * the strings that go in it. */

export function gb(bytes: number | null | undefined): string {
  if (!bytes && bytes !== 0) return "—";
  return (bytes / 1073741824).toFixed(1);
}

export function seconds(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (value < 60) return `${value.toFixed(1)}s`;
  const mins = Math.floor(value / 60);
  return `${mins}m ${String(Math.round(value % 60)).padStart(2, "0")}s`;
}

export function rate(value: number | null | undefined): string {
  if (!value || !Number.isFinite(value)) return "—";
  return value >= 1 ? `${value.toFixed(2)} it/s` : `${(1 / value).toFixed(2)} s/it`;
}

export function bytes(value: number): string {
  if (value >= 1073741824) return `${(value / 1073741824).toFixed(2)} GB`;
  if (value >= 1048576) return `${(value / 1048576).toFixed(1)} MB`;
  if (value >= 1024) return `${(value / 1024).toFixed(0)} KB`;
  return `${value} B`;
}

export function when(epochSeconds: number): string {
  if (!epochSeconds) return "—";
  return new Date(epochSeconds * 1000).toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}
