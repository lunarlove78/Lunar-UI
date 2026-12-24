/**
 * localStorage, defensively. A private window, blocked site data or a full
 * quota must never stop the UI from rendering, so every access is wrapped and
 * a failure just means "no saved state".
 */

const PREFIX = "lunar.";

export function load<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(PREFIX + key);
    if (raw === null) return fallback;
    const parsed = JSON.parse(raw);
    if (parsed === null || typeof parsed !== typeof fallback) return fallback;
    return parsed as T;
  } catch {
    return fallback;
  }
}

export function save(key: string, value: unknown): void {
  try {
    localStorage.setItem(PREFIX + key, JSON.stringify(value));
  } catch {
    /* nothing we can do, and nothing the user needs to hear about */
  }
}

/** Drop a key the app no longer writes, so it cannot linger for ever. */
export function forget(key: string): void {
  try {
    localStorage.removeItem(PREFIX + key);
  } catch {
    /* same as save: nothing we can do, and nothing to report */
  }
}

/**
 * Merge a saved object over defaults, keeping only keys the defaults declare
 * and only values of the right type. A stale or hand-edited entry can never
 * poison the form.
 */
export function mergeKnown<T extends object>(defaults: T, saved: unknown): T {
  if (!saved || typeof saved !== "object") return { ...defaults };
  const base = defaults as Record<string, unknown>;
  const out = { ...defaults };
  for (const [key, value] of Object.entries(saved as Record<string, unknown>)) {
    if (!(key in base)) continue;
    const expected = base[key];
    if (expected === null || value === null) {
      (out as Record<string, unknown>)[key] = value;
    } else if (typeof expected === typeof value) {
      (out as Record<string, unknown>)[key] = value;
    }
  }
  return out;
}
