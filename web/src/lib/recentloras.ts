/**
 * The LoRAs most recently sent with a job, newest first.
 *
 * The LoRA tab opens on these: the files you reach for again are nearly always
 * the ones you used last, and finding them again in a folder tree of hundreds
 * is the slow part of the tab. Kept in the browser, because it is a habit of
 * this desk rather than a setting, and capped so it stays one screen of cards.
 */

import { signal } from "@preact/signals";
import { load, save } from "./persist";

const KEY = "recentLoras";
export const RECENT_MAX = 24;

/** Newest first, no repeats, nothing that is not a name. */
export function mergeRecent(held: readonly string[], used: readonly string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const name of [...used, ...held]) {
    if (typeof name !== "string" || !name || seen.has(name.toLowerCase())) continue;
    seen.add(name.toLowerCase());
    out.push(name);
    if (out.length >= RECENT_MAX) break;
  }
  return out;
}

export const recentLoras = signal<string[]>(mergeRecent(load<string[]>(KEY, []), []));

/** A job went out carrying these LoRAs. */
export function noteRecentLoras(names: readonly string[]): void {
  if (!names.length) return;
  const next = mergeRecent(recentLoras.peek(), names);
  recentLoras.value = next;
  save(KEY, next);
}
