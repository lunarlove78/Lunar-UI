/**
 * The generation log: one row per finished job, under the preview.
 *
 * A row says when the job ended, what it asked for (batch size x count), how
 * long the whole job took and how long a batch took. The worker reports the
 * real per-batch times as `batch_times`; an older worker, or a job from before
 * it did, has only the total, and the per-batch time is then the total spread
 * evenly over the count.
 *
 * Kept in the browser, newest first and capped, like the recent LoRAs: it is a
 * habit of this desk rather than a setting. The entry and formatting logic is
 * pure; only the last block holds a signal.
 */

import { signal } from "@preact/signals";
import type { JobResult } from "./api";
import { seconds } from "./format";
import { load, save } from "./persist";

const KEY = "genLog";
export const LOG_LIMIT = 200;

export interface GenLogEntry {
  /** The job's id, so a repeated event cannot add a row twice. */
  id: string;
  /** Epoch milliseconds when the job finished. */
  at: number;
  /** The tab that ran it, as the form names it. */
  tab: string;
  size: number;
  count: number;
  /** Seconds for the whole job; null when the worker did not say. */
  elapsed: number | null;
  /** Seconds per batch-count iteration, or empty when not reported. */
  batchTimes: number[];
  images: number;
}

function wholeNumber(value: unknown, fallback: number): number {
  const number = Number(value);
  return Number.isFinite(number) && number >= 1 ? Math.floor(number) : fallback;
}

function secondsOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
}

/** The per-batch times a result carries, with anything that is not a time dropped. */
export function readBatchTimes(raw: unknown): number[] {
  if (!Array.isArray(raw)) return [];
  return raw.filter((value): value is number => secondsOrNull(value) !== null);
}

/** One row, made from a finished job and what was asked of it. */
export function makeEntry(
  id: string,
  tab: string,
  at: number,
  plan: { size: number; count: number },
  result: Partial<JobResult>,
): GenLogEntry {
  return {
    id,
    at,
    tab,
    size: wholeNumber(plan.size, 1),
    count: wholeNumber(plan.count, 1),
    elapsed: secondsOrNull(result.elapsed),
    batchTimes: readBatchTimes(result.batch_times),
    images: result.images?.length ?? 0,
  };
}

/** Newest first, one row per job id, and no more than the limit. */
export function pushEntry(
  log: readonly GenLogEntry[],
  entry: GenLogEntry,
  limit: number = LOG_LIMIT,
): GenLogEntry[] {
  return [entry, ...log.filter((held) => held.id !== entry.id)].slice(0, limit);
}

/** Whatever localStorage held, as a log this build can show. */
export function normalizeLog(raw: unknown): GenLogEntry[] {
  if (!Array.isArray(raw)) return [];
  const out: GenLogEntry[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const source = item as Record<string, unknown>;
    if (typeof source.id !== "string" || !source.id) continue;
    const at = Number(source.at);
    if (!Number.isFinite(at) || at <= 0) continue;
    out.push({
      id: source.id,
      at,
      tab: typeof source.tab === "string" ? source.tab : "",
      size: wholeNumber(source.size, 1),
      count: wholeNumber(source.count, 1),
      elapsed: secondsOrNull(source.elapsed),
      batchTimes: readBatchTimes(source.batchTimes),
      images: wholeNumber(source.images, 0),
    });
    if (out.length >= LOG_LIMIT) break;
  }
  return out;
}

/** "14:05:09" in the viewer's own clock. */
export function clockTime(at: number): string {
  const date = new Date(at);
  const part = (value: number) => String(value).padStart(2, "0");
  return `${part(date.getHours())}:${part(date.getMinutes())}:${part(date.getSeconds())}`;
}

/** "4 x 3": the batch size, then how many batches. */
export function planLabel(entry: GenLogEntry): string {
  return `${entry.size} x ${entry.count}`;
}

/**
 * Seconds for one batch: the mean of the real per-batch times when the worker
 * sent them, otherwise the total over the count. Null when neither is known.
 */
export function perBatch(entry: GenLogEntry): number | null {
  if (entry.batchTimes.length) {
    return entry.batchTimes.reduce((sum, value) => sum + value, 0) / entry.batchTimes.length;
  }
  return entry.elapsed === null ? null : entry.elapsed / Math.max(1, entry.count);
}

/** The per-batch time as shown; an estimate says so rather than pass as measured. */
export function perBatchLabel(entry: GenLogEntry): string {
  const value = perBatch(entry);
  if (value === null) return seconds(null);
  return entry.batchTimes.length || entry.count === 1 ? seconds(value) : `~${seconds(value)}`;
}

/** Every batch's own time, for the row's tooltip; empty when none were measured. */
export function batchDetail(entry: GenLogEntry): string {
  if (entry.batchTimes.length < 2) return "";
  return entry.batchTimes.map((value, index) => `${index + 1}: ${seconds(value)}`).join("\n");
}

// ---------------------------------------------------------------------------
// the log itself
// ---------------------------------------------------------------------------
export const genLog = signal<GenLogEntry[]>(normalizeLog(load<unknown[]>(KEY, [])));

/** What each posted job asked for, until it finishes and the answer is logged. */
const planned = new Map<string, { size: number; count: number; tab: string }>();

export function notePlanned(id: string, tab: string, size: number, count: number): void {
  planned.set(id, { size, count, tab });
  // a job that never reports back must not pin its entry for ever
  if (planned.size > 64) {
    const oldest = planned.keys().next().value;
    if (oldest !== undefined) planned.delete(oldest);
  }
}

/** A job finished: log it, if this page posted it and it made something. */
export function noteFinished(id: string, result: Partial<JobResult> | null | undefined): void {
  const plan = planned.get(id);
  if (!plan) return;
  planned.delete(id);
  if (!result?.images?.length) return;
  const next = pushEntry(
    genLog.peek(),
    makeEntry(id, plan.tab, Date.now(), plan, result),
  );
  genLog.value = next;
  save(KEY, next);
}

export function clearLog(): void {
  genLog.value = [];
  save(KEY, []);
}
