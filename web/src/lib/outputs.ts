/**
 * One bucket of results per job-producing tab.
 *
 * txt2img, img2img, Inpaint and Extras each keep their own gallery, selection,
 * infotexts, seeds and timing, so a job started on one tab can never paint
 * over what another tab is showing. The routing is pure here and the signals
 * that hold it live in `store.ts`.
 */

import type { JobImage, JobResult } from "./api";

export type GenTab = "txt2img" | "img2img" | "inpaint" | "extras";

/** One earlier image, with everything that was known about it. */
export interface HistoryItem {
  image: JobImage;
  infotext: string;
  seed: number | null;
}

/**
 * How many images one tab's history may hold. It is in memory only and never
 * persisted, so the cap is there to stop a long session from growing without
 * end, not to make anything fit on screen.
 */
export const HISTORY_LIMIT = 200;

/** Which of the two sources the panel is looking at. */
export type ViewSource = "batch" | "history";

export interface TabOutput {
  images: JobImage[];
  infotexts: string[];
  seeds: number[];
  /** Index into `images`. */
  selected: number;
  /** Seconds the last job on this tab took, or null. */
  elapsed: number | null;
  /** The last seed this tab generated, for the Reuse seed buttons. */
  lastSeed: number | null;
  /** The live progress preview for a job this tab started. */
  preview: string | null;
  /** Earlier images on this tab, newest first, flat. Not persisted. */
  history: HistoryItem[];
  /** Whether the panel is showing the current batch or a history image. */
  view: ViewSource;
  /** Index into `history`. */
  historySelected: number;
  /**
   * Whether the panel is still following the live preview of a job this tab
   * started. Clicking a thumbnail mid-run drops it, so the batch and the
   * history strip can be browsed while the run carries on; the Live control
   * and the next run put it back.
   */
  followLive: boolean;
}

export function emptyOutput(): TabOutput {
  return {
    images: [],
    infotexts: [],
    seeds: [],
    selected: 0,
    elapsed: null,
    lastSeed: null,
    preview: null,
    history: [],
    view: "batch",
    historySelected: 0,
    followLive: true,
  };
}

export type OutputMap = Record<GenTab, TabOutput>;

export function emptyOutputs(): OutputMap {
  return {
    txt2img: emptyOutput(),
    img2img: emptyOutput(),
    inpaint: emptyOutput(),
    extras: emptyOutput(),
  };
}

/** The batch on screen right now, flattened into history items, in batch order. */
export function batchItems(state: TabOutput): HistoryItem[] {
  return state.images.map((image, i) => ({
    image,
    infotext: state.infotexts[i] ?? "",
    seed: state.seeds[i] ?? null,
  }));
}

/**
 * Put *items* at the front of *history*, dropping the oldest once more than
 * `HISTORY_LIMIT` images would be held. Nothing to add is not worth a copy.
 */
export function pushHistory(history: HistoryItem[], items: HistoryItem[]): HistoryItem[] {
  if (!items.length) return history;
  return [...items, ...history].slice(0, HISTORY_LIMIT);
}

/**
 * Fold a finished job's result into one tab's bucket. An empty result leaves
 * the gallery alone -- an interrupted job should not blank what is on screen --
 * but always clears the preview, because the job it belonged to is over.
 *
 * The job that just finished goes into history straight away. Pushing the
 * OUTGOING batch instead meant a result only reached a strip once the next one
 * landed, so a single image -- which gets no batch gallery of its own -- showed
 * up nowhere at all. The batch it replaces is already in history from its own
 * completion, so it is not pushed a second time.
 */
export function applyResult(state: TabOutput, result: JobResult | null | undefined): TabOutput {
  if (!result?.images?.length) return { ...state, preview: null };
  const seeds = result.seeds ?? [];
  const next: TabOutput = {
    images: result.images,
    infotexts: result.infotexts ?? [],
    seeds,
    selected: 0,
    elapsed: result.elapsed ?? null,
    lastSeed: seeds.length ? seeds[0] : state.lastSeed,
    preview: null,
    history: state.history,
    // a fresh batch is what you are looking at, whatever you were looking at
    view: "batch",
    historySelected: 0,
    followLive: true,
  };
  // batch order inside the run, the whole run in front of what came before
  return { ...next, history: pushHistory(state.history, batchItems(next)) };
}

/** The same fold, addressed by tab, leaving the other tab untouched. */
export function routeResult(
  map: OutputMap,
  tab: GenTab,
  result: JobResult | null | undefined,
): OutputMap {
  return { ...map, [tab]: applyResult(map[tab], result) };
}

/** Patch one tab's bucket, leaving the other alone. */
export function patchOutput(map: OutputMap, tab: GenTab, patch: Partial<TabOutput>): OutputMap {
  return { ...map, [tab]: { ...map[tab], ...patch } };
}

/** The selection, clamped to what is actually in the gallery. */
export function selectedIndex(state: TabOutput): number {
  return Math.min(Math.max(0, state.selected), Math.max(0, state.images.length - 1));
}

/**
 * What a Save control says once the copy is done.
 *
 * It replaces the button's own label for a moment, so it reports the counts
 * and nothing else: a toast for something this small would be noise.
 */
export function savedLabel(saved: number, already: number, many: boolean): string {
  if (!many) return saved ? "Saved" : "Already saved";
  if (saved && already) return `Saved ${saved}, ${already} already`;
  if (saved) return `Saved ${saved}`;
  return `${already} already saved`;
}

// ---------------------------------------------------------------------------
// what is being looked at
//
// The history strip is a flat row of single images that has nothing to do
// with the batch: clicking one only changes what is shown. Everything that
// acts on "the image" -- the canvas, the lightbox, Save, Reuse seed, the
// infotext -- goes through these, so the two sources are handled in one place.
// ---------------------------------------------------------------------------

/** Which source is really on show; history falls back to the batch when empty. */
export function viewedSource(state: TabOutput): ViewSource {
  return state.view === "history" && state.history.length ? "history" : "batch";
}

/** The images the canvas, the strip walk and the lightbox are stepping through. */
export function viewedList(state: TabOutput): JobImage[] {
  if (viewedSource(state) === "history") return state.history.map((item) => item.image);
  return state.images;
}

/** The position in that list, clamped to what is there. */
export function viewedIndex(state: TabOutput): number {
  if (viewedSource(state) === "history") {
    return Math.min(Math.max(0, state.historySelected), state.history.length - 1);
  }
  return selectedIndex(state);
}

export function viewedImage(state: TabOutput): JobImage | undefined {
  if (viewedSource(state) === "history") return state.history[viewedIndex(state)]?.image;
  return state.images[viewedIndex(state)];
}

/** The infotext shown under the gallery for this tab. */
export function viewedInfotext(state: TabOutput): string {
  if (viewedSource(state) === "history") return state.history[viewedIndex(state)]?.infotext ?? "";
  return state.infotexts[viewedIndex(state)] ?? "";
}

/** The seed Reuse seed would take; the tab's last seed when the image has none. */
export function viewedSeed(state: TabOutput): number | null {
  if (viewedSource(state) === "history") return state.history[viewedIndex(state)]?.seed ?? null;
  return state.seeds[viewedIndex(state)] ?? state.lastSeed;
}

/** Move the selection of whichever source is on show. */
export function viewedSelectionPatch(state: TabOutput, index: number): Partial<TabOutput> {
  return viewedSource(state) === "history" ? { historySelected: index } : { selected: index };
}
