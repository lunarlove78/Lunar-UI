/**
 * The Image Browser's state and the pure part of its behaviour.
 *
 * The index can hold far more pictures than a page can paint, so the grid is
 * windowed: only the rows on screen exist as DOM, and the items behind them
 * arrive a page at a time. Pages are cached by their offset, so scrolling back
 * costs nothing, and every response carries the token of the search it was
 * asked for -- a reply for the previous query is dropped rather than mixed in.
 *
 * Module level on purpose, the same as the Tagger: leaving the tab and coming
 * back keeps the search, the scroll and the cached pages.
 */

import { signal } from "@preact/signals";
import {
  api,
  ApiError,
  browserFileUrl,
  MISSING,
  type BrowserFacet,
  type BrowserImage,
  type BrowserItem,
  type BrowserRoot,
  type BrowserSort,
  type BrowserStatus,
  type BrowserSearchQuery,
} from "./api";
import { load, mergeKnown, save } from "./persist";
import { preload } from "./preload";

/** One request's worth of items. Big enough that scrolling rarely waits. */
export const PAGE = 200;

/** Tile sizes the slider offers, in CSS pixels. */
export const TILE_MIN = 72;
export const TILE_MAX = 240;

/** The sizes the bar offers by name. The names are what you pick; the pixels are these. */
export const TILE_SIZES: { label: string; title: string; tile: number }[] = [
  { label: "S", title: "Small thumbnails", tile: 96 },
  { label: "M", title: "Medium thumbnails", tile: 136 },
  { label: "L", title: "Large thumbnails", tile: 184 },
  { label: "XL", title: "Extra large thumbnails", tile: 240 },
];

const PREFS_KEY = "browserPrefs";

export interface BrowserPrefs {
  query: string;
  /** A root id, or 0 for every root: persist.ts keeps types, not nulls. */
  root: number;
  source: string;
  model: string;
  sort: BrowserSort;
  tile: number;
}

export const DEFAULT_PREFS: BrowserPrefs = {
  query: "",
  root: 0,
  source: "",
  model: "",
  sort: "newest",
  tile: 128,
};

function normalizePrefs(saved: unknown): BrowserPrefs {
  const merged = mergeKnown(DEFAULT_PREFS, saved);
  const sorts: BrowserSort[] = ["newest", "oldest", "name"];
  return {
    ...merged,
    sort: sorts.includes(merged.sort) ? merged.sort : "newest",
    tile: Math.min(TILE_MAX, Math.max(TILE_MIN, Math.round(merged.tile) || DEFAULT_PREFS.tile)),
    root: Number.isFinite(merged.root) ? Math.max(0, Math.round(merged.root)) : 0,
  };
}

export const prefs = signal<BrowserPrefs>(normalizePrefs(load<unknown>(PREFS_KEY, null)));

// ---------------------------------------------------------------------------
// server state
// ---------------------------------------------------------------------------
export const roots = signal<BrowserRoot[]>([]);
export const status = signal<BrowserStatus | null>(null);
export const facetSources = signal<BrowserFacet[]>([]);
export const facetModels = signal<BrowserFacet[]>([]);
/** Every tag the index has read, most used first. */
export const facetTags = signal<BrowserFacet[]>([]);
/** True while the status route answers 404: this build of the server has no browser. */
export const unavailable = signal(false);
/** The last thing that went wrong, shown in the left column rather than a toast. */
export const loadError = signal("");
/** What Add said when it refused, under the path box. */
export const addError = signal("");
export const addPath = signal("");
export const addBusy = signal(false);

// ---------------------------------------------------------------------------
// the result window
// ---------------------------------------------------------------------------
export type PageCache = Record<number, BrowserItem[]>;

export const total = signal(0);
export const pages = signal<PageCache>({});
/** Which page index is in flight, so a visible range does not ask twice. */
const inFlight = new Set<number>();
/** Incremented whenever the search changes; a reply for an older one is dropped. */
export const token = signal(0);

/** The picture the detail pane is showing, by position in the result list. */
export const selected = signal<number | null>(null);
export const detail = signal<BrowserImage | null>(null);
export const detailBusy = signal(false);
/** The open picture is filling the window rather than the panel. */
export const fullView = signal(false);

/**
 * Where the grid was scrolled to. Module level like everything else here, so
 * leaving the tab and coming back lands on the same row.
 */
let gridScroll = 0;
export const savedScroll = (): number => gridScroll;
export function rememberScroll(top: number): void {
  gridScroll = top;
}

/** Pages on screen whose contents are from before the last quiet reload. */
const stale = new Set<number>();
/** The range the grid last asked for, so a quiet reload knows what to re-read. */
let lastRange: [number, number] = [0, 0];

/** Add a word to the search, or take it back out: what clicking a tag does. */
export function toggleQueryTerm(query: string, term: string): string {
  const words = query
    .split(",")
    .map((word) => word.trim())
    .filter(Boolean);
  const at = words.findIndex((word) => word.toLowerCase() === term.toLowerCase());
  if (at >= 0) words.splice(at, 1);
  else words.push(term);
  return words.join(", ");
}

// ---------------------------------------------------------------------------
// pure helpers
// ---------------------------------------------------------------------------

/** How many fixed tiles fit across a grid of this width. Never fewer than one. */
export function columnsFor(width: number, tile: number, gap: number): number {
  if (!(width > 0) || !(tile > 0)) return 1;
  return Math.max(1, Math.floor((width + gap) / (tile + gap)));
}

export interface WindowInput {
  scrollTop: number;
  viewportH: number;
  tile: number;
  gap: number;
  cols: number;
  total: number;
  overscanRows: number;
}

export interface WindowRange {
  /** Index of the first item to render. */
  startIndex: number;
  /** One past the last item to render. */
  endIndex: number;
  /** Spacer heights standing in for the rows above and below. */
  padTop: number;
  padBottom: number;
  rows: number;
}

/**
 * Which slice of the result list the grid has to paint, and how much empty
 * height stands in for the rest. Rows are all one height, so this is
 * arithmetic rather than measurement.
 */
export function visibleRange(input: WindowInput): WindowRange {
  const cols = Math.max(1, Math.floor(input.cols) || 1);
  const count = Math.max(0, Math.floor(input.total) || 0);
  const rows = Math.ceil(count / cols);
  if (!rows) return { startIndex: 0, endIndex: 0, padTop: 0, padBottom: 0, rows: 0 };

  const rowH = input.tile + input.gap;
  const overscan = Math.max(0, Math.floor(input.overscanRows) || 0);
  const top = Math.max(0, input.scrollTop);
  const firstRow = Math.max(0, Math.floor(top / rowH) - overscan);
  const lastRow = Math.min(
    rows - 1,
    Math.floor((top + Math.max(0, input.viewportH)) / rowH) + overscan,
  );

  return {
    startIndex: firstRow * cols,
    endIndex: Math.min(count, (lastRow + 1) * cols),
    padTop: firstRow * rowH,
    padBottom: Math.max(0, (rows - 1 - lastRow) * rowH),
    rows,
  };
}

/** The page indexes a visible range needs, in the order they will be read. */
export function pagesFor(startIndex: number, endIndex: number): number[] {
  if (endIndex <= startIndex) return [];
  const first = Math.floor(startIndex / PAGE);
  const last = Math.floor((endIndex - 1) / PAGE);
  const out: number[] = [];
  for (let page = first; page <= last; page += 1) out.push(page);
  return out;
}

/**
 * Fold one arrived page into the cache. A reply whose token is not the one the
 * current search is on is the answer to a question nobody is asking any more,
 * so the cache comes back untouched.
 */
export function mergePage(
  cache: PageCache,
  cache_token: number,
  current: number,
  page: number,
  items: BrowserItem[],
): PageCache {
  if (cache_token !== current) return cache;
  return { ...cache, [page]: items };
}

/** Take one row out of the cache, by id: the file behind it is gone. */
export function dropFromCache(cache: PageCache, id: number): PageCache {
  const out: PageCache = {};
  let hit = false;
  for (const [key, items] of Object.entries(cache)) {
    const kept = items.filter((item) => item.id !== id);
    if (kept.length !== items.length) hit = true;
    out[Number(key)] = kept;
  }
  return hit ? out : cache;
}

/** The item at a position in the result list, or null while its page is out. */
export function itemAt(cache: PageCache, index: number): BrowserItem | null {
  if (index < 0) return null;
  const page = cache[Math.floor(index / PAGE)];
  return page ? (page[index % PAGE] ?? null) : null;
}

/** The query the current filters describe, without the paging part. */
export function queryOf(current: BrowserPrefs): BrowserSearchQuery {
  return {
    q: current.query.trim() || undefined,
    root: current.root || null,
    source: current.source || undefined,
    model: current.model || undefined,
    sort: current.sort,
  };
}

/** Everything that changes which pictures match, as one comparable string. */
export function filtersKey(current: BrowserPrefs): string {
  return [current.query.trim(), current.root, current.source, current.model, current.sort].join(
    "\u0000",
  );
}

/** "Indexing <path>: parsed 40" while a scan runs, else "1,203 images". */
export function statusLine(current: BrowserStatus | null): string {
  if (!current) return "";
  if (current.scanning) {
    const where = current.current ? `Indexing ${current.current}` : "Indexing";
    return `${where}: parsed ${current.parsed.toLocaleString()}`;
  }
  if (current.queued) return `${current.queued.toLocaleString()} folders queued`;
  return `${current.total.toLocaleString()} ${current.total === 1 ? "image" : "images"}`;
}

/** The one-line summary of a picture's settings, for the detail pane. */
export function paramsLine(image: BrowserImage): string {
  const bits: string[] = [];
  if (image.model) bits.push(image.model);
  if (image.sampler) bits.push(image.sampler);
  if (image.scheduler) bits.push(image.scheduler);
  if (image.steps !== null) bits.push(`${image.steps} steps`);
  if (image.cfg !== null) bits.push(`CFG ${image.cfg}`);
  if (image.seed !== null) bits.push(`seed ${image.seed}`);
  if (image.width && image.height) bits.push(`${image.width}x${image.height}`);
  return bits.join(" / ");
}

/**
 * Where the arrow keys land from here. Out of range stays put, so holding a
 * key at the edge of the grid does nothing rather than wrapping around.
 */
export function moveSelection(
  index: number,
  key: string,
  cols: number,
  count: number,
): number {
  const step =
    key === "ArrowRight" ? 1 : key === "ArrowLeft" ? -1 : key === "ArrowDown" ? cols : key === "ArrowUp" ? -cols : 0;
  if (!step) return index;
  const next = index + step;
  return next >= 0 && next < count ? next : index;
}

// ---------------------------------------------------------------------------
// talking to the server
// ---------------------------------------------------------------------------
const missing = (error: unknown): boolean =>
  error instanceof ApiError && (error.status === 404 || error.status === 405);

/**
 * Say what went wrong, and never more than that: a 404 for one picture or one
 * folder is about that one. Only the status route speaks for the whole browser.
 */
function note(error: unknown): void {
  loadError.value = error instanceof Error ? error.message : String(error);
}

export function setPrefs(part: Partial<BrowserPrefs>): void {
  const next = normalizePrefs({ ...prefs.value, ...part });
  const before = filtersKey(prefs.value);
  prefs.value = next;
  save(PREFS_KEY, next);
  if (filtersKey(next) !== before) void resetResults();
}

/** Start the result list over: new token, empty cache, first count. */
export async function resetResults(): Promise<void> {
  token.value += 1;
  inFlight.clear();
  stale.clear();
  pages.value = {};
  total.value = 0;
  selected.value = null;
  detail.value = null;
  fullView.value = false;
  gridScroll = 0;
  await loadPage(0);
}

/**
 * Re-read what is on screen without letting go of it. The index moved under
 * the same search -- a scan finished, a file arrived -- so the rows are read
 * again in place: the old ones stay up until the new ones land, and the
 * scroll, the selection and the open picture are left where they are.
 */
export async function reloadResults(): Promise<void> {
  token.value += 1;
  inFlight.clear();
  for (const key of Object.keys(pages.value)) stale.add(Number(key));
  const mine = token.value;
  const wanted = pagesFor(lastRange[0], lastRange[1]);
  await Promise.all((wanted.length ? wanted : [0]).map((page) => loadPage(page)));
  // Overtaken by a newer reload or search: the cache is that one's to tidy.
  if (mine !== token.value) return;
  // Whatever was cached off screen is from the old index: drop it, so it is
  // read fresh when it is scrolled to.
  const kept: PageCache = {};
  for (const [key, items] of Object.entries(pages.value)) {
    if (!stale.has(Number(key))) kept[Number(key)] = items;
  }
  stale.clear();
  pages.value = kept;
}

async function loadPage(page: number): Promise<void> {
  if (unavailable.value || inFlight.has(page)) return;
  if (pages.value[page] && !stale.has(page)) return;
  const mine = token.value;
  inFlight.add(page);
  try {
    const answer = await api.browserSearch({
      ...queryOf(prefs.value),
      offset: page * PAGE,
      limit: PAGE,
    });
    if (mine !== token.value) return;
    total.value = answer.total;
    pages.value = mergePage(pages.value, mine, token.value, page, answer.items);
    stale.delete(page);
    loadError.value = "";
  } catch (error) {
    if (mine !== token.value) return;
    note(error);
    retryPages();
  } finally {
    // A newer search has its own marks; this one's went when the token moved.
    if (mine === token.value) inFlight.delete(page);
  }
}

/** How long a failed page waits before it is asked for again. */
export const RETRY = 3000;
let retryTimer: ReturnType<typeof setTimeout> | null = null;

/** Ask again for what is on screen, or the gap stays until something scrolls. */
function retryPages(): void {
  if (retryTimer !== null) return;
  retryTimer = setTimeout(() => {
    retryTimer = null;
    if (watching) ensureRange(lastRange[0], Math.max(lastRange[1], lastRange[0] + 1));
  }, RETRY);
}

/** Ask for whatever the rows now on screen still need. */
export function ensureRange(startIndex: number, endIndex: number): void {
  lastRange = [startIndex, endIndex];
  for (const page of pagesFor(startIndex, endIndex)) void loadPage(page);
}

export async function loadRoots(): Promise<void> {
  try {
    const answer = await api.browserRoots();
    roots.value = answer.roots;
    loadError.value = "";
  } catch (error) {
    note(error);
  }
}

/**
 * Counting every tag reads every prompt in the index, which takes seconds on a
 * big one. So a picture arriving only marks the counts as due, and they are
 * read again at most this often.
 */
export const FACETS_EVERY = 60_000;
let facetsRead = 0;
let facetsRoot = -1;
let facetsDue = false;

async function freshenFacets(): Promise<void> {
  const due = facetsDue && Date.now() - facetsRead >= FACETS_EVERY;
  if (due || facetsRoot !== prefs.value.root) await loadFacets();
}

export async function loadFacets(): Promise<void> {
  facetsRead = Date.now();
  facetsRoot = prefs.value.root;
  facetsDue = false;
  try {
    const answer = await api.browserFacets(prefs.value.root || null);
    facetSources.value = answer.sources;
    facetModels.value = answer.models;
  } catch (error) {
    note(error);
  }
  try {
    const answer = await api.browserTags(prefs.value.root || null);
    facetTags.value = answer === MISSING ? [] : answer.tags;
  } catch (error) {
    note(error);
  }
}

/** Show one indexed folder in the host's file manager. */
export async function openRoot(id: number): Promise<void> {
  try {
    await api.browserOpenRoot(id);
    loadError.value = "";
  } catch (error) {
    loadError.value = error instanceof Error ? error.message : String(error);
  }
}

export async function addRoot(): Promise<void> {
  const path = addPath.value.trim();
  if (!path || addBusy.value) return;
  addBusy.value = true;
  addError.value = "";
  try {
    await api.browserAddRoot(path);
    addPath.value = "";
    await loadRoots();
    await refresh();
  } catch (error) {
    addError.value = error instanceof Error ? error.message : String(error);
  } finally {
    addBusy.value = false;
  }
}

export async function removeRoot(id: number): Promise<void> {
  try {
    await api.browserRemoveRoot(id);
    if (prefs.value.root === id) setPrefs({ root: 0 });
    await loadRoots();
    await refresh();
  } catch (error) {
    note(error);
  }
}

export async function rescan(rootId: number | null): Promise<void> {
  try {
    await api.browserRescan(rootId);
    await pollOnce();
  } catch (error) {
    note(error);
  }
}

/**
 * Re-read the roots, the facets and the result list, in that order. The list
 * is started over only when there is none yet: coming back to the tab is not
 * a new search, so what was on screen is re-read where it stands.
 */
export async function refresh(): Promise<void> {
  // a rescan may have re-read any row, so nothing read before it is trusted
  details.clear();
  void loadFacets();
  await loadRoots();
  await showResults();
}

/** The tab is back on screen: the same, without counting every tag again. */
export async function resume(): Promise<void> {
  details.clear();
  facetsDue = true;
  void freshenFacets();
  await showResults();
}

async function showResults(): Promise<void> {
  if (Object.keys(pages.value).length) await reloadResults();
  else await resetResults();
}

/** Counts the opens, so a slow answer for a picture already left is dropped. */
let opening = 0;

/**
 * Rows already read, by id, so a step back onto one is instant and the
 * neighbours can be read ahead of the arrow that will land on them.
 */
const details = new Map<number, BrowserImage>();
const DETAILS_HELD = 200;

async function readDetail(id: number): Promise<BrowserImage> {
  const have = details.get(id);
  if (have) return have;
  const image = await api.browserImage(id);
  details.set(id, image);
  while (details.size > DETAILS_HELD) {
    const oldest = details.keys().next().value;
    if (oldest === undefined) break;
    details.delete(oldest);
  }
  return image;
}

/** Read the rows either side of `index`, and fetch their pictures. */
function readAhead(index: number): void {
  for (const near of [index + 1, index - 1]) {
    const item = itemAt(pages.value, near);
    if (!item) continue;
    preload([browserFileUrl(item.id)]);
    void readDetail(item.id).catch(() => undefined);
  }
}

export async function openDetail(index: number): Promise<void> {
  opening += 1;
  const mine = opening;
  selected.value = index;
  // The arrows can walk onto a row whose page has not arrived yet.
  if (!itemAt(pages.value, index)) await loadPage(Math.floor(index / PAGE));
  const item = itemAt(pages.value, index);
  if (!item || mine !== opening) return;
  const have = details.get(item.id);
  if (have) {
    detail.value = have;
    detailBusy.value = false;
    readAhead(index);
    return;
  }
  detailBusy.value = true;
  try {
    const image = await readDetail(item.id);
    if (mine === opening) {
      detail.value = image;
      readAhead(index);
    }
  } catch (error) {
    // Only this picture is gone, and the server has dropped its row by now.
    if (missing(error)) {
      dropItem(item.id);
      if (mine === opening) closeDetail();
    }
    note(error);
  } finally {
    if (mine === opening) detailBusy.value = false;
  }
}

/** Shut the open picture. The tile stays marked, so the place is not lost. */
export function closeDetail(): void {
  opening += 1;
  detail.value = null;
  detailBusy.value = false;
  fullView.value = false;
}

let dropTimer: ReturnType<typeof setTimeout> | null = null;

/**
 * Take out a picture the server says is gone. Its page is now one short, so
 * the rows are read again, once for however many went together.
 */
export function dropItem(id: number): void {
  const next = dropFromCache(pages.value, id);
  if (next === pages.value) return;
  pages.value = next;
  total.value = Math.max(0, total.value - 1);
  if (dropTimer !== null) clearTimeout(dropTimer);
  dropTimer = setTimeout(() => {
    dropTimer = null;
    if (watching) void reloadResults();
  }, 400);
}

/**
 * A thumbnail that did not load says nothing by itself: the server may be
 * busy or restarting. The row goes only when the server says the file has.
 */
export async function checkGone(id: number): Promise<boolean> {
  try {
    await api.browserImage(id);
    return false;
  } catch (error) {
    if (!missing(error)) return false;
    dropItem(id);
    return true;
  }
}

// ---------------------------------------------------------------------------
// status polling
// ---------------------------------------------------------------------------
/** While a scan runs the numbers move; when nothing is happening they do not. */
export const FAST_POLL = 1500;
export const SLOW_POLL = 15000;

export function pollDelay(current: BrowserStatus | null): number {
  if (!current) return SLOW_POLL;
  return current.scanning || current.queued > 0 ? FAST_POLL : SLOW_POLL;
}

let timer: ReturnType<typeof setTimeout> | null = null;
let watching = false;
/** Which visit to the tab a poll belongs to: one left behind must not go on. */
let visit = 0;

export async function pollOnce(): Promise<void> {
  try {
    const answer = await api.browserStatus();
    const before = status.value;
    status.value = answer;
    roots.value = answer.roots;
    loadError.value = "";
    const back = unavailable.value;
    unavailable.value = false;
    // New rows are shown as they come. The counts beside them follow when no
    // scan is running, and only now and then while pictures keep arriving.
    const moved = !!before && before.total !== answer.total;
    const settled = !!before && before.scanning && !answer.scanning;
    if (moved || settled) facetsDue = true;
    if (moved || settled || back) await reloadResults();
    if (!answer.scanning) void freshenFacets();
  } catch (error) {
    if (missing(error)) unavailable.value = true;
    else note(error);
  }
}

function schedule(mine: number): void {
  if (!watching || mine !== visit) return;
  timer = setTimeout(() => {
    void pollOnce().then(() => schedule(mine));
  }, pollDelay(status.value));
}

/** Called when the tab mounts: poll while it is on screen and not after. */
export function startWatching(): void {
  if (watching) return;
  watching = true;
  visit += 1;
  const mine = visit;
  void pollOnce().then(() => schedule(mine));
}

export function stopWatching(): void {
  watching = false;
  if (timer !== null) clearTimeout(timer);
  timer = null;
}
