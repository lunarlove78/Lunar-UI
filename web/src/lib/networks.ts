/**
 * The extra-networks list, merged.
 *
 * LoRAs and embeddings are two folders but one gesture: you are looking for a
 * name and you want to put it in the prompt. They share a search box, a sort
 * and a list, and the only thing that stays per-kind is what a click writes
 * and how "on" is read. Checkpoints are not here at all -- picking one is a
 * top-bar job, not a browse.
 *
 * Pure, so the merge and the filter can be tested without a DOM.
 */

import type { NetworkItem } from "./api";
import type { EmbeddingEntry, Fields, LoraEntry } from "./fields";
import { hasNetwork } from "./imageinfo";
import { appendToken, formatWeight, hasToken, tidy, wordMatcher } from "./prompt";

export type NetworkKind = "lora" | "embeddings";

export const NETWORK_KINDS: readonly NetworkKind[] = ["lora", "embeddings"];

/** What a card's meta line calls its folder. */
export const KIND_LABEL: Record<NetworkKind, string> = {
  lora: "Lora",
  embeddings: "TI",
};

/**
 * Only the form is left under the prompt row: the browse moved into the LORA
 * popup on the row itself. Every id an older build may have saved --
 * "networks", "checkpoints", "lora" -- lands on the one tab there is.
 */
export type SubTab = "generation";

export function normalizeSubTab(_value: unknown): SubTab {
  return "generation";
}

export type NetworkFilter = "all" | NetworkKind;

export type NetworkSort = "name" | "mtime";

/** Whatever localStorage held, as a sort this build still offers. */
export function normalizeSort(value: unknown): NetworkSort {
  return value === "mtime" ? "mtime" : "name";
}

/** One card: the file, and which folder it came out of. */
export interface MergedNetwork {
  kind: NetworkKind;
  item: NetworkItem;
}

/** Unique across folders, where a bare name would not be. */
export function cardKey(entry: MergedNetwork): string {
  return `${entry.kind}:${entry.item.name}`;
}

/**
 * Both folders as one list. A folder the server has no route for is null and
 * simply contributes nothing; the tab is empty only when both are.
 */
export function mergeNetworks(
  lists: Partial<Record<NetworkKind, NetworkItem[] | null>>,
): MergedNetwork[] {
  const out: MergedNetwork[] = [];
  for (const kind of NETWORK_KINDS) {
    for (const item of lists[kind] ?? []) out.push({ kind, item });
  }
  return out;
}

function matches(item: NetworkItem, wanted: string): boolean {
  return (
    item.name.toLowerCase().includes(wanted) ||
    item.rel.toLowerCase().includes(wanted) ||
    item.description.toLowerCase().includes(wanted)
  );
}

// ---------------------------------------------------------------------------
// folders
//
// The server hands every item the subfolder it sits in ("" at the kind's
// root), which is all a tree needs: the column on the left is built here, out
// of the same list the cards come from, so it can never disagree with them.
// ---------------------------------------------------------------------------

/** One folder in the column: a kind's root, or a subfolder of it. */
export interface FolderNode {
  kind: NetworkKind;
  /** "" for the kind's own root. */
  rel: string;
  /** The last path segment, or the kind's name at the root. */
  label: string;
  /** 0 at the root, 1 for its children, and so on. */
  depth: number;
  /** How many items sit directly in this folder, not in its subfolders. */
  count: number;
  /** How many sit in it or anywhere under it -- what picking it shows. */
  total: number;
  children: FolderNode[];
}

/** Which folder the grid is showing, or null for everything. */
export interface FolderSelection {
  kind: NetworkKind;
  rel: string;
}

export function folderKey(selection: FolderSelection): string {
  return `${selection.kind}:${selection.rel}`;
}

/** Whatever the server or localStorage held, as a "a/b" path or "". */
function cleanRel(raw: unknown): string {
  if (typeof raw !== "string") return "";
  return raw
    .replace(/\\/g, "/")
    .split("/")
    .map((part) => part.trim())
    .filter((part) => part && part !== ".")
    .join("/");
}

/** A saved selection, or null if it is not one this build understands. */
export function normalizeFolderSelection(raw: unknown): FolderSelection | null {
  if (!raw || typeof raw !== "object") return null;
  const source = raw as Record<string, unknown>;
  const kind = source.kind;
  if (typeof kind !== "string" || !NETWORK_KINDS.includes(kind as NetworkKind)) return null;
  return { kind: kind as NetworkKind, rel: cleanRel(source.rel) };
}

function sortChildren(node: FolderNode): void {
  node.children.sort((a, b) => a.label.localeCompare(b.label, undefined, { numeric: true }));
  for (const child of node.children) sortChildren(child);
}

/** Picking a folder shows everything under it, so every row counts that way. */
function fillTotals(node: FolderNode): number {
  let sum = node.count;
  for (const child of node.children) sum += fillTotals(child);
  node.total = sum;
  return sum;
}

/**
 * The folder column: one root per kind the filter is showing, each holding
 * every subfolder that has a file somewhere under it. A folder whose files
 * are all deeper down still appears, with a count of zero, because it is on
 * the way to them.
 */
export function buildFolderTree(
  merged: MergedNetwork[],
  filter: NetworkFilter = "all",
): FolderNode[] {
  const roots: FolderNode[] = [];

  for (const kind of NETWORK_KINDS) {
    if (filter !== "all" && filter !== kind) continue;
    const entries = merged.filter((entry) => entry.kind === kind);
    if (!entries.length) continue;

    const root: FolderNode = {
      kind,
      rel: "",
      label: KIND_LABEL[kind],
      depth: 0,
      count: 0,
      total: 0,
      children: [],
    };
    const index = new Map<string, FolderNode>([["", root]]);

    const ensure = (rel: string): FolderNode => {
      const found = index.get(rel);
      if (found) return found;
      const cut = rel.lastIndexOf("/");
      const parent = ensure(cut < 0 ? "" : rel.slice(0, cut));
      const node: FolderNode = {
        kind,
        rel,
        label: rel.slice(cut + 1),
        depth: parent.depth + 1,
        count: 0,
        total: 0,
        children: [],
      };
      parent.children.push(node);
      index.set(rel, node);
      return node;
    };

    for (const entry of entries) ensure(cleanRel(entry.item.rel)).count += 1;
    sortChildren(root);
    fillTotals(root);
    roots.push(root);
  }

  return roots;
}

/**
 * The tree as a list, in the order it reads on screen. `isOpen` decides which
 * folders show their children; the phone's select passes one that is always
 * true, so every folder is offered.
 */
export function flattenFolders(
  nodes: FolderNode[],
  isOpen: (node: FolderNode) => boolean = () => true,
): FolderNode[] {
  const out: FolderNode[] = [];
  const walk = (node: FolderNode): void => {
    out.push(node);
    if (!node.children.length || !isOpen(node)) return;
    for (const child of node.children) walk(child);
  };
  for (const node of nodes) walk(node);
  return out;
}

/** A LoRA subfolder and the date of the newest file directly in it. */
export interface RecentFolder {
  rel: string;
  mtime: number;
}

/**
 * The subfolders changed last, newest first. A folder is as new as the newest
 * LoRA directly in it, so a parent does not stand in for its children. The
 * root is left out: picking it shows everything, which All already does.
 */
export function recentFolders(items: readonly NetworkItem[], max = 3): RecentFolder[] {
  const newest = new Map<string, number>();
  for (const { rel, mtime } of items) {
    if (rel) newest.set(rel, Math.max(newest.get(rel) ?? 0, mtime));
  }
  return [...newest]
    .map(([rel, mtime]) => ({ rel, mtime }))
    .sort((a, b) => b.mtime - a.mtime || a.rel.localeCompare(b.rel))
    .slice(0, max);
}

/** Whether a selection still names a folder in this tree. */
export function hasFolder(nodes: FolderNode[], selection: FolderSelection | null): boolean {
  if (!selection) return false;
  const wanted = folderKey(selection);
  return flattenFolders(nodes).some((node) => folderKey(node) === wanted);
}

/**
 * Two files of the same kind whose stems differ only in case or in folder:
 * `<lora:name>` names both, and the engine picks one. The cards say so, and
 * this is the map that tells them which -- kind and folded stem to every one
 * of the clashing relative paths.
 */
export function duplicateStems(merged: MergedNetwork[]): Map<string, string[]> {
  const byStem = new Map<string, string[]>();
  for (const entry of merged) {
    const key = `${entry.kind}:${entry.item.stem.toLowerCase()}`;
    const names = byStem.get(key);
    if (names) names.push(entry.item.name);
    else byStem.set(key, [entry.item.name]);
  }
  const out = new Map<string, string[]>();
  for (const [key, names] of byStem) {
    if (names.length > 1) out.set(key, [...names].sort((a, b) => a.localeCompare(b)));
  }
  return out;
}

/** The key a card looks itself up by in {@link duplicateStems}. */
export function stemKey(entry: MergedNetwork): string {
  return `${entry.kind}:${entry.item.stem.toLowerCase()}`;
}

/**
 * What weight a click writes: the one the file's own sidecar asked for, and
 * otherwise the weight box in the bar. The server sends null rather than the
 * default when no sidecar set one, so the two are tellable apart.
 */
export function cardWeight(
  item: NetworkItem,
  fallback: number,
  defaults: Readonly<Record<string, number>> = {},
): number {
  // The user's own default wins over the sidecar's, which wins over the box.
  const own = defaults[loraKey(item.stem)];
  if (typeof own === "number" && Number.isFinite(own)) return own;
  const preferred = item.preferred_weight;
  return typeof preferred === "number" && Number.isFinite(preferred) ? preferred : fallback;
}

// ---------------------------------------------------------------------------
// what a click selects
//
// A card no longer types into the prompt box. It puts the file in the bar
// above the sub-tabs, and the bar is what the two prompts are built from when
// a job is sent: a weight stays editable, a removal takes out everything the
// file added, and a prompt you typed yourself is never rewritten under you.
// ---------------------------------------------------------------------------

/** The extensions a LoRA name may carry, the same list the engine scans for. */
const MODEL_SUFFIX = /\.(safetensors|ckpt|pt|pth|sft|bin)$/i;

/** A `<lora:...>` (or `<lyco:...>`) tag: the name, then its weights. */
const LORA_TAG = /<(?:lora|lyco):([^:<>]+?)((?::[-+]?[0-9]*\.?[0-9]+){0,2})\s*>/gi;

/**
 * The identity of a LoRA tag's name: the filename stem, folded. The engine
 * resolves a tag by relative path first and by stem after, so `style/foo`,
 * `foo.safetensors` and `FOO` all name one file and the bar has to see them
 * as one name too.
 */
export function loraStem(name: string): string {
  const base = ((name ?? "").trim().replace(/\\/g, "/").split("/").pop() ?? "").trim();
  // ".safetensors" is a strange name, but stripping it would leave nothing and
  // make every such tag the same file.
  const cut = base.replace(MODEL_SUFFIX, "").trim();
  return cut || base;
}

export function loraKey(name: string): string {
  return loraStem(name).toLowerCase();
}

/**
 * Whether a bar entry names a file the catalogue does not have: an imported
 * prompt can ask for a LoRA this install never downloaded. A catalogue that
 * has not loaded yet is null, and says nothing about any file, so nothing is
 * missing until it has.
 */
export function isMissing(
  entry: Pick<LoraEntry, "name" | "stem">,
  catalogue: readonly NetworkItem[] | null,
): boolean {
  if (!catalogue) return false;
  return !hasNetwork(entry.stem || entry.name, [...catalogue]);
}

/**
 * The bar's LoRAs split into the ones a job can use and the ones it cannot.
 * The engine would refuse a tag it cannot resolve, so a missing one is left
 * out of the request, and the caller says so.
 */
export function splitMissing(
  loras: readonly LoraEntry[],
  catalogue: readonly NetworkItem[] | null,
): { kept: LoraEntry[]; missing: LoraEntry[] } {
  const kept: LoraEntry[] = [];
  const missing: LoraEntry[] = [];
  for (const entry of loras) (isMissing(entry, catalogue) ? missing : kept).push(entry);
  return { kept, missing };
}

/** The bar entry a LoRA card's click makes. */
export function loraEntry(item: NetworkItem, weight: number): LoraEntry {
  const entry: LoraEntry = { name: item.name, stem: item.stem, weight };
  const activation = item.activation_text?.trim();
  const negative = item.negative_text?.trim();
  if (activation) entry.activation = activation;
  if (negative) entry.negative = negative;
  return entry;
}

/** The bar entry an embedding card's click makes. */
export function embeddingEntry(item: NetworkItem, negative: boolean): EmbeddingEntry {
  return { name: item.name, stem: item.stem, negative };
}

/**
 * Click again to take it back out. A file already in the bar comes out
 * whichever box it was headed for, so a second click is always a removal
 * rather than a silent move to the other prompt.
 */
export function toggleEntry<T extends { name: string }>(list: readonly T[], entry: T): T[] {
  const without = list.filter((held) => held.name !== entry.name);
  return without.length === list.length ? [...list, entry] : without;
}

export function hasEntry(list: readonly { name: string }[], name: string): boolean {
  return list.some((held) => held.name === name);
}

/** Take every LoRA tag the bar owns out of one text, weights and all. */
function stripLoras(text: string, keys: ReadonlySet<string>): string {
  if (!keys.size) return text;
  return tidy(text.replace(LORA_TAG, (tag, name: string) => (keys.has(loraKey(name)) ? "" : tag)));
}

/** Tags go on with a space, the way they read in a prompt; words with a comma. */
function appendTag(text: string, tag: string): string {
  const base = text.trim();
  return base ? `${base} ${tag}` : tag;
}

function appendWord(text: string, word: string): string {
  return hasToken(text, wordMatcher(word)) ? text : appendToken(text, word);
}

/** What the bar writes into one prompt/negative pair. */
function applyPair(
  prompt: string,
  negative: string,
  loras: readonly LoraEntry[],
  embeddings: readonly EmbeddingEntry[],
): { prompt: string; negative: string } {
  const keys = new Set(loras.map((entry) => loraKey(entry.stem)));
  let next = stripLoras(prompt, keys);
  let bad = stripLoras(negative, keys);

  // The bar wins: a tag typed for the same file has already been stripped, so
  // the weight on screen is the weight that is sent.
  for (const entry of loras) {
    next = appendTag(next, `<lora:${entry.stem}:${formatWeight(entry.weight)}>`);
  }
  for (const entry of loras) {
    if (entry.activation) next = appendWord(next, entry.activation);
    if (entry.negative) bad = appendWord(bad, entry.negative);
  }
  for (const entry of embeddings) {
    if (entry.negative) bad = appendWord(bad, entry.stem);
    else next = appendWord(next, entry.stem);
  }

  return { prompt: next, negative: bad };
}

/** The prompt keys a request carries, once the bar has had its say. */
export interface NetworkPrompts {
  prompt: string;
  negative_prompt: string;
  hr_prompt?: string;
  hr_negative_prompt?: string;
}

/**
 * Fold the bar into the prompts a job is built from. Pure: the form keeps the
 * text you typed, and this is the only place the tags are written.
 *
 * The hires pair is only touched when it holds something, because an empty
 * hires prompt means "use the one above" and filling it in would change that.
 */
export function applyNetworks(fields: Fields): NetworkPrompts {
  const loras = fields.loras ?? [];
  const embeddings = fields.embeddings ?? [];
  const main = applyPair(fields.prompt, fields.negative_prompt, loras, embeddings);
  const out: NetworkPrompts = { prompt: main.prompt, negative_prompt: main.negative };

  if (!loras.length && !embeddings.length) return out;
  const hrPrompt = fields.hr_prompt ?? "";
  const hrNegative = fields.hr_negative_prompt ?? "";
  if (hrPrompt.trim() || hrNegative.trim()) {
    const hires = applyPair(hrPrompt, hrNegative, loras, embeddings);
    out.hr_prompt = hires.prompt;
    out.hr_negative_prompt = hires.negative;
  }
  return out;
}

/**
 * Lift the `<lora:...>` tags out of an imported prompt and into bar entries.
 *
 * An infotext carries its LoRAs as text, which is exactly what the bar is for:
 * a read image arrives with its files in the bar, editable, rather than as a
 * line of tags at the end of the prompt. Embeddings are left where they are --
 * they are bare words, indistinguishable from the rest of the prompt.
 */
export function splitLoraTags(prompt: string): { prompt: string; loras: LoraEntry[] } {
  const loras: LoraEntry[] = [];
  const seen = new Set<string>();
  const text = prompt.replace(LORA_TAG, (tag, name: string, weights: string) => {
    const key = loraKey(name);
    if (!key) return tag;
    if (seen.has(key)) return "";
    seen.add(key);
    const first = weights.split(":").filter(Boolean)[0];
    const weight = first === undefined ? 1 : Number.parseFloat(first);
    loras.push({
      name: name.trim(),
      stem: loraStem(name),
      weight: Number.isFinite(weight) ? weight : 1,
    });
    return "";
  });
  return { prompt: loras.length ? tidy(text) : prompt, loras };
}

export interface ListOptions {
  filter: NetworkFilter;
  search: string;
  sort: NetworkSort;
  /** Null shows every folder; a selection shows it and everything under it. */
  folder?: FolderSelection | null;
  /**
   * Null keeps every LoRA; a family name keeps the LoRAs made for it, and ""
   * the ones nothing could place. Embeddings say nothing about it, so they
   * are left alone.
   */
  base?: string | null;
}

export interface BaseCount {
  name: string;
  count: number;
}

/** The families the LoRAs were made for, most LoRAs first; "" is unknown, last. */
export function baseModels(merged: MergedNetwork[]): BaseCount[] {
  const counts = new Map<string, number>();
  for (const entry of merged) {
    if (entry.kind !== "lora") continue;
    const name = entry.item.base_model ?? "";
    counts.set(name, (counts.get(name) ?? 0) + 1);
  }
  return [...counts.entries()]
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) =>
      a.name === "" ? 1 : b.name === "" ? -1 : b.count - a.count || a.name.localeCompare(b.name),
    );
}

/**
 * Whether a file's folder is the picked one or sits under it. A folder in the
 * tree stands for its whole branch: clicking "style" lists what is in it and
 * in "style/anime" too, which is how a deep shelf is browsed rather than
 * walked folder by folder.
 */
function underFolder(rel: string, root: string): boolean {
  return !root || rel === root || rel.startsWith(`${root}/`);
}

/** The rows actually on screen: the chosen folder, the search, the sort. */
export function visibleNetworks(
  merged: MergedNetwork[],
  options: ListOptions,
): MergedNetwork[] {
  const wanted = options.search.trim().toLowerCase();
  const folder = options.folder ?? null;
  const base = options.base ?? null;
  const kept = merged.filter(
    (entry) =>
      (options.filter === "all" || entry.kind === options.filter) &&
      (base === null || entry.kind !== "lora" || (entry.item.base_model ?? "") === base) &&
      (!folder || (entry.kind === folder.kind && underFolder(cleanRel(entry.item.rel), folder.rel))) &&
      (!wanted || matches(entry.item, wanted)),
  );

  const byName = (a: MergedNetwork, b: MergedNetwork) =>
    a.item.name.localeCompare(b.item.name, undefined, { numeric: true });

  // Two orders, and each has one direction worth having: A to Z, or the file
  // you added last at the top. Same-stamp files fall back to the name, so a
  // folder copied in one go still reads in order.
  return kept.sort((a, b) =>
    options.sort === "name" ? byName(a, b) : b.item.mtime - a.item.mtime || byName(a, b),
  );
}

// ---------------------------------------------------------------------------
// the list's thumbnail size, and the enlarged preview
// ---------------------------------------------------------------------------

export type ThumbSize = "s" | "m" | "l";

export const THUMB_SIZES: readonly ThumbSize[] = ["s", "m", "l"];

/** Pixels per side: the row's own 44, then two sizes that want a card grid. */
export const THUMB_PX: Record<ThumbSize, number> = { s: 44, m: 96, l: 160 };

/** What the hover shows, per side. */
export const HOVER_PX = 320;

/** Whatever localStorage held, as a size this build offers. */
export function normalizeThumb(value: unknown): ThumbSize {
  return value === "m" || value === "l" ? value : "s";
}

/**
 * Where the enlarged preview's top-left goes: beside the cursor, on the right
 * when it fits and the left when not, then clamped so every edge stays inside
 * the window.
 */
export function hoverPosition(
  cursor: { x: number; y: number },
  viewport: { width: number; height: number },
  size: number = HOVER_PX,
  gap = 16,
): { left: number; top: number } {
  let left = cursor.x + gap;
  if (left + size > viewport.width) {
    const across = cursor.x - gap - size;
    // with no room on either side the clamp below keeps it on screen
    if (across >= 0) left = across;
  }
  const room = (extent: number, at: number) => Math.max(0, Math.min(at, extent - size));
  return { left: room(viewport.width, left), top: room(viewport.height, cursor.y - size / 2) };
}
