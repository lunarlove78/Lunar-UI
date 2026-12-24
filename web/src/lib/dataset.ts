/**
 * The Tagger's dataset view: the pure half.
 *
 * A dataset is a folder of images, each with or without a .txt of tags beside
 * it. Everything here is arithmetic on that list -- what the filter shows,
 * what a bulk edit will be asked to do, how its report reads -- so it can be
 * tested without a server or a DOM.
 */

import { parseLines, RULE_ARROW } from "./tagger";

/** One image. `text` is null when it has no tag file yet. */
export interface DatasetItem {
  rel: string;
  text: string | null;
  /** The image's own time, so an edited picture gets a new address. */
  mtime: number;
}

export interface DatasetListing {
  ok: boolean;
  input_dir: string;
  count: number;
  with_txt: number;
  truncated: boolean;
  items: DatasetItem[];
}

export interface BulkEdit {
  replace: { find: string; replace: string }[];
  remove: string[];
  prepend: string[];
  append: string[];
  inside: boolean;
  case_sensitive: boolean;
  dedupe: boolean;
}

export interface BulkEditResult {
  ok: boolean;
  dry_run: boolean;
  images: number;
  files: number;
  missing: number;
  changed: number;
  samples: { rel: string; before: string; after: string }[];
}

/** The four boxes and two switches, as typed. */
export interface BulkDrafts {
  remove: string;
  replace: string;
  prepend: string;
  append: string;
  inside: boolean;
  caseSensitive: boolean;
  dedupe: boolean;
}

export const EMPTY_BULK: BulkDrafts = {
  remove: "",
  replace: "",
  prepend: "",
  append: "",
  inside: false,
  caseSensitive: false,
  dedupe: false,
};

export type DatasetShow = "all" | "tagged" | "untagged";

export function datasetThumbUrl(dir: string, rel: string, mtime: number): string {
  return `/api/tagger/dataset/thumb?dir=${encodeURIComponent(dir)}&rel=${encodeURIComponent(rel)}&v=${mtime}`;
}

export function datasetFileUrl(dir: string, rel: string, mtime: number): string {
  return `/api/tagger/dataset/file?dir=${encodeURIComponent(dir)}&rel=${encodeURIComponent(rel)}&v=${mtime}`;
}

/** The file name without its folders, for a caption under a picture. */
export function baseName(rel: string): string {
  const at = rel.lastIndexOf("/");
  return at === -1 ? rel : rel.slice(at + 1);
}

/** A tag file as a list, read the way the server reads it. */
export function splitTags(text: string | null | undefined): string[] {
  return (text ?? "")
    .split(",")
    .map((tag) => tag.trim())
    .filter((tag) => tag.length > 0);
}

/**
 * What the grid shows. The query is matched against the file name and the tag
 * text, every word of it, so "red hat" finds files that carry both.
 */
export function filterItems(
  items: readonly DatasetItem[],
  query: string,
  show: DatasetShow,
): DatasetItem[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  return items.filter((item) => {
    if (show === "tagged" && item.text === null) return false;
    if (show === "untagged" && item.text !== null) return false;
    if (!words.length) return true;
    const hay = `${item.rel}\n${item.text ?? ""}`.toLowerCase();
    return words.every((word) => hay.includes(word));
  });
}

/** `find => replace` entries; one with no arrow replaces with nothing. */
export function parsePairs(text: string): { find: string; replace: string }[] {
  const pairs: { find: string; replace: string }[] = [];
  for (const entry of parseLines(text)) {
    const at = entry.indexOf(RULE_ARROW);
    const find = (at === -1 ? entry : entry.slice(0, at)).trim();
    if (!find) continue;
    pairs.push({ find, replace: at === -1 ? "" : entry.slice(at + RULE_ARROW.length).trim() });
  }
  return pairs;
}

export function buildEdit(drafts: BulkDrafts): BulkEdit {
  return {
    replace: parsePairs(drafts.replace),
    remove: parseLines(drafts.remove),
    prepend: parseLines(drafts.prepend),
    append: parseLines(drafts.append),
    inside: drafts.inside,
    case_sensitive: drafts.caseSensitive,
    dedupe: drafts.dedupe,
  };
}

export function editIsEmpty(edit: BulkEdit): boolean {
  return !(
    edit.dedupe ||
    edit.replace.length ||
    edit.remove.length ||
    edit.prepend.length ||
    edit.append.length
  );
}

/** What makes two tags the same: case, edge spaces and `_` vs space ignored. */
export function dedupeKey(tag: string): string {
  return tag.trim().toLowerCase().replace(/_/g, " ");
}

/**
 * Drop repeated tags, keeping the first one as written and where it was.
 * `long_hair` and `Long hair` count as one tag.
 */
export function dedupeTags(tags: readonly string[]): { tags: string[]; removed: number } {
  const seen = new Set<string>();
  const kept: string[] = [];
  for (const tag of tags) {
    const key = dedupeKey(tag);
    if (seen.has(key)) continue;
    seen.add(key);
    kept.push(tag);
  }
  return { tags: kept, removed: tags.length - kept.length };
}

function files(count: number): string {
  return count === 1 ? "1 file" : `${count} files`;
}

/** One line for what a dry run found or an applied edit did. */
export function editSummary(result: BulkEditResult): string {
  const verb = result.dry_run ? "Would change" : "Changed";
  const head = `${verb} ${result.changed} of ${files(result.files)}.`;
  if (!result.missing) return head;
  const skipped =
    result.missing === 1
      ? "1 image has no .txt and is left alone."
      : `${result.missing} images have no .txt and are left alone.`;
  return `${head} ${skipped}`;
}

/** The question asked before an edit is written. */
export function editConfirmation(result: BulkEditResult, where: string): string {
  return `Rewrite ${files(result.changed)} in ${where}? This cannot be undone.`;
}

/** Put the server's answer for one file back into the list. */
export function withText(
  items: readonly DatasetItem[],
  rel: string,
  text: string,
): DatasetItem[] {
  return items.map((item) => (item.rel === rel ? { ...item, text } : item));
}

/** One tag of the dataset: its usual spelling and how often it comes up. */
export interface TagCount {
  key: string;
  tag: string;
  count: number;
}

export type TagSort = "most" | "least" | "az" | "za";

/** Every tag in the dataset once. Spellings dedupeKey calls equal count together. */
export function countTags(items: readonly DatasetItem[]): TagCount[] {
  const spellings = new Map<string, Map<string, number>>();
  for (const item of items) {
    for (const tag of splitTags(item.text)) {
      const key = dedupeKey(tag);
      const seen = spellings.get(key) ?? new Map<string, number>();
      seen.set(tag, (seen.get(tag) ?? 0) + 1);
      spellings.set(key, seen);
    }
  }
  return [...spellings].map(([key, seen]) => {
    let tag = key;
    let best = 0;
    let count = 0;
    for (const [spelling, times] of seen) {
      count += times;
      if (times > best) {
        best = times;
        tag = spelling;
      }
    }
    return { key, tag, count };
  });
}

/** The tags that hold every word of the query, in the order asked for. */
export function listTags(tags: readonly TagCount[], query: string, sort: TagSort): TagCount[] {
  const words = dedupeKey(query).split(/\s+/).filter(Boolean);
  const order = new Intl.Collator(undefined, { numeric: true });
  const byName = (a: TagCount, b: TagCount) => order.compare(a.key, b.key);
  return tags
    .filter((item) => words.every((word) => item.key.includes(word)))
    .sort((a, b) => {
      if (sort === "az") return byName(a, b);
      if (sort === "za") return byName(b, a);
      return (sort === "most" ? b.count - a.count : a.count - b.count) || byName(a, b);
    });
}
