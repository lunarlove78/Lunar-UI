/**
 * What the shared folder box points at: the numbered folders inside it, by the
 * rule Train uses. Image Edit, Resize and Tag all read the folder from here,
 * so a half-typed path never reaches any of them.
 */
import { signal } from "@preact/signals";
import { api } from "./api";
import { datasetFolder } from "./datasetfolder";
import type { TaggerScanResult } from "./tagger";

/** Null while the box is empty or names a folder that cannot be used. */
export const trainFolder = signal<TaggerScanResult | null>(null);
export const trainFolderError = signal("");
export const trainFolderBusy = signal(false);
/** Goes up when the tabs should read the folder again. */
export const trainFolderRevision = signal(0);

let request = 0;

/** Look at the folder in the box, then have the open tab read it. */
export async function checkTrainFolder(): Promise<void> {
  const id = ++request;
  const input_dir = datasetFolder.value.trim();
  if (!input_dir) {
    trainFolder.value = null;
    trainFolderError.value = "";
    trainFolderBusy.value = false;
    return;
  }
  trainFolderBusy.value = true;
  try {
    const found = await api.taggerScan({ input_dir });
    if (id !== request) return;
    trainFolder.value = found;
    trainFolderError.value = "";
    trainFolderRevision.value += 1;
  } catch (error) {
    if (id !== request) return;
    trainFolder.value = null;
    trainFolderError.value = error instanceof Error ? error.message : String(error);
  } finally {
    if (id === request) trainFolderBusy.value = false;
  }
}

/** Only the counts under the box, after an edit the open tab already shows. */
export async function recountTrainFolder(): Promise<void> {
  const now = trainFolder.value;
  if (!now || trainFolderBusy.value) return;
  const id = request;
  let next: TaggerScanResult;
  try {
    next = await api.taggerScan({ input_dir: now.input_dir });
  } catch {
    // Every image deleted. The folder stays open, so that can be undone.
    next = { ...now, count: 0, with_txt: 0, folders: [], notes: [] };
  }
  if (id === request) trainFolder.value = next;
}

/** "2 folders, 140 images" */
export function folderSummary(found: Pick<TaggerScanResult, "count" | "folders">): string {
  const folders = found.folders.length;
  return `${folders} ${folders === 1 ? "folder" : "folders"}, ${found.count} ${found.count === 1 ? "image" : "images"}`;
}

/** The part of a rel path that is its folder. */
export function folderOf(rel: string): string {
  const at = rel.indexOf("/");
  return at < 0 ? "" : rel.slice(0, at);
}

/** Runs of images in one folder, in listing order, for the grid's headings. */
export function byFolder<T extends { rel: string }>(items: readonly T[]): { folder: string; items: T[] }[] {
  const groups: { folder: string; items: T[] }[] = [];
  for (const item of items) {
    const folder = folderOf(item.rel);
    const last = groups[groups.length - 1];
    if (last && last.folder === folder) last.items.push(item);
    else groups.push({ folder, items: [item] });
  }
  return groups;
}
