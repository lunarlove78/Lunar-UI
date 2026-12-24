/** Image Edit works in place on the images of the shared train folder. */
import { signal } from "@preact/signals";
import { api, type ImageOpsEntry, type ImageOpsListing } from "./api";
import { arrowsBlocked, type ArrowModifiers, type ArrowTarget } from "./arrows";
import type { CropRect } from "./cropbox";
import { selectRels } from "./datasetedit";
import { load, save } from "./persist";
import { recountTrainFolder } from "./trainfolder";

/** Keep surviving rels; copies replace the selection, including in the viewer. */
export function reconcileImages(previous: readonly ImageOpsEntry[], images: readonly ImageOpsEntry[],
  selected: ReadonlySet<string>, viewed: string | null, copies?: readonly string[]) {
  const exists = new Set(images.map((image) => image.rel));
  const chosen = new Set([...(copies ?? selected)].filter((rel) => exists.has(rel)));
  let view = viewed;
  if (view !== null) {
    const copy = copies?.find((rel) => exists.has(rel));
    if (copy) view = copy;
    else if (!exists.has(view)) {
      const at = Math.max(0, previous.findIndex((image) => image.rel === view));
      view = images[Math.min(at, images.length - 1)]?.rel ?? null;
    }
  }
  return { chosen, view };
}

export type ImageEditKey = "all" | "escape" | "delete" | "flip" | "duplicate" | "crop" | "undo";
/** Shortcuts belong only to a focused Image Edit surface, never a text field. */
export function imageEditKey(key: string, target: ArrowTarget, keys: ArrowModifiers = {}): ImageEditKey | null {
  if (arrowsBlocked(target)) return null;
  if ((keys.ctrlKey || keys.metaKey) && !keys.altKey && !keys.shiftKey && key.toLowerCase() === "a") return "all";
  if ((keys.ctrlKey || keys.metaKey) && !keys.altKey && !keys.shiftKey && key.toLowerCase() === "z") return "undo";
  if (arrowsBlocked(target, keys)) return null;
  if (key === "Escape") return "escape";
  if (key === "Delete") return "delete";
  return ({ f: "flip", d: "duplicate", c: "crop" } as const)[key.toLowerCase() as "f" | "d" | "c"] ?? null;
}

export const imageEditListing = signal<ImageOpsListing | null>(null);
export const imageEditChosen = signal<Set<string>>(new Set());
export const imageEditView = signal<string | null>(null);
export const imageEditCrop = signal<{ rel: string; duplicate: boolean; box: CropRect | null } | null>(null);
/** Clockwise; negative turns the other way. */
export const imageEditDegrees = signal(load("imageEditDegrees", 90));
export const imageEditBusy = signal(false);
export const imageEditError = signal("");

/** How wide a grid tile is, in pixels. */
export const TILE_MIN = 80;
export const TILE_MAX = 512;
export function tileSize(value: unknown): number {
  const size = typeof value === "number" && Number.isFinite(value) ? Math.round(value) : 110;
  return Math.min(TILE_MAX, Math.max(TILE_MIN, size));
}
export const imageEditTile = signal(tileSize(load<unknown>("imageEditTile", 110)));
export function setImageEditTile(size: number): void {
  imageEditTile.value = tileSize(size);
  save("imageEditTile", imageEditTile.value);
}

let anchor: string | null = null;
let opening = 0;

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function acceptListing(next: ImageOpsListing, copies?: readonly string[], reset = false): void {
  const kept = reconcileImages(imageEditListing.value?.images ?? [], next.images,
    reset ? new Set() : imageEditChosen.value, reset ? null : imageEditView.value, copies);
  imageEditListing.value = next;
  imageEditChosen.value = kept.chosen;
  imageEditView.value = kept.view;
  if (reset || !next.images.some((image) => image.rel === anchor)) anchor = null;
}

/** Read the folder. Null closes it. A newer call wins over one still reading. */
export async function openImageFolder(dir: string | null): Promise<void> {
  // An edit under way lists the folder itself when it is done.
  if (dir !== null && imageEditBusy.value && imageEditListing.value?.dir === dir) return;
  const id = ++opening;
  if (dir === null) {
    imageEditListing.value = null;
    imageEditChosen.value = new Set();
    imageEditView.value = null;
    imageEditCrop.value = null;
    imageEditError.value = "";
    anchor = null;
    return;
  }
  try {
    const next = await api.imageOpsList({ dir });
    if (id !== opening) return;
    const moved = imageEditListing.value?.dir !== next.dir;
    if (moved) imageEditCrop.value = null;
    acceptListing(next, undefined, moved);
    imageEditError.value = "";
  } catch (error) {
    if (id !== opening) return;
    if (imageEditListing.value?.dir !== dir) await openImageFolder(null);
    imageEditError.value = errorText(error);
  }
}

export function pickImageEdit(rel: string, ctrl = false, shift = false): void {
  if (imageEditBusy.value) return;
  imageEditChosen.value = selectRels(imageEditListing.value?.images.map((image) => image.rel) ?? [],
    imageEditChosen.value, rel, anchor, ctrl, shift);
  if (!shift) anchor = rel;
}

export function imageEditTargets(): string[] {
  if (imageEditView.value) return [imageEditView.value];
  return imageEditListing.value?.images.filter((image) => imageEditChosen.value.has(image.rel)).map((image) => image.rel) ?? [];
}

export function beginImageCrop(duplicate = false): void {
  if (imageEditBusy.value) return;
  const rels = imageEditTargets();
  if (rels.length !== 1) return;
  if (imageEditCrop.value) {
    if (imageEditCrop.value.duplicate === duplicate) void applyImageCrop();
    return;
  }
  imageEditView.value = rels[0];
  imageEditCrop.value = { rel: rels[0], duplicate, box: null };
}

/** What the grid shows once *gone* are deleted. Nothing has to be read again. */
export function withoutImages(listing: ImageOpsListing, gone: readonly string[], undo: string): ImageOpsListing {
  const rels = new Set(gone);
  return { ...listing, images: listing.images.filter((image) => !rels.has(image.rel)), undo };
}

/**
 * Run one edit. A delete says itself what is left; anything else, and any
 * edit that failed part way, is followed by reading the folder again.
 */
async function mutate(write: (dir: string) => Promise<{ copies?: string[]; listing?: ImageOpsListing }>): Promise<void> {
  const found = imageEditListing.value;
  if (!found || imageEditBusy.value) return;
  opening++; // a read already under way would show the images as they were
  const id = opening;
  imageEditBusy.value = true;
  imageEditError.value = "";
  let done: { copies?: string[]; listing?: ImageOpsListing } = {};
  try {
    done = await write(found.dir);
  } catch (error) {
    imageEditError.value = errorText(error);
  } finally {
    try {
      const next = done.listing ?? await api.imageOpsList({ dir: found.dir });
      // The folder box may have moved on to another folder meanwhile.
      if (id === opening) acceptListing(next, done.copies);
    } catch (error) {
      imageEditError.value = [imageEditError.value, `Rescan: ${errorText(error)}`].filter(Boolean).join("; ");
    }
    imageEditBusy.value = false;
    void recountTrainFolder();
  }
}

export async function applyImageCrop(): Promise<void> {
  const crop = imageEditCrop.value;
  if (!crop?.box || imageEditBusy.value) return;
  await mutate(async (dir) => {
    const result = await api.imageOpsCrop({ dir, rel: crop.rel, box: crop.box!, duplicate: crop.duplicate });
    imageEditCrop.value = null;
    return crop.duplicate ? { copies: [result.rel] } : {};
  });
}

export async function runImageEdit(action: "flip" | "flipv" | "rotate" | "duplicate" | "delete", duplicate = false): Promise<void> {
  if (imageEditCrop.value || imageEditBusy.value) return;
  const rels = imageEditTargets();
  if (!rels?.length) return;
  await mutate(async (dir) => {
    if (action === "delete") {
      const { undo } = await api.imageOpsDelete({ dir, rels });
      const now = imageEditListing.value;
      return now?.dir === dir ? { listing: withoutImages(now, rels, undo) } : {};
    }
    if (action === "duplicate") return { copies: (await api.imageOpsDuplicate({ dir, rels })).rels };
    if (action === "rotate") { await api.imageOpsRotate({ dir, rels, degrees: imageEditDegrees.value }); return {}; }
    const result = await api.imageOpsFlip({ dir, rels, duplicate, vertical: action === "flipv" });
    return duplicate ? { copies: result.rels } : {};
  });
}

export function setImageEditDegrees(degrees: number): void {
  imageEditDegrees.value = degrees;
  save("imageEditDegrees", degrees);
}

/** Takes back the last action; the images it put back become the selection. */
export async function undoImageEdit(): Promise<void> {
  if (imageEditCrop.value || imageEditBusy.value || !imageEditListing.value?.undo) return;
  await mutate(async (dir) => {
    const result = await api.imageOpsUndo({ dir });
    return result.rels.length ? { copies: result.rels } : {};
  });
}
