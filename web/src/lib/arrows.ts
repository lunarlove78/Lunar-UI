/**
 * Left and right walk the gallery of whatever tab is in view.
 *
 * The decisions are all here and all pure: which way the key points, whose
 * gallery it moves, whether the keystroke belongs to something else on the
 * page, and where the selection lands. The listener in `app.tsx` only has to
 * read the DOM and do as it is told.
 */

import type { GenTab } from "./outputs";

/** +1 for the next image, -1 for the previous one, null for any other key. */
export function arrowDirection(key: string): -1 | 1 | null {
  if (key === "ArrowLeft") return -1;
  if (key === "ArrowRight") return 1;
  return null;
}

/**
 * The bucket the visible tab is showing, or null on a tab with no gallery.
 * PNG Info shows one read image and Settings shows none, so neither has a
 * selection to move.
 */
export function galleryTabOf(tab: string): GenTab | null {
  if (tab === "txt2img" || tab === "img2img" || tab === "inpaint" || tab === "extras") return tab;
  return null;
}

/** Where the keystroke happened, reduced to the three things that matter. */
export interface ArrowTarget {
  /** Lowercase tag name of the focused element. */
  tag: string;
  editable: boolean;
  /** Inside a source box, i.e. the mask canvas and its controls. */
  inSource: boolean;
}

/** Modifier state, so a browser or prompt shortcut is never stolen. */
export interface ArrowModifiers {
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  shiftKey?: boolean;
}

const TYPING = new Set(["input", "textarea", "select"]);

/**
 * Whether this keystroke belongs to something else: a box being typed in, a
 * select being walked, or the mask canvas, where left and right are the
 * source image's business and not the gallery's.
 */
export function arrowsBlocked(target: ArrowTarget, keys: ArrowModifiers = {}): boolean {
  if (keys.ctrlKey || keys.metaKey || keys.altKey || keys.shiftKey) return true;
  if (target.editable) return true;
  if (target.inSource) return true;
  return TYPING.has(target.tag);
}

/**
 * The next selected index, or null when there is nowhere to go: the ends do
 * not wrap, because a gallery that jumps from the last image back to the
 * first reads as a glitch rather than a move.
 */
export function nextSelection(current: number, count: number, direction: number): number | null {
  if (count < 2) return null;
  const from = Math.min(Math.max(0, current), count - 1);
  const next = from + (direction >= 0 ? 1 : -1);
  if (next < 0 || next >= count) return null;
  return next;
}

/** What the open lightbox does with a keystroke, or null if it wants none. */
export type LightboxAction = { kind: "step"; index: number } | { kind: "save" };

/**
 * The full size view takes the same two keys the strip behind it does, and
 * steps in step with it: what the arrows land on is what the gallery selects,
 * so closing the lightbox leaves the selection where the eye left it. `S`
 * keeps the picture on show. Both defer to anything being typed in.
 */
export function lightboxAction(
  key: string,
  current: number,
  count: number,
  target: ArrowTarget,
  keys: ArrowModifiers = {},
): LightboxAction | null {
  if (arrowsBlocked(target, keys)) return null;

  const direction = arrowDirection(key);
  if (direction !== null) {
    const next = nextSelection(current, count, direction);
    return next === null ? null : { kind: "step", index: next };
  }

  if (key.toLowerCase() === "s") return count > 0 ? { kind: "save" } : null;
  return null;
}
