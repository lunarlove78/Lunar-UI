/**
 * The inpaint mask: one offscreen canvas at the source image's natural size,
 * plus its undo history.
 *
 * It lives at module scope rather than in a component so that leaving the
 * Inpaint sub-tab, or the img2img tab entirely, does not throw the painting
 * away. Nothing here is reactive: the canvas is drawn into directly, and the
 * component redraws its own display canvas when it changes it.
 */

import { hexToRgb } from "./colour";
import { readToken } from "./theme";

const UNDO_LIMIT = 24;
/** The whole history's ceiling, so a big picture cannot eat the tab's RAM. */
export const UNDO_BYTE_LIMIT = 64 * 1024 * 1024;
/** A little slack around the brush, so antialiased edges are inside the box. */
const BRUSH_PAD = 2;

/** A half-open box in canvas pixels. */
export type Rect = { x: number; y: number; width: number; height: number };

/**
 * One undoable step: the pixels that were there before, and where they go
 * back. `data` is null when there was nothing to restore (clearing an already
 * empty canvas), which still counts as a step so the step count is unchanged.
 */
type Step = { x: number; y: number; data: ImageData | null; bytes: number };

/** The union of two boxes. Either may be null, meaning "no box yet". */
export function unionRect(a: Rect | null, b: Rect | null): Rect | null {
  if (!a) return b;
  if (!b) return a;
  const x = Math.min(a.x, b.x);
  const y = Math.min(a.y, b.y);
  const right = Math.max(a.x + a.width, b.x + b.width);
  const bottom = Math.max(a.y + a.height, b.y + b.height);
  return { x, y, width: right - x, height: bottom - y };
}

/** Grow a box by `pad` on every side, then clip it to the canvas. */
export function padRect(rect: Rect, pad: number, width: number, height: number): Rect | null {
  const left = Math.max(0, Math.floor(rect.x - pad));
  const top = Math.max(0, Math.floor(rect.y - pad));
  const right = Math.min(width, Math.ceil(rect.x + rect.width + pad));
  const bottom = Math.min(height, Math.ceil(rect.y + rect.height + pad));
  if (right <= left || bottom <= top) return null;
  return { x: left, y: top, width: right - left, height: bottom - top };
}

/** The box around a brush dab at a point. */
export function dabRect(x: number, y: number, radius: number): Rect {
  return { x: x - radius, y: y - radius, width: radius * 2, height: radius * 2 };
}

/**
 * The whole-pixel box between two image-space corners, held inside a canvas of
 * this size. Null when the drag has no area at all: a press that did not move
 * fills nothing, and an undo step for it would be a dead press of Ctrl+Z.
 *
 * Pure: the box tool's maths, so it is tested without a canvas.
 */
export function normRect(
  a: { x: number; y: number },
  b: { x: number; y: number },
  size: { width: number; height: number },
): Rect | null {
  if (!(size.width > 0) || !(size.height > 0)) return null;
  const hold = (value: number, limit: number) => Math.max(0, Math.min(limit, value));
  const left = hold(Math.floor(Math.min(a.x, b.x)), size.width);
  const top = hold(Math.floor(Math.min(a.y, b.y)), size.height);
  const right = hold(Math.ceil(Math.max(a.x, b.x)), size.width);
  const bottom = hold(Math.ceil(Math.max(a.y, b.y)), size.height);
  if (right <= left || bottom <= top) return null;
  return { x: left, y: top, width: right - left, height: bottom - top };
}

/**
 * A flood fill's result, in the shape `lib/sketch.ts` reports one: a byte per
 * pixel of the whole image, indexed `y * width + x`, and the box those bytes
 * are inside. Written out structurally rather than imported, so the mask owes
 * the Sketch tab nothing.
 */
export interface MaskRegion {
  mask: Uint8Array;
  width: number;
  height: number;
  bounds: Rect;
}

/**
 * Lay a fill's covered pixels into one box's worth of RGBA, in place: the paint
 * colour at full alpha, or alpha nothing when erasing. `patch` is the region's
 * `bounds` read out of the mask, row-major, which is why the source index walks
 * the fill's own full-image stride.
 *
 * This is the pixel core of `fillRegion`, kept pure so it can be tested: a
 * flood fill cannot go through `destination-out`, because `putImageData`
 * ignores compositing and writes exactly what it is given.
 */
export function writeRegion(
  patch: Uint8ClampedArray,
  region: MaskRegion,
  colour: { r: number; g: number; b: number },
  erase: boolean,
): void {
  const { x, y, width, height } = region.bounds;
  if (!(width > 0) || !(height > 0)) return;
  for (let row = 0; row < height; row += 1) {
    const from = (y + row) * region.width + x;
    const into = row * width * 4;
    for (let col = 0; col < width; col += 1) {
      if (!region.mask[from + col]) continue;
      const at = into + col * 4;
      if (erase) {
        patch[at + 3] = 0;
        continue;
      }
      patch[at] = colour.r;
      patch[at + 1] = colour.g;
      patch[at + 2] = colour.b;
      patch[at + 3] = 255;
    }
  }
}

/**
 * Drop the oldest steps until the list fits both budgets. Returns a new list;
 * the input is left alone.
 */
export function trimHistory<T extends { bytes: number }>(
  steps: readonly T[],
  maxSteps: number,
  maxBytes: number,
): T[] {
  const kept = steps.slice(Math.max(0, steps.length - maxSteps));
  let total = kept.reduce((sum, step) => sum + step.bytes, 0);
  let start = 0;
  while (start < kept.length - 1 && total > maxBytes) {
    total -= kept[start].bytes;
    start += 1;
  }
  return kept.slice(start);
}

/** The box around every pixel with any alpha, or null when nothing is painted. */
export function alphaBounds(data: Uint8ClampedArray, width: number, height: number): Rect | null {
  let left = width;
  let top = height;
  let right = -1;
  let bottom = -1;
  for (let y = 0; y < height; y += 1) {
    const row = y * width * 4;
    for (let x = 0; x < width; x += 1) {
      if (data[row + x * 4 + 3] === 0) continue;
      if (x < left) left = x;
      if (x > right) right = x;
      if (y < top) top = y;
      bottom = y;
    }
  }
  if (right < 0) return null;
  return { x: left, y: top, width: right - left + 1, height: bottom - top + 1 };
}

/**
 * What "Only masked" will actually sample: the painted box grown by the padding,
 * then stretched to the shape the job is asking for, then held inside the
 * picture. The shorter side grows around the centre, the way A1111 expands a
 * crop region, and a box that would hang over an edge is slid back in before it
 * is clipped, so the padding is not silently lost on a mask near the border.
 *
 * Pure: no canvas, no signals. `bounds` is the painted box, or null when
 * nothing is painted, which has no region at all.
 */
export function paddedRegion(
  bounds: Rect | null,
  padding: number,
  image: { width: number; height: number },
  target: { width: number; height: number },
): Rect | null {
  if (!bounds) return null;
  if (!(image.width > 0) || !(image.height > 0)) return null;

  const pad = Number.isFinite(padding) ? Math.max(0, padding) : 0;
  let left = bounds.x - pad;
  let top = bounds.y - pad;
  let right = bounds.x + bounds.width + pad;
  let bottom = bounds.y + bounds.height + pad;

  let width = right - left;
  let height = bottom - top;
  const ratio =
    target.width > 0 && target.height > 0 ? target.width / target.height : width / height;

  if (ratio > 0 && Number.isFinite(ratio)) {
    const wantWidth = height * ratio;
    if (wantWidth > width) {
      const grow = (wantWidth - width) / 2;
      left -= grow;
      right += grow;
    } else {
      const wantHeight = width / ratio;
      const grow = (wantHeight - height) / 2;
      top -= grow;
      bottom += grow;
    }
    width = right - left;
    height = bottom - top;
  }

  // slide back inside the picture before clipping, so a box that fits keeps
  // the size the ratio asked for
  if (left < 0) {
    right -= left;
    left = 0;
  }
  if (top < 0) {
    bottom -= top;
    top = 0;
  }
  if (right > image.width) {
    left -= right - image.width;
    right = image.width;
  }
  if (bottom > image.height) {
    top -= bottom - image.height;
    bottom = image.height;
  }

  const x = Math.max(0, Math.floor(left));
  const y = Math.max(0, Math.floor(top));
  const x2 = Math.min(image.width, Math.ceil(right));
  const y2 = Math.min(image.height, Math.ceil(bottom));
  if (x2 <= x || y2 <= y) return null;
  return { x, y, width: x2 - x, height: y2 - y };
}

let canvas: HTMLCanvasElement | null = null;
let history: Step[] = [];
/** Held only while a stroke is in flight, then cropped away at pointer-up. */
let pending: { before: ImageData; dirty: Rect | null } | null = null;

/**
 * The painted colour. Export recolours it, so this is display only — which is
 * why it is a theme token read at paint time rather than a constant: the brush
 * follows whatever the user set, and the exported mask stays black and white.
 */
export function maskPaint(): string {
  return readToken("brush");
}
/** How strongly the mask shows over the picture. A tint, not a glow. */
export const MASK_ALPHA = 0.45;

/**
 * The canvas for an image of this size, creating or resizing as needed. A
 * size change means a different picture, so the painting and its history go.
 */
export function maskCanvas(width: number, height: number): HTMLCanvasElement {
  if (!canvas) canvas = document.createElement("canvas");
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    history = [];
    pending = null;
  }
  return canvas;
}

export function maskContext(width: number, height: number): CanvasRenderingContext2D | null {
  return maskCanvas(width, height).getContext("2d", { willReadFrequently: true });
}

/** The current canvas, if one exists. Never creates. */
export function currentMask(): HTMLCanvasElement | null {
  return canvas;
}

/**
 * The box around everything painted right now, or null when the mask is empty.
 * It reads the whole canvas, so it is called on a knob change and never while
 * a stroke is in flight.
 */
export function maskBounds(): Rect | null {
  if (!canvas || !canvas.width || !canvas.height) return null;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return alphaBounds(data, canvas.width, canvas.height);
}

function record(step: Step): void {
  history.push(step);
  history = trimHistory(history, UNDO_LIMIT, UNDO_BYTE_LIMIT);
}

function patch(ctx: CanvasRenderingContext2D, rect: Rect): Step {
  const data = ctx.getImageData(rect.x, rect.y, rect.width, rect.height);
  return { x: rect.x, y: rect.y, data, bytes: data.data.byteLength };
}

/**
 * Take the before-state of a stroke. The dirty box is not known yet, so this
 * keeps one full copy for the life of the stroke and `endStroke` crops it.
 */
export function beginStroke(): void {
  if (!canvas) return;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return;
  pending = { before: ctx.getImageData(0, 0, canvas.width, canvas.height), dirty: null };
}

/** Grow the stroke's dirty box to take in a brush dab at this point. */
export function markStroke(x: number, y: number, radius: number): void {
  if (!pending) return;
  pending.dirty = unionRect(pending.dirty, dabRect(x, y, radius));
}

/**
 * Grow the stroke's dirty box to take in a whole rectangle, so a tool that
 * covers an area in one go joins the same undo history the brush does.
 */
export function markRect(rect: Rect): void {
  if (!pending) return;
  pending.dirty = unionRect(pending.dirty, rect);
}

/** Crop the stroke's before-state to what it touched, and drop the full copy. */
export function endStroke(): void {
  const active = pending;
  pending = null;
  if (!active || !canvas) return;
  const rect = active.dirty && padRect(active.dirty, BRUSH_PAD, canvas.width, canvas.height);
  if (!rect) {
    record({ x: 0, y: 0, data: null, bytes: 0 });
    return;
  }
  const data = cropImageData(active.before, canvas.width, rect);
  record({ x: rect.x, y: rect.y, data, bytes: data.data.byteLength });
}

/** Copy a box out of a full-canvas snapshot, without touching the canvas. */
function cropImageData(source: ImageData, sourceWidth: number, rect: Rect): ImageData {
  const out = new ImageData(rect.width, rect.height);
  for (let y = 0; y < rect.height; y += 1) {
    const from = ((rect.y + y) * sourceWidth + rect.x) * 4;
    out.data.set(source.data.subarray(from, from + rect.width * 4), y * rect.width * 4);
  }
  return out;
}

/** Put the last step's pixels back. Returns false when there is nothing to undo. */
export function popUndo(): boolean {
  if (!canvas || !history.length) return false;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return false;
  const previous = history.pop();
  if (!previous) return false;
  if (previous.data) ctx.putImageData(previous.data, previous.x, previous.y);
  return true;
}

export function undoDepth(): number {
  return history.length;
}

/** Wipe the painting but keep the canvas, and keep the wipe undoable. */
export function clearMask(): void {
  if (!canvas) return;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return;
  // one step holding only the painted region, since the rest is already blank
  const full = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const bounds = alphaBounds(full.data, canvas.width, canvas.height);
  record(bounds ? patch(ctx, bounds) : { x: 0, y: 0, data: null, bytes: 0 });
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

/**
 * The paint colour as channels, for the writes that cannot go through a
 * fillStyle. A token that is not a plain hex falls back to white, which is what
 * the export turns the paint into anyway.
 */
function paintRgb(): { r: number; g: number; b: number } {
  return hexToRgb(maskPaint()) ?? { r: 255, g: 255, b: 255 };
}

/**
 * Fill (or clear) one axis-aligned box, as a single undo step. The caller has
 * already asked for the canvas at the picture's size, the way the brush does,
 * so a box drawn before any stroke still has somewhere to land. Returns false
 * when there was nothing to fill.
 */
export function fillRect(rect: Rect, erase: boolean): boolean {
  if (!canvas || !(rect.width > 0) || !(rect.height > 0)) return false;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return false;

  beginStroke();
  ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
  ctx.fillStyle = maskPaint();
  ctx.fillRect(rect.x, rect.y, rect.width, rect.height);
  ctx.globalCompositeOperation = "source-over";
  markRect(rect);
  endStroke();
  return true;
}

/**
 * Write a flood fill into the mask, as a single undo step. Only the fill's own
 * box is read back and put down again, and the paint is the brush's own colour
 * so `exportMask` cannot tell the three tools apart.
 */
export function fillRegion(region: MaskRegion, erase: boolean): boolean {
  if (!canvas) return false;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return false;
  // the fill is measured on the picture, so a fill from another picture, or one
  // measured before a resize, has no business being written here
  if (region.width !== canvas.width || region.height !== canvas.height) return false;
  const box = padRect(region.bounds, 0, canvas.width, canvas.height);
  if (!box || box.width !== region.bounds.width || box.height !== region.bounds.height) {
    return false;
  }

  beginStroke();
  const patch = ctx.getImageData(box.x, box.y, box.width, box.height);
  writeRegion(patch.data, region, paintRgb(), erase);
  ctx.putImageData(patch, box.x, box.y);
  markRect(box);
  endStroke();
  return true;
}

/** Drop everything: a new source image starts with no mask at all. */
export function resetMask(): void {
  canvas = null;
  history = [];
  pending = null;
}

/** True when nothing is painted, so the job should go as plain img2img. */
export function maskIsEmpty(): boolean {
  if (!canvas || !canvas.width || !canvas.height) return true;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return true;
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] !== 0) return false;
  }
  return true;
}

/**
 * The mask as the backend wants it: a PNG at natural size, white where the
 * paint is and black everywhere else. The recolour is done with compositing
 * so the display colour above is free to be whatever reads best.
 */
export function exportMask(): string | null {
  if (!canvas || maskIsEmpty()) return null;
  const out = document.createElement("canvas");
  out.width = canvas.width;
  out.height = canvas.height;
  const ctx = out.getContext("2d");
  if (!ctx) return null;

  ctx.drawImage(canvas, 0, 0);
  ctx.globalCompositeOperation = "source-in";
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.globalCompositeOperation = "destination-over";
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, out.width, out.height);
  return out.toDataURL("image/png");
}
