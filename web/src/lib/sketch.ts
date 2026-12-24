/**
 * The Sketch tab's engine: a stack of layer canvases at the sheet's natural
 * size (a Background, and what is drawn over it), a per-stroke buffer over the
 * selected one, the smudge that drags colour along a stroke, and the undo
 * history that puts any of it back.
 *
 * It lives at module scope, like the inpaint mask, so leaving the tab does not
 * throw the drawing away. Nothing here is reactive.
 *
 * The maths is kept pure and above the canvas work: dab spacing, the hardness
 * falloff, how a stroke's alpha is capped and how the smudge mixes are all
 * plain functions, tested without a DOM. Everything below them is the same
 * dirty-rect history the mask uses, reusing its box helpers rather than
 * repeating them.
 */

import { padRect, trimHistory, unionRect, type Rect } from "./mask";
import { clamp01, hexToRgb, rgbToHex } from "./colour";

// ---------------------------------------------------------------------------
// the pure part
// ---------------------------------------------------------------------------

/** Dabs are laid this fraction of the brush width apart. */
export const SPACING_RATIO = 0.15;
/** Below a pixel there is nothing between two dabs but wasted work. */
export const MIN_SPACING = 0.75;

/** How far apart the dabs of a brush this wide are placed. */
export function dabSpacing(size: number): number {
  return Math.max(MIN_SPACING, size * SPACING_RATIO);
}

export interface Point {
  x: number;
  y: number;
}

// -- the brush size curve ---------------------------------------------------

/** The smallest brush, in image pixels. */
export const BRUSH_MIN = 1;
/** The largest brush, in image pixels. */
export const BRUSH_MAX = 256;
/** The size slider's own range: 0 to this, in whole steps. */
export const BRUSH_SLIDER_MAX = 2000;

/**
 * The size slider is not linear: a pixel of travel is a fixed *ratio* of the
 * brush, so the low end where the detail is gets as much of the track as the
 * high end. One end is BRUSH_MIN, the other BRUSH_MAX, and the two functions
 * below are inverses of each other across every whole size in between.
 */
export function brushSizeAt(slider: number): number {
  const t = clamp01(slider / BRUSH_SLIDER_MAX);
  return Math.round(BRUSH_MIN * (BRUSH_MAX / BRUSH_MIN) ** t);
}

/** Where a brush this wide sits on the slider. */
export function brushSliderAt(size: number): number {
  const px = Math.min(BRUSH_MAX, Math.max(BRUSH_MIN, size));
  const t = Math.log(px / BRUSH_MIN) / Math.log(BRUSH_MAX / BRUSH_MIN);
  return Math.round(clamp01(t) * BRUSH_SLIDER_MAX);
}

/**
 * A brush size nudged along the curve by `steps` slider units, never by less
 * than a pixel -- at the bottom of the curve a step of the slider is a
 * fraction of a pixel, and a key press that changes nothing is a dead key.
 */
export function nudgeBrush(size: number, steps: number): number {
  const from = Math.min(BRUSH_MAX, Math.max(BRUSH_MIN, Math.round(size)));
  const next = brushSizeAt(brushSliderAt(from) + steps);
  if (next !== from) return next;
  const by = steps >= 0 ? 1 : -1;
  return Math.min(BRUSH_MAX, Math.max(BRUSH_MIN, from + by));
}

// -- the bucket -------------------------------------------------------------

/** Just enough of an ImageData to flood fill, so the fill needs no DOM. */
export interface Pixels {
  data: Uint8ClampedArray | number[];
  width: number;
  height: number;
}

/**
 * Where a fill reached: one byte per pixel of the whole image (so the mask is
 * indexed `y * width + x`, like the pixels it came from) and the box those
 * bytes are inside, which is all anything downstream has to walk.
 */
export interface Fill {
  mask: Uint8Array;
  width: number;
  height: number;
  bounds: Rect;
}

/**
 * Every pixel's colour distance from one seed, measured once so that changing
 * the threshold afterwards costs only a flood over these bytes instead of
 * another pass over the image.
 *
 * The distance is the furthest of the four channels, alpha included, which is
 * the same match the bucket has always used.
 */
export interface FillField {
  distance: Uint8Array;
  width: number;
  height: number;
  /** The pixel the fill grows from, floored to the grid. */
  seed: Point;
}

/** The fill threshold slider's range, and where it starts. */
export const FILL_THRESHOLD_MAX = 100;
export const FILL_THRESHOLD_DEFAULT = 15;

/**
 * The threshold slider read as a colour distance. Squared, not linear: the
 * useful part of a bucket is the first few steps, where one shade of an
 * anti-aliased edge is in and the next is out. Zero is the seed colour only.
 */
export function fillTolerance(threshold: number): number {
  const t = clamp01(threshold / FILL_THRESHOLD_MAX);
  return Math.round(255 * t * t);
}

/** Measure every pixel against the one under the cursor. */
export function fillField(image: Pixels, x: number, y: number): FillField | null {
  const { width, height } = image;
  const seedX = Math.floor(x);
  const seedY = Math.floor(y);
  if (!(width > 0) || !(height > 0)) return null;
  if (seedX < 0 || seedY < 0 || seedX >= width || seedY >= height) return null;

  const px = image.data;
  const seed = (seedY * width + seedX) * 4;
  const r0 = px[seed];
  const g0 = px[seed + 1];
  const b0 = px[seed + 2];
  const a0 = px[seed + 3];

  const distance = new Uint8Array(width * height);
  for (let i = 0, at = 0; i < distance.length; i += 1, at += 4) {
    const dr = px[at] - r0;
    const dg = px[at + 1] - g0;
    const db = px[at + 2] - b0;
    const da = px[at + 3] - a0;
    const far = Math.max(
      dr < 0 ? -dr : dr,
      dg < 0 ? -dg : dg,
      db < 0 ? -db : db,
      da < 0 ? -da : da,
    );
    distance[i] = far;
  }
  return { distance, width, height, seed: { x: seedX, y: seedY } };
}

/**
 * A scanline flood over a measured field, 4-connected, taking every pixel no
 * further than `tolerance` from the seed that the seed can be reached from. It
 * reports where it got to; painting is someone else's job.
 */
export function fieldFlood(field: FillField, tolerance: number): Fill {
  const { distance, width, height } = field;
  const seedX = field.seed.x;
  const seedY = field.seed.y;
  const tol = Math.max(0, tolerance);

  const mask = new Uint8Array(width * height);
  const matches = (at: number): boolean => distance[at] <= tol;

  let minX = seedX;
  let maxX = seedX;
  let minY = seedY;
  let maxY = seedY;

  // A stack of scanline seeds, not of pixels: each run is walked out sideways
  // once and only its neighbours above and below are queued.
  const stack: number[] = [seedX, seedY];
  while (stack.length) {
    const py = stack.pop() as number;
    const sx = stack.pop() as number;
    const row = py * width;
    if (mask[row + sx] || !matches(row + sx)) continue;

    let left = sx;
    while (left > 0 && !mask[row + left - 1] && matches(row + left - 1)) left -= 1;
    let right = sx;
    while (right < width - 1 && !mask[row + right + 1] && matches(row + right + 1)) right += 1;

    for (let i = left; i <= right; i += 1) mask[row + i] = 1;
    if (left < minX) minX = left;
    if (right > maxX) maxX = right;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;

    for (const ny of [py - 1, py + 1]) {
      if (ny < 0 || ny >= height) continue;
      const above = ny * width;
      for (let i = left; i <= right; i += 1) {
        if (!mask[above + i] && matches(above + i)) stack.push(i, ny);
      }
    }
  }

  return {
    mask,
    width,
    height,
    bounds: { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 },
  };
}

/** Measure and flood in one go, for a fill that is not going to be adjusted. */
export function floodFill(image: Pixels, x: number, y: number, tolerance: number): Fill | null {
  const field = fillField(image, x, y);
  return field && fieldFlood(field, tolerance);
}

/**
 * Where the dabs of one pointer move land, and how much travel is left over.
 *
 * `carry` is the distance already walked since the last dab; feeding the
 * returned carry into the next segment is what keeps the spacing even across
 * a whole stroke instead of restarting at every pointer event.
 */
export function walkSegment(
  from: Point,
  to: Point,
  spacing: number,
  carry = 0,
): { points: Point[]; carry: number } {
  const step = Math.max(MIN_SPACING, spacing);
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const length = Math.hypot(dx, dy);
  if (!(length > 0)) return { points: [], carry };

  const points: Point[] = [];
  let next = step - Math.min(carry, step);
  while (next <= length) {
    points.push({ x: from.x + (dx * next) / length, y: from.y + (dy * next) / length });
    next += step;
  }
  return { points, carry: length - (next - step) };
}

/** The softest the hardness goes: below 0 the fall itself is pulled inward. */
export const HARDNESS_MIN = -1;
/** How much steeper the fall gets at HARDNESS_MIN than at 0. */
const SOFT_POWER = 3;

/**
 * The brush's alpha profile: flat out to `hardness` of the radius, then a
 * smooth fall to nothing at the rim. Hardness 1 is a hard disc, 0 is soft all
 * the way in. Below 0 the same fall is raised to a power, so the curve leaves
 * the centre at once and reaches the rim as a long gaussian-like tail with no
 * edge to see. The gradient stops and the smudge mask both read from here, so
 * the three tools share one edge.
 */
export function falloffAlpha(distance: number, radius: number, hardness: number): number {
  if (!(radius > 0)) return 0;
  const t = Math.abs(distance) / radius;
  if (t >= 1) return 0;
  const h = Math.min(1, Math.max(HARDNESS_MIN, hardness));
  const hard = Math.max(0, h);
  if (t <= hard && hard > 0) return 1;
  const edge = (t - hard) / (1 - hard);
  // smoothstep, so the rim has no visible ring where the ramp starts
  const fall = 1 - edge * edge * (3 - 2 * edge);
  return h < 0 ? fall ** (1 + SOFT_POWER * -h) : fall;
}

/**
 * The same profile as radial-gradient stops. Canvas interpolates linearly
 * between stops, so the curve is sampled rather than described; the long tail
 * of a brush softer than 0 gets more samples.
 */
export function gradientStops(hardness: number, steps = 8): { offset: number; alpha: number }[] {
  const hard = clamp01(hardness);
  if (hardness < 0) steps = Math.max(steps, 16);
  // a fully hard brush has no ramp at all: solid to the rim
  if (hard >= 1) {
    return [
      { offset: 0, alpha: 1 },
      { offset: 1, alpha: 1 },
    ];
  }
  const stops: { offset: number; alpha: number }[] = [{ offset: 0, alpha: 1 }];
  if (hard > 0) stops.push({ offset: hard, alpha: 1 });
  const count = Math.max(2, Math.round(steps));
  for (let i = 1; i <= count; i += 1) {
    const offset = hard + ((1 - hard) * i) / count;
    stops.push({ offset: Math.min(1, offset), alpha: falloffAlpha(offset, 1, hardness) });
  }
  return stops;
}

/** Two alphas laid over each other, the way source-over stacks them. */
export function overlayAlpha(under: number, over: number): number {
  const a = clamp01(under);
  const b = clamp01(over);
  return a + b * (1 - a);
}

/**
 * What the layer actually receives. Dabs pile up in the stroke buffer at full
 * strength and the buffer is composited once at the chosen opacity, so no
 * amount of overlap inside one stroke can pass that opacity.
 */
export function compositeAlpha(bufferAlpha: number, opacity: number): number {
  return clamp01(bufferAlpha) * clamp01(opacity);
}

/** One channel of the smudge: the held colour pressed into what is there. */
export function smudgeBlend(
  under: number,
  held: number,
  alpha: number,
  strength: number,
): number {
  return under + (held - under) * clamp01(alpha) * clamp01(strength);
}

/**
 * The held colour drifting toward what it is passing over. A high strength
 * holds the picked-up colour longer, which is what makes a smudge drag.
 */
export function smudgeCarry(
  held: number,
  under: number,
  strength: number,
  weight = 1,
): number {
  return held + (under - held) * (1 - clamp01(strength)) * clamp01(weight);
}

// -- the layer stack ---------------------------------------------------------

// -- the texture brush ------------------------------------------------------

/** Texture stamps sit further apart than dabs: each one carries a whole patch. */
export const TEXTURE_SPACING_RATIO = 0.25;

/** How far apart the stamps of a texture brush this wide are placed. */
export function textureSpacing(size: number): number {
  return Math.max(MIN_SPACING, size * TEXTURE_SPACING_RATIO);
}

/**
 * The tip's circle as an alpha per pixel of a `width` square, read at pixel
 * centres from the same falloff the brush uses, so hardness feathers it alike.
 */
export function tipMask(width: number, hardness: number): Float32Array {
  const side = Math.max(1, Math.round(width));
  const radius = side / 2;
  const mask = new Float32Array(side * side);
  for (let y = 0; y < side; y += 1) {
    const dy = y + 0.5 - radius;
    for (let x = 0; x < side; x += 1) {
      mask[y * side + x] = falloffAlpha(Math.hypot(x + 0.5 - radius, dy), radius, hardness);
    }
  }
  return mask;
}

/**
 * How much ink each pixel of a sampled patch lays down, 0 to 1: dark is ink,
 * light is bare, as a brush made from a picture works. The patch's own range
 * is stretched to the full 0 to 1, so a low-contrast texture still reads; a
 * flat patch, with no range to stretch, is solid ink.
 */
export function tipInk(data: ArrayLike<number>): Float32Array {
  const count = Math.floor(data.length / 4);
  const ink = new Float32Array(count);
  let low = Infinity;
  let high = -Infinity;
  for (let i = 0; i < count; i += 1) {
    const at = i * 4;
    const light = (0.2126 * data[at] + 0.7152 * data[at + 1] + 0.0722 * data[at + 2]) / 255;
    ink[i] = light;
    if (light < low) low = light;
    if (light > high) high = light;
  }
  const range = high - low;
  for (let i = 0; i < count; i += 1) {
    const strength = range < 1 / 255 ? 1 : (high - ink[i]) / range;
    ink[i] = strength * (data[i * 4 + 3] / 255);
  }
  return ink;
}

/**
 * A sampled patch made into a brush tip in one colour: every pixel is that
 * colour, its alpha the patch's ink times the hardness circle.
 */
export function tintTip(
  data: ArrayLike<number>,
  width: number,
  hardness: number,
  rgb: { r: number; g: number; b: number },
): Uint8ClampedArray {
  const mask = tipMask(width, hardness);
  const ink = tipInk(data);
  const out = new Uint8ClampedArray(mask.length * 4);
  for (let i = 0; i < mask.length; i += 1) {
    const at = i * 4;
    out[at] = rgb.r;
    out[at + 1] = rgb.g;
    out[at + 2] = rgb.b;
    out[at + 3] = Math.round(255 * ink[i] * mask[i]);
  }
  return out;
}

/** One RGBA pixel of a layer, 0 to 255, and the layer's own opacity. */
export interface LayerPixel {
  r: number;
  g: number;
  b: number;
  a: number;
  opacity: number;
}

/**
 * A stack of pixels flattened the way the display and the export flatten the
 * layers: bottom first, each laid on with source-over at its alpha times its
 * layer's opacity. `paper`, when given, is an opaque sheet under all of them.
 * Channels come back 0 to 255, alpha included.
 */
export function flattenPixel(
  stack: readonly LayerPixel[],
  paper?: { r: number; g: number; b: number },
): { r: number; g: number; b: number; a: number } {
  // premultiplied while stacking, so a faint layer weighs only what it covers
  let r = paper ? paper.r : 0;
  let g = paper ? paper.g : 0;
  let b = paper ? paper.b : 0;
  let a = paper ? 1 : 0;
  for (const one of stack) {
    const over = compositeAlpha(one.a / 255, one.opacity);
    r = one.r * over + r * (1 - over);
    g = one.g * over + g * (1 - over);
    b = one.b * over + b * (1 - over);
    a = overlayAlpha(a, over);
  }
  if (!(a > 0)) return { r: 0, g: 0, b: 0, a: 0 };
  return { r: r / a, g: g / a, b: b / a, a: a * 255 };
}

/**
 * Where a click lands on a picture shown with `object-fit: contain` in a box
 * of this size, in the picture's own pixels, or null in the letterbox.
 */
export function containedPoint(
  click: Point,
  box: { width: number; height: number },
  natural: { width: number; height: number },
): Point | null {
  if (!(box.width > 0 && box.height > 0 && natural.width > 0 && natural.height > 0)) return null;
  const scale = Math.min(box.width / natural.width, box.height / natural.height);
  const left = (box.width - natural.width * scale) / 2;
  const top = (box.height - natural.height * scale) / 2;
  const x = (click.x - left) / scale;
  const y = (click.y - top) / scale;
  if (x < 0 || y < 0 || x >= natural.width || y >= natural.height) return null;
  return { x, y };
}

/**
 * One layer of the drawing. The canvas type is a parameter only so the stack
 * logic below can be tested with plain objects in place of canvases.
 */
export interface Layer<C = HTMLCanvasElement> {
  id: number;
  name: string;
  /** 0 to 1, applied when the stack is flattened, never baked into pixels. */
  opacity: number;
  canvas: C;
}

/** The layers bottom first, and the id of the one the tools paint on. */
export interface LayerStack<C = HTMLCanvasElement> {
  layers: Layer<C>[];
  active: number;
}

// ---------------------------------------------------------------------------
// the history's budget
// ---------------------------------------------------------------------------

/** Steps kept, per direction. */
export const HISTORY_LIMIT = 24;
/** The ceiling on a direction's pixels, so a big drawing cannot eat the tab. */
export const HISTORY_BYTE_LIMIT = 64 * 1024 * 1024;
/** A little slack around a dab, so its soft rim is inside the saved box. */
const BRUSH_PAD = 2;

/**
 * One undoable step, which applied hands back the step that undoes it:
 *   pixels  -- what was in a box of one layer, and goes back there;
 *   opacity -- a layer's opacity before it was changed;
 *   insert  -- a removed layer, whole, and where it stood;
 *   remove  -- a layer that was added, to be taken out again;
 *   move    -- a layer's place in the stack before it was dragged elsewhere.
 * Every kind names its layer by id, so a patch always lands on the layer it
 * was cut from whatever has been added or removed around it since.
 */
export type Step<C = HTMLCanvasElement> =
  | { kind: "pixels"; layer: number; x: number; y: number; data: ImageData | null; bytes: number }
  | { kind: "opacity"; layer: number; opacity: number; bytes: number }
  | { kind: "insert"; entry: Layer<C>; index: number; bytes: number }
  | { kind: "remove"; layer: number; bytes: number }
  | { kind: "move"; layer: number; index: number; bytes: number };

/** Drop the oldest steps until the list fits both budgets. */
export function fitHistory<C>(steps: readonly Step<C>[]): Step<C>[] {
  return trimHistory(steps, HISTORY_LIMIT, HISTORY_BYTE_LIMIT);
}

/**
 * Apply one of the steps that change the stack rather than pixels, and return
 * its inverse, or null when it no longer fits the stack (and pixels, which are
 * the canvas's business). The bottom layer is the Background and is never
 * removed. `bytesOf` is what a layer held whole by the history costs.
 */
export function applyLayerStep<C>(
  stack: LayerStack<C>,
  step: Step<C>,
  bytesOf: (layer: Layer<C>) => number,
): Step<C> | null {
  if (step.kind === "opacity") {
    const layer = stack.layers.find((one) => one.id === step.layer);
    if (!layer) return null;
    const back: Step<C> = { kind: "opacity", layer: layer.id, opacity: layer.opacity, bytes: 0 };
    layer.opacity = clamp01(step.opacity);
    return back;
  }
  if (step.kind === "insert") {
    if (stack.layers.some((one) => one.id === step.entry.id)) return null;
    // never under the Background
    const index = Math.min(stack.layers.length, Math.max(1, step.index));
    stack.layers.splice(index, 0, step.entry);
    stack.active = step.entry.id;
    return { kind: "remove", layer: step.entry.id, bytes: 0 };
  }
  if (step.kind === "remove") {
    const index = stack.layers.findIndex((one) => one.id === step.layer);
    if (index <= 0) return null;
    const [entry] = stack.layers.splice(index, 1);
    // the selection falls to the layer that was under it
    if (stack.active === entry.id) stack.active = stack.layers[index - 1].id;
    return { kind: "insert", entry, index, bytes: bytesOf(entry) };
  }
  if (step.kind === "move") {
    const from = stack.layers.findIndex((one) => one.id === step.layer);
    // the Background neither moves nor makes way: nothing goes under it
    if (from <= 0) return null;
    const [entry] = stack.layers.splice(from, 1);
    const to = Math.min(stack.layers.length, Math.max(1, step.index));
    stack.layers.splice(to, 0, entry);
    return { kind: "move", layer: entry.id, index: from, bytes: 0 };
  }
  return null;
}

// ---------------------------------------------------------------------------
// the canvas, and what happens to it
// ---------------------------------------------------------------------------

export const DEFAULT_SIZE = 1024;
/** A new sheet is white: a sketch is ink on paper, not a hole. */
export const PAPER = "#ffffff";

/** Every layer, bottom first; the Background is always the first. */
const stack: LayerStack = { layers: [], active: 0 };
let nextId = 1;
/** The number the next added layer is named with. */
let nextName = 1;
let buffer: HTMLCanvasElement | null = null;
let snapshot: HTMLCanvasElement | null = null;
/** Where a fill that has not been committed yet is drawn for the preview. */
let ghost: HTMLCanvasElement | null = null;
let past: Step[] = [];
let future: Step[] = [];
let pending: { dirty: Rect | null; layer: number } | null = null;
/**
 * The layer whose opacity the newest step already holds the before-state of,
 * so one slider drag is one undo rather than one per input event.
 */
let sliding: number | null = null;

/** The layer the tools paint on. */
function current(): Layer | null {
  return stack.layers.find((one) => one.id === stack.active) ?? stack.layers[0] ?? null;
}

/** The canvas the tools paint on, which is also the sheet's size. */
export function sketchCanvas(): HTMLCanvasElement | null {
  return current()?.canvas ?? null;
}

export function sketchSize(): { width: number; height: number } | null {
  const canvas = sketchCanvas();
  return canvas ? { width: canvas.width, height: canvas.height } : null;
}

function context(canvas: HTMLCanvasElement): CanvasRenderingContext2D | null {
  return canvas.getContext("2d", { willReadFrequently: true });
}

/** The selected layer's context. */
export function sketchContext(): CanvasRenderingContext2D | null {
  const canvas = sketchCanvas();
  return canvas ? context(canvas) : null;
}

/** The layers, bottom first. Read-only: change them through the calls below. */
export function sketchLayers(): readonly Layer[] {
  return stack.layers;
}

export function activeLayerId(): number {
  return current()?.id ?? 0;
}

function forget(): void {
  past = [];
  future = [];
  pending = null;
  sliding = null;
}

function blankLayer(name: string, width: number, height: number): Layer {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const layer = { id: nextId, name, opacity: 1, canvas };
  nextId += 1;
  return layer;
}

/** Lay paper over a whole canvas: what the Background is when it is empty. */
function paper(canvas: HTMLCanvasElement): void {
  const ctx = context(canvas);
  if (!ctx) return;
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.fillStyle = PAPER;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

/**
 * A fresh sheet at this size: a white Background and an empty Layer 1 over
 * it, selected. The drawing and its history go with the old one.
 */
export function newSketch(width: number, height: number): void {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  forget();
  nextName = 1;
  const background = blankLayer("Background", w, h);
  paper(background.canvas);
  const first = blankLayer(`Layer ${nextName}`, w, h);
  nextName += 1;
  stack.layers = [background, first];
  stack.active = first.id;
}

/** Take a picture as the sheet's Background: the sheet becomes its size. */
export function loadSketchImage(image: HTMLImageElement): void {
  const width = image.naturalWidth || image.width;
  const height = image.naturalHeight || image.height;
  newSketch(width, height);
  const background = stack.layers[0];
  const ctx = background && context(background.canvas);
  if (!ctx) return;
  ctx.drawImage(image, 0, 0, background.canvas.width, background.canvas.height);
  forget();
}

// -- the layers -------------------------------------------------------------

/** A layer held whole by the history costs its full pixels. */
function layerBytes(layer: Layer): number {
  return layer.canvas.width * layer.canvas.height * 4;
}

export function selectLayer(id: number): void {
  if (!stack.layers.some((one) => one.id === id)) return;
  stack.active = id;
  sliding = null;
}

/** An empty layer just above the selected one, selected. Undoable. */
export function addLayer(): void {
  const size = sketchSize();
  if (!size) return;
  const layer = blankLayer(`Layer ${nextName}`, size.width, size.height);
  nextName += 1;
  const below = stack.layers.findIndex((one) => one.id === activeLayerId());
  const index = Math.max(0, below) + 1;
  applyLayerStep(stack, { kind: "insert", entry: layer, index, bytes: 0 }, layerBytes);
  record({ kind: "remove", layer: layer.id, bytes: 0 });
}

/** Take a layer out, the Background excepted. Undoable: it is kept whole. */
export function removeLayer(id: number): boolean {
  const back = applyLayerStep(stack, { kind: "remove", layer: id, bytes: 0 }, layerBytes);
  if (!back) return false;
  record(back);
  return true;
}

/**
 * Where a dragged layer lands in the stack (bottom first) when it is dropped
 * on the line above display row `slot`. The panel lists the stack top first,
 * so row 0 is the top layer and the line above the Background's row is the
 * lowest place a layer may go: just over the Background.
 */
export function dropStackIndex(from: number, slot: number, count: number): number {
  const shown = count - 1 - from;
  const clamped = Math.min(count - 1, Math.max(0, slot));
  const into = clamped - (shown < clamped ? 1 : 0);
  return Math.max(1, count - 1 - into);
}

/** Drag a layer to `index` in the stack (bottom first). Undoable. */
export function moveLayer(id: number, index: number): boolean {
  const back = applyLayerStep(stack, { kind: "move", layer: id, index, bytes: 0 }, layerBytes);
  if (!back) return false;
  // dropped where it already stood: nothing changed, nothing to undo
  if (back.kind === "move" && back.index === stack.layers.findIndex((one) => one.id === id)) {
    return false;
  }
  record(back);
  return true;
}

/** A layer's opacity, one undo step per run of changes to the same layer. */
export function setLayerOpacity(id: number, value: number): void {
  const layer = stack.layers.find((one) => one.id === id);
  if (!layer) return;
  const next = clamp01(value);
  if (next === layer.opacity) return;
  if (sliding !== id) {
    record({ kind: "opacity", layer: id, opacity: layer.opacity, bytes: 0 });
    sliding = id;
  }
  layer.opacity = next;
}

// -- the history ------------------------------------------------------------

function patchAt(ctx: CanvasRenderingContext2D, rect: Rect, layer: number): Step {
  const data = ctx.getImageData(rect.x, rect.y, rect.width, rect.height);
  return { kind: "pixels", layer, x: rect.x, y: rect.y, data, bytes: data.data.byteLength };
}

function record(step: Step): void {
  past = fitHistory([...past, step]);
  // a new mark is a new branch: what was undone is not coming back
  future = [];
  sliding = null;
}

/**
 * Take the before-state of a stroke, cropped to what it touches at the end.
 *
 * The copy is a canvas, not an ImageData: a GPU-side `drawImage` costs nothing
 * next to reading the whole layer back into JS on every pointer down, and only
 * the box the stroke actually dirtied is ever read out of it.
 */
export function beginStroke(): void {
  const layer = sketchCanvas();
  if (!layer) return;
  if (!snapshot) snapshot = document.createElement("canvas");
  if (snapshot.width !== layer.width || snapshot.height !== layer.height) {
    snapshot.width = layer.width;
    snapshot.height = layer.height;
  }
  const ctx = context(snapshot);
  if (!ctx) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "copy";
  ctx.drawImage(layer, 0, 0);
  ctx.globalCompositeOperation = "source-over";
  pending = { dirty: null, layer: activeLayerId() };
}

/** Grow the stroke's dirty box to take in a dab at this point. */
export function markStroke(x: number, y: number, radius: number): void {
  if (!pending) return;
  pending.dirty = unionRect(pending.dirty, {
    x: x - radius,
    y: y - radius,
    width: radius * 2,
    height: radius * 2,
  });
}

/** True between `beginStroke` and `endStroke`: a mark is in flight. */
export function strokeActive(): boolean {
  return pending !== null;
}

/** Grow the stroke's dirty box to take in a whole rectangle. */
export function markRect(rect: Rect): void {
  if (!pending) return;
  pending.dirty = unionRect(pending.dirty, rect);
}

/** Crop the stroke's before-state to what it touched and keep it as a step. */
export function endStroke(): void {
  const active = pending;
  pending = null;
  const layer = sketchCanvas();
  if (!active || !layer || !snapshot) return;
  const rect = active.dirty && padRect(active.dirty, BRUSH_PAD, layer.width, layer.height);
  if (!rect) return;
  const ctx = context(snapshot);
  if (!ctx) return;
  record(patchAt(ctx, rect, active.layer));
}

/**
 * Apply a step and hand back its inverse: pixels are swapped with what is on
 * their own layer now, anything else is the stack's.
 */
function swap(step: Step): Step | null {
  if (step.kind !== "pixels") return applyLayerStep(stack, step, layerBytes);
  const layer = stack.layers.find((one) => one.id === step.layer);
  const ctx = layer && context(layer.canvas);
  if (!ctx || !step.data) return null;
  const now = patchAt(ctx, { x: step.x, y: step.y, width: step.data.width, height: step.data.height }, step.layer);
  ctx.putImageData(step.data, step.x, step.y);
  return now;
}

/**
 * Move one step from one list to the other. A step that no longer fits (its
 * layer gone with no way back) is dropped rather than left to jam the list.
 */
function travel(from: Step[], to: Step[]): { from: Step[]; to: Step[]; moved: boolean } {
  const step = from[from.length - 1];
  if (!step) return { from, to, moved: false };
  sliding = null;
  const back = swap(step);
  if (!back) return { from: from.slice(0, -1), to, moved: false };
  return { from: from.slice(0, -1), to: fitHistory([...to, back]), moved: true };
}

export function undo(): boolean {
  const moved = travel(past, future);
  past = moved.from;
  future = moved.to;
  return moved.moved;
}

export function redo(): boolean {
  const moved = travel(future, past);
  future = moved.from;
  past = moved.to;
  return moved.moved;
}

export function undoDepth(): number {
  return past.length;
}

export function redoDepth(): number {
  return future.length;
}

/**
 * Empty the selected layer, and keep the wipe undoable: the Background goes
 * back to white paper, any other layer to nothing.
 */
export function clearSketch(): void {
  const layer = current();
  const ctx = layer && context(layer.canvas);
  if (!layer || !ctx) return;
  const { width, height } = layer.canvas;
  record(patchAt(ctx, { x: 0, y: 0, width, height }, layer.id));
  if (layer === stack.layers[0]) paper(layer.canvas);
  else ctx.clearRect(0, 0, width, height);
}

// -- the stroke buffer ------------------------------------------------------

/**
 * The canvas one stroke is built up in. Dabs go in at full strength, so the
 * overlap inside a stroke is settled here before opacity is applied once.
 */
export function strokeBuffer(): CanvasRenderingContext2D | null {
  const layer = sketchCanvas();
  if (!layer) return null;
  if (!buffer) buffer = document.createElement("canvas");
  if (buffer.width !== layer.width || buffer.height !== layer.height) {
    buffer.width = layer.width;
    buffer.height = layer.height;
  }
  const ctx = context(buffer);
  if (!ctx) return null;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "source-over";
  ctx.clearRect(0, 0, buffer.width, buffer.height);
  return ctx;
}

export function bufferCanvas(): HTMLCanvasElement | null {
  return buffer;
}

/** One dab of the brush, at full strength, into the stroke buffer. */
export function paintDab(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  size: number,
  hardness: number,
  colour: string,
): void {
  const radius = Math.max(0.5, size / 2);
  if (clamp01(hardness) >= 1) {
    ctx.fillStyle = colour;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
    return;
  }
  const gradient = ctx.createRadialGradient(x, y, 0, x, y, radius);
  for (const stop of gradientStops(hardness)) {
    gradient.addColorStop(stop.offset, tinted(colour, stop.alpha));
  }
  ctx.fillStyle = gradient;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
}

/**
 * A flood fill's mask laid into the stroke buffer as solid colour, so the
 * bucket lands through the same opacity and the same one undo step a stroke
 * does. Only the fill's own box is written.
 */
export function paintFill(ctx: CanvasRenderingContext2D, fill: Fill, colour: string): void {
  const rgb = hexToRgb(colour);
  if (!rgb) return;
  const { x, y, width, height } = fill.bounds;
  if (!(width > 0) || !(height > 0)) return;
  const patch = ctx.createImageData(width, height);
  for (let row = 0; row < height; row += 1) {
    const from = (y + row) * fill.width + x;
    const into = row * width * 4;
    for (let col = 0; col < width; col += 1) {
      if (!fill.mask[from + col]) continue;
      const at = into + col * 4;
      patch.data[at] = rgb.r;
      patch.data[at + 1] = rgb.g;
      patch.data[at + 2] = rgb.b;
      patch.data[at + 3] = 255;
    }
  }
  ctx.putImageData(patch, x, y);
}

/**
 * The same mask on a canvas of its own, which is what a fill waiting to be
 * committed is shown from. It is repainted only when the threshold moves, so
 * the per-frame cost of the preview is one `drawImage`.
 */
export function fillPreview(fill: Fill, colour: string): HTMLCanvasElement | null {
  const layer = sketchCanvas();
  if (!layer) return null;
  if (!ghost) ghost = document.createElement("canvas");
  if (ghost.width !== layer.width || ghost.height !== layer.height) {
    ghost.width = layer.width;
    ghost.height = layer.height;
  }
  const ctx = context(ghost);
  if (!ctx) return null;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "source-over";
  ctx.clearRect(0, 0, ghost.width, ghost.height);
  paintFill(ctx, fill, colour);
  return ghost;
}

/** `#rrggbb` at an alpha, as the eight-digit hex canvas understands. */
function tinted(colour: string, alpha: number): string {
  const byte = Math.round(clamp01(alpha) * 255)
    .toString(16)
    .padStart(2, "0");
  return `${colour}${byte}`;
}

/** Lay the finished stroke onto the selected layer, once, at the chosen opacity. */
export function commitStroke(opacity: number, erase: boolean): void {
  const layer = sketchCanvas();
  if (!layer || !buffer) return;
  const ctx = context(layer);
  if (!ctx) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = clamp01(opacity);
  ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
  ctx.drawImage(buffer, 0, 0);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "source-over";
}

// -- the smudge ------------------------------------------------------------

/** The colour the blend tool is carrying, as a square patch of RGBA floats. */
export interface Carry {
  size: number;
  data: Float32Array;
}

/** Read the patch under the brush as the colour the stroke starts carrying. */
export function sampleCarry(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  size: number,
): Carry {
  const width = Math.max(1, Math.round(size));
  const carry: Carry = { size: width, data: new Float32Array(width * width * 4) };
  const left = Math.round(x - width / 2);
  const top = Math.round(y - width / 2);
  const x0 = Math.max(0, left);
  const y0 = Math.max(0, top);
  const x1 = Math.min(ctx.canvas.width, left + width);
  const y1 = Math.min(ctx.canvas.height, top + width);
  if (x1 <= x0 || y1 <= y0) return carry;

  const image = ctx.getImageData(x0, y0, x1 - x0, y1 - y0);
  const span = x1 - x0;
  for (let py = y0; py < y1; py += 1) {
    for (let px = x0; px < x1; px += 1) {
      const into = ((py - top) * width + (px - left)) * 4;
      const from = ((py - y0) * span + (px - x0)) * 4;
      for (let c = 0; c < 4; c += 1) carry.data[into + c] = image.data[from + c];
    }
  }
  return carry;
}

/**
 * One step of the smudge: press the carried patch into the drawing under a
 * hardness-shaped mask, then let the patch drift toward what it just passed
 * over. Only the brush-sized box is read and written, so a large canvas costs
 * no more than a small one.
 */
export function smudgeAt(
  ctx: CanvasRenderingContext2D,
  carry: Carry,
  x: number,
  y: number,
  hardness: number,
  strength: number,
): void {
  const width = carry.size;
  const radius = width / 2;
  const left = Math.round(x - radius);
  const top = Math.round(y - radius);
  const x0 = Math.max(0, left);
  const y0 = Math.max(0, top);
  const x1 = Math.min(ctx.canvas.width, left + width);
  const y1 = Math.min(ctx.canvas.height, top + width);
  if (x1 <= x0 || y1 <= y0) return;

  const image = ctx.getImageData(x0, y0, x1 - x0, y1 - y0);
  const span = x1 - x0;
  for (let py = y0; py < y1; py += 1) {
    const dy = py - top + 0.5 - radius;
    for (let px = x0; px < x1; px += 1) {
      const dx = px - left + 0.5 - radius;
      const alpha = falloffAlpha(Math.hypot(dx, dy), radius, hardness);
      if (alpha <= 0) continue;
      const held = ((py - top) * width + (px - left)) * 4;
      const here = ((py - y0) * span + (px - x0)) * 4;
      for (let c = 0; c < 4; c += 1) {
        const under = image.data[here + c];
        const colour = carry.data[held + c];
        image.data[here + c] = smudgeBlend(under, colour, alpha, strength);
        carry.data[held + c] = smudgeCarry(colour, under, strength, alpha);
      }
    }
  }
  ctx.putImageData(image, x0, y0);
}

// -- the texture tip ---------------------------------------------------------

/** A patch of what you see, lifted as a texture brush's tip, before masking. */
export interface TextureTip {
  width: number;
  pixels: ImageData;
}

/**
 * Lift a `size` square of the sheet as you see it (every layer at its
 * opacity, over paper) centred on a point. Only that square is drawn and read,
 * so sampling a big sheet costs no more than a small one. What lies off the
 * sheet stays empty and the mask leaves it so.
 */
export function sampleTip(x: number, y: number, size: number): TextureTip | null {
  const sheet = sketchSize();
  if (!sheet) return null;
  const width = Math.max(2, Math.round(size));
  const left = Math.round(x - width / 2);
  const top = Math.round(y - width / 2);
  const patch = document.createElement("canvas");
  patch.width = width;
  patch.height = width;
  const ctx = patch.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  ctx.fillStyle = PAPER;
  ctx.fillRect(-left, -top, sheet.width, sheet.height);
  for (const layer of stack.layers) {
    ctx.globalAlpha = clamp01(layer.opacity);
    ctx.drawImage(layer.canvas, -left, -top);
  }
  ctx.globalAlpha = 1;
  return { width, pixels: ctx.getImageData(0, 0, width, width) };
}

/** The tip last built, kept until the tip, the hardness or the colour changes. */
let tipCache: { tip: TextureTip; hardness: number; colour: string; canvas: HTMLCanvasElement } | null =
  null;

/**
 * The tip in a colour with its circle cut at this hardness, on a canvas to
 * stamp from. Building it is a per-pixel pass, so it runs once per tip,
 * hardness and colour, never per stamp: every stamp after that is one
 * `drawImage`.
 */
export function tipCanvas(
  tip: TextureTip,
  hardness: number,
  colour: string,
): HTMLCanvasElement | null {
  if (
    tipCache &&
    tipCache.tip === tip &&
    tipCache.hardness === hardness &&
    tipCache.colour === colour
  ) {
    return tipCache.canvas;
  }
  const rgb = hexToRgb(colour);
  if (!rgb) return null;
  const canvas = document.createElement("canvas");
  canvas.width = tip.width;
  canvas.height = tip.width;
  const ctx = context(canvas);
  if (!ctx) return null;
  const tinted = ctx.createImageData(tip.width, tip.width);
  tinted.data.set(tintTip(tip.pixels.data, tip.width, hardness, rgb));
  ctx.putImageData(tinted, 0, 0);
  tipCache = { tip, hardness, colour, canvas };
  return canvas;
}

/**
 * One texture stamp, upright and centred on the point, at full strength into
 * the stroke buffer; the stroke's opacity is applied once when it is laid down.
 */
export function stampTexture(
  ctx: CanvasRenderingContext2D,
  tip: HTMLCanvasElement,
  x: number,
  y: number,
  size: number,
): void {
  const width = Math.max(1, size);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(tip, x - width / 2, y - width / 2, width, width);
}

// -- reading and writing the whole thing -----------------------------------

/**
 * The colour you see at a point, for the eyedropper: every layer at its
 * opacity, over the paper an erased hole shows. Null off the sheet.
 */
export function pickColour(x: number, y: number): string | null {
  const size = sketchSize();
  if (!size) return null;
  const px = Math.floor(x);
  const py = Math.floor(y);
  if (px < 0 || py < 0 || px >= size.width || py >= size.height) return null;
  const pixels: LayerPixel[] = [];
  for (const layer of stack.layers) {
    const ctx = context(layer.canvas);
    if (!ctx) continue;
    const { data } = ctx.getImageData(px, py, 1, 1);
    pixels.push({ r: data[0], g: data[1], b: data[2], a: data[3], opacity: layer.opacity });
  }
  const paperRgb = hexToRgb(PAPER) ?? { r: 255, g: 255, b: 255 };
  const seen = flattenPixel(pixels, paperRgb);
  return rgbToHex({ r: Math.round(seen.r), g: Math.round(seen.g), b: Math.round(seen.b) });
}

/**
 * Every layer at its opacity, flattened onto paper white on a canvas of its
 * own: what the display shows, minus anything still waiting to be committed.
 */
export function flattenSketch(): HTMLCanvasElement | null {
  const size = sketchSize();
  if (!size) return null;
  const out = document.createElement("canvas");
  out.width = size.width;
  out.height = size.height;
  const ctx = out.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  ctx.fillStyle = PAPER;
  ctx.fillRect(0, 0, out.width, out.height);
  for (const layer of stack.layers) {
    ctx.globalAlpha = clamp01(layer.opacity);
    ctx.drawImage(layer.canvas, 0, 0);
  }
  ctx.globalAlpha = 1;
  return out;
}

/**
 * The drawing as a PNG data URL, every layer flattened onto paper white.
 * Erased holes are part of the sheet, not a transparency to hand on to a
 * diffusion model.
 */
export function exportSketch(): string | null {
  return flattenSketch()?.toDataURL("image/png") ?? null;
}
