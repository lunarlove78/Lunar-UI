/**
 * The Sketch tab: a sheet of layers to draw on, a row of actions and a strip
 * of tools over it, and the layers (and a reference image, when there is one)
 * floating over it.
 *
 * The drawing, its history and the tool settings all live at module scope (see
 * `lib/sketch.ts`), so leaving the tab and coming back finds the sheet where
 * you left it. A reload starts clean: nothing here is persisted.
 *
 * What is on screen is a display canvas redrawn from the layers, the stroke in
 * flight and the current view. Screen-to-image maths is the inpaint canvas's
 * (`lib/maskview.ts`); the brush, the smudge and the undo history are the
 * engine's; this file is the pointer, the keys and the strip.
 */

import { signal } from "@preact/signals";
import { useEffect, useId, useLayoutEffect, useRef, useState } from "preact/hooks";
import { GROUPS, sizeLabel, type Size as PresetSize } from "../lib/respresets";
import {
  BRUSH_MAX,
  BRUSH_MIN,
  BRUSH_SLIDER_MAX,
  DEFAULT_SIZE,
  FILL_THRESHOLD_DEFAULT,
  FILL_THRESHOLD_MAX,
  HARDNESS_MIN,
  PAPER,
  activeLayerId,
  addLayer,
  beginStroke,
  brushSizeAt,
  brushSliderAt,
  bufferCanvas,
  clearSketch,
  commitStroke,
  containedPoint,
  dabSpacing,
  dropStackIndex,
  endStroke,
  exportSketch,
  fieldFlood,
  fillField,
  fillPreview,
  fillTolerance,
  flattenSketch,
  loadSketchImage,
  markRect,
  moveLayer,
  markStroke,
  newSketch,
  nudgeBrush,
  paintDab,
  paintFill,
  pickColour,
  redo,
  redoDepth,
  removeLayer,
  sampleCarry,
  sampleTip,
  selectLayer,
  setLayerOpacity,
  sketchCanvas,
  sketchContext,
  sketchLayers,
  smudgeAt,
  stampTexture,
  strokeActive,
  strokeBuffer,
  textureSpacing,
  tipCanvas,
  undo,
  undoDepth,
  walkSegment,
  type Carry,
  type Fill,
  type FillField,
  type TextureTip,
} from "../lib/sketch";
import {
  HOME_VIEW,
  clampView,
  insideImage,
  originOf,
  panBy,
  scaleOf,
  screenToImage,
  zoomAbout,
  type Point,
  type Size,
  type View,
} from "../lib/maskview";
import { rgbToHex } from "../lib/colour";
import { withoutSeeds } from "../lib/infotext";
import { api, isMissing } from "../lib/api";
import { savedLabel } from "../lib/outputs";
import type { SendPayload } from "../lib/send";
import { flashLabel, reportError, saveFlash, say, tab } from "../lib/store";
import { IconButton, Slider } from "./controls";
import { ColourSwatch } from "./colourpick";
import { Bin, Check, Cross, Frames, Plus } from "./icons";
import { SendButton } from "./sendmenu";

type Tool = "brush" | "eraser" | "blend" | "texture" | "fill" | "pick";

const TOOLS: { id: Tool; label: string; key: string }[] = [
  { id: "brush", label: "Brush", key: "B" },
  { id: "eraser", label: "Eraser", key: "E" },
  { id: "blend", label: "Blend", key: "R" },
  { id: "texture", label: "Texture", key: "T" },
  { id: "fill", label: "Fill", key: "G" },
  { id: "pick", label: "Pick", key: "I" },
];

/** Two rows of eight in the picker. */
const RECENT_LIMIT = 16;
/** How far `[` and `]` travel along the size curve, in slider steps. */
const BRUSH_KEY_STEP = 80;
/** Slider steps per pixel of a Shift-drag, so one sweep covers the range. */
const RESIZE_GAIN = 8;
/** Threshold per pixel of a fill drag: a 400px sweep is the whole range. */
const FILL_DRAG_GAIN = 0.25;

/* Module scope: the tools describe how you are drawing, not what a component
   is, and the sheet outlives every mount of this tab. */
const tool = signal<Tool>("brush");
const brush = signal(16);
const opacity = signal(1);
const hardness = signal(0.75);
const strength = signal(0.6);
const colour = signal("#1f1c2b");
const recents = signal<string[]>([]);
const view = signal<View>({ ...HOME_VIEW });
/** How far a bucket spreads from the colour it was clicked on, 0 to 100. */
const fillThreshold = signal(FILL_THRESHOLD_DEFAULT);
/** Bumped whenever the sheet changes outside a stroke, to force a redraw. */
const stamp = signal(0);
/** True while a bucket fill is on screen and not yet written, for its button. */
const fillWaiting = signal(false);
/** The tab over the whole screen, toggled with Tab. */
const full = signal(false);
/** The texture brush's tip, lifted from the sheet. Nothing until one is sampled. */
const textureTip = signal<TextureTip | null>(null);
/** The next click on the sheet samples a tip, for when there is no Alt key. */
const sampleNext = signal(false);

function touched(): void {
  stamp.value = stamp.peek() + 1;
}

/** Called when a colour lands on the sheet, never when one is only chosen. */
function remember(hex: string): void {
  const kept = [hex, ...recents.peek().filter((one) => one !== hex)];
  recents.value = kept.slice(0, RECENT_LIMIT);
}

// -- the fill waiting to be committed --------------------------------------
/**
 * A bucket click does not write to the drawing. It measures the sheet once
 * against the colour under the cursor and keeps that measurement here, so the
 * threshold can be moved as often as you like for the cost of one flood over
 * the distances. What you see until you commit is a preview over the sheet.
 */
interface Waiting {
  field: FillField;
  fill: Fill;
  preview: HTMLCanvasElement | null;
}

let waiting: Waiting | null = null;
/** Ask the sheet for a frame. The sheet sets this while it is mounted. */
let repaint: () => void = () => {};

/** Re-run the flood at the current threshold and repaint the preview. */
function refill(): void {
  if (!waiting) return;
  waiting.fill = fieldFlood(waiting.field, fillTolerance(fillThreshold.peek()));
  waiting.preview = fillPreview(waiting.fill, colour.peek());
  repaint();
}

function setFillThreshold(value: number): void {
  const next = Math.min(FILL_THRESHOLD_MAX, Math.max(0, Math.round(value)));
  if (next === fillThreshold.peek()) return;
  fillThreshold.value = next;
  refill();
}

/** Measure the sheet from this point and show the fill it would make. */
function startFill(x: number, y: number): boolean {
  // measured on what you see, every layer at once, so lines on the Background
  // still hold a fill laid on an empty layer above them
  const seen = flattenSketch();
  const ctx = seen?.getContext("2d", { willReadFrequently: true });
  if (!seen || !ctx) return false;
  const pixels = ctx.getImageData(0, 0, seen.width, seen.height);
  const field = fillField(pixels, x, y);
  if (!field) return false;
  const fill = fieldFlood(field, fillTolerance(fillThreshold.peek()));
  waiting = { field, fill, preview: fillPreview(fill, colour.peek()) };
  fillWaiting.value = true;
  repaint();
  return true;
}

/** Write the waiting fill onto the drawing as one undo step. */
function commitFill(): boolean {
  const ready = waiting;
  waiting = null;
  if (!ready) return false;
  fillWaiting.value = false;
  beginStroke();
  const buffer = strokeBuffer();
  if (!buffer) {
    endStroke();
    return false;
  }
  paintFill(buffer, ready.fill, colour.peek());
  commitStroke(opacity.peek(), false);
  markRect(ready.fill.bounds);
  endStroke();
  remember(colour.peek());
  touched();
  return true;
}

/** Drop the waiting fill. Nothing was written, so there is nothing to undo. */
function cancelFill(): boolean {
  if (!waiting) return false;
  waiting = null;
  fillWaiting.value = false;
  touched();
  return true;
}

function pickTool(next: Tool): void {
  if (next !== tool.peek()) commitFill();
  tool.value = next;
}

function stepBrush(direction: 1 | -1): void {
  brush.value = nudgeBrush(brush.peek(), BRUSH_KEY_STEP * direction);
}

function setBrush(size: number): void {
  brush.value = Math.min(BRUSH_MAX, Math.max(BRUSH_MIN, Math.round(size)));
}

/**
 * Input types that hold no text: a range, a checkbox or the colour well is
 * focused by the click that operated it and then keeps that focus, so treating
 * every `<input>` as a text box is what used to swallow Ctrl+Z after a slider
 * drag. Only something you can actually type into may take the key.
 */
const NOT_TEXT = new Set([
  "range",
  "checkbox",
  "radio",
  "button",
  "submit",
  "reset",
  "color",
  "file",
  "image",
  "hidden",
]);

/** True only when there is text being typed, which is all undo may yield to. */
function editing(): boolean {
  const focused = document.activeElement as HTMLElement | null;
  if (!focused) return false;
  if (focused.isContentEditable) return true;
  const tag = focused.tagName.toLowerCase();
  if (tag === "textarea") return true;
  if (tag !== "input") return false;
  const kind = ((focused as HTMLInputElement).type || "text").toLowerCase();
  return !NOT_TEXT.has(kind);
}

/**
 * True when a bare letter belongs to the focused control rather than to the
 * tab: text, and also a `<select>`, which types to jump between its options.
 */
function typing(): boolean {
  if (editing()) return true;
  return document.activeElement?.tagName.toLowerCase() === "select";
}

// ---------------------------------------------------------------------------
// the sheet
// ---------------------------------------------------------------------------
interface Stroke {
  id: number;
  last: Point;
  carry: number;
  /** The per-stroke buffer, for the two tools that paint through one. */
  buffer: CanvasRenderingContext2D | null;
  /** The colour the blend tool is dragging along. */
  held: Carry | null;
  /** The texture brush's tip, tinted and masked for this stroke. */
  tip?: HTMLCanvasElement;
}

function Sheet() {
  const box = useRef<HTMLDivElement>(null);
  const display = useRef<HTMLCanvasElement>(null);
  const ring = useRef<HTMLDivElement>(null);

  const stroke = useRef<Stroke | null>(null);
  const drag = useRef<{ id: number; last: Point } | null>(null);
  const sizing = useRef<{ id: number; fromX: number; slider: number; anchor: Point } | null>(null);
  /** A fill's threshold being dragged: the button is still down after a click. */
  const nudging = useRef<{ id: number; fromX: number; base: number } | null>(null);
  const spacing = useRef(false);
  /** Whether the pointer is over the sheet, and whether the picker is showing. */
  const hovering = useRef(false);
  const eyeing = useRef(false);
  const redraw = useRef<() => void>(() => {});
  const frame = useRef(0);
  /**
   * Screen-sized scratch for the selected layer while something is in flight
   * on it, so an eraser stroke cuts that layer and not the ones under it.
   */
  const stage = useRef<HTMLCanvasElement | null>(null);
  /**
   * The box's place on screen, measured when it can move rather than on every
   * pointer event: a `getBoundingClientRect` per move is a forced layout in the
   * middle of a stroke.
   */
  const place = useRef({ left: 0, top: 0, width: 1, height: 1 });
  /**
   * A pan in flight. The view signal is only written when the drag ends, so
   * dragging does not re-render the tab once per mouse move.
   */
  const panned = useRef<View | null>(null);

  // read so the sheet is redrawn when anything about it changes
  const mark = stamp.value;
  const current = view.value;
  const which = tool.value;
  const sheet = sketchCanvas();
  const size: Size = { width: sheet?.width ?? 1, height: sheet?.height ?? 1 };

  const measure = () => {
    const rect = box.current?.getBoundingClientRect();
    if (!rect) return;
    place.current = {
      left: rect.left,
      top: rect.top,
      width: Math.max(1, Math.round(rect.width)),
      height: Math.max(1, Math.round(rect.height)),
    };
  };

  const boxSize = (): Size => ({ width: place.current.width, height: place.current.height });

  const at = (event: { clientX: number; clientY: number }): Point => ({
    x: event.clientX - place.current.left,
    y: event.clientY - place.current.top,
  });

  /** The view as it is being shown, which during a pan is not the signal yet. */
  const viewNow = (): View => panned.current ?? view.peek();

  const draw = () => {
    const canvas = display.current;
    const paper = sketchCanvas();
    if (!canvas || !paper) return;
    const shell = boxSize();
    const dpr = window.devicePixelRatio || 1;

    const backingW = Math.round(shell.width * dpr);
    const backingH = Math.round(shell.height * dpr);
    if (canvas.width !== backingW || canvas.height !== backingH) {
      canvas.width = backingW;
      canvas.height = backingH;
    }
    canvas.style.width = `${shell.width}px`;
    canvas.style.height = `${shell.height}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const at1 = { width: paper.width, height: paper.height };
    const shot = viewNow();
    const scale = scaleOf(at1, shell, shot);
    const origin = originOf(at1, shell, shot);
    const w = at1.width * scale;
    const h = at1.height * scale;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
    ctx.clearRect(0, 0, shell.width, shell.height);
    ctx.imageSmoothingEnabled = scale < 1;

    // the stroke in flight, and a fill waiting on Enter: both belong to the
    // selected layer, so they are shown at its place in the stack
    const wet = stroke.current?.buffer ? bufferCanvas() : null;
    const ready = waiting?.preview ?? null;
    const selected = activeLayerId();

    for (const layer of sketchLayers()) {
      if (layer.id !== selected || (!wet && !ready)) {
        ctx.globalAlpha = layer.opacity;
        ctx.drawImage(layer.canvas, origin.x, origin.y, w, h);
        continue;
      }
      if (!stage.current) stage.current = document.createElement("canvas");
      const work = stage.current;
      if (work.width !== backingW || work.height !== backingH) {
        work.width = backingW;
        work.height = backingH;
      }
      const wctx = work.getContext("2d");
      if (!wctx) continue;
      wctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      wctx.globalAlpha = 1;
      wctx.globalCompositeOperation = "source-over";
      wctx.clearRect(0, 0, shell.width, shell.height);
      wctx.imageSmoothingEnabled = scale < 1;
      wctx.drawImage(layer.canvas, origin.x, origin.y, w, h);
      // shown exactly as it will land
      if (wet) {
        wctx.globalAlpha = opacity.peek();
        wctx.globalCompositeOperation = tool.peek() === "eraser" ? "destination-out" : "source-over";
        wctx.drawImage(wet, origin.x, origin.y, w, h);
      }
      if (ready) {
        wctx.globalAlpha = opacity.peek();
        wctx.globalCompositeOperation = "source-over";
        wctx.drawImage(ready, origin.x, origin.y, w, h);
      }
      ctx.globalAlpha = layer.opacity;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(work, 0, 0);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    ctx.globalAlpha = 1;

    // The paper goes in last, underneath: an erased hole is paper, not a dark
    // window onto the page behind it, and that is what a saved PNG holds too.
    ctx.globalCompositeOperation = "destination-over";
    ctx.fillStyle = PAPER;
    ctx.fillRect(origin.x, origin.y, w, h);
    ctx.globalCompositeOperation = "source-over";
  };
  redraw.current = draw;

  /**
   * One redraw per frame, whatever asked for it. A stroke can produce several
   * pointer events between two frames and every one of them used to clear and
   * repaint the whole display canvas; now they all land on the same frame.
   */
  const schedule = () => {
    if (frame.current) return;
    frame.current = requestAnimationFrame(() => {
      frame.current = 0;
      redraw.current();
    });
  };

  // Deps, not every render: the sheet is only repainted when something that is
  // on it has changed. Everything mid-stroke goes through `schedule` instead.
  useLayoutEffect(() => {
    measure();
    draw();
  }, [mark, current, which, size.width, size.height]);

  // the pending fill lives outside this component, so it asks for frames here
  useEffect(() => {
    repaint = schedule;
    return () => {
      repaint = () => {};
    };
  }, []);

  useEffect(
    () => () => {
      if (frame.current) cancelAnimationFrame(frame.current);
      frame.current = 0;
    },
    [],
  );

  // the sheet is the width of the page, so the backing store follows the box
  useEffect(() => {
    const element = box.current;
    if (!element) return;
    const again = () => {
      measure();
      schedule();
    };
    window.addEventListener("resize", again);
    window.addEventListener("scroll", again, true);
    if (typeof ResizeObserver === "undefined") {
      return () => {
        window.removeEventListener("resize", again);
        window.removeEventListener("scroll", again, true);
      };
    }
    const observer = new ResizeObserver(() => {
      measure();
      view.value = clampView(size, boxSize(), view.peek(), true);
      schedule();
    });
    observer.observe(element);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", again);
      window.removeEventListener("scroll", again, true);
    };
  }, [size.width, size.height]);

  // Space is the pan modifier, the way it is on the inpaint canvas
  useEffect(() => {
    const down = (event: KeyboardEvent) => {
      if (event.code !== "Space" || event.repeat || typing()) return;
      spacing.current = true;
      event.preventDefault();
      box.current?.setAttribute("data-pan", "true");
    };
    const up = (event: KeyboardEvent) => {
      if (event.code !== "Space") return;
      spacing.current = false;
      box.current?.removeAttribute("data-pan");
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      spacing.current = false;
    };
  }, []);

  const moveRing = (point: Point, width = brush.peek()) => {
    const element = ring.current;
    if (!element) return;
    const diameter = Math.max(4, width * scaleOf(size, boxSize(), viewNow()));
    element.style.width = `${diameter}px`;
    element.style.height = `${diameter}px`;
    element.style.transform = `translate(${point.x - diameter / 2}px, ${point.y - diameter / 2}px)`;
  };

  /** The ring is the brush's footprint, so anything that is not the brush hides it. */
  const syncRing = () => {
    const element = ring.current;
    if (!element) return;
    const hide = !hovering.current || eyeing.current || tool.peek() === "pick";
    element.style.opacity = hide ? "0" : "1";
  };

  /** Held Ctrl, Cmd or Alt is the eyedropper, and says so with the cursor. */
  const setEye = (on: boolean) => {
    const next = on && !sizing.current;
    if (next === eyeing.current) return;
    eyeing.current = next;
    if (next) box.current?.setAttribute("data-eye", "true");
    else box.current?.removeAttribute("data-eye");
    syncRing();
  };

  useEffect(() => {
    // with the texture brush Alt samples a tip rather than a colour
    const key = (event: KeyboardEvent) =>
      setEye(event.ctrlKey || event.metaKey || (event.altKey && tool.peek() !== "texture"));
    const off = () => setEye(false);
    window.addEventListener("keydown", key);
    window.addEventListener("keyup", key);
    window.addEventListener("blur", off);
    return () => {
      window.removeEventListener("keydown", key);
      window.removeEventListener("keyup", key);
      window.removeEventListener("blur", off);
      off();
    };
  }, []);

  const take = (spot: Point) => {
    const hex = pickColour(spot.x, spot.y);
    if (!hex) return;
    colour.value = hex;
  };

  const onPointerDown = (event: PointerEvent) => {
    const canvas = display.current;
    const paper = sketchCanvas();
    if (!canvas || !paper) return;
    const point = at(event);

    if (event.button === 1 || spacing.current) {
      drag.current = { id: event.pointerId, last: { x: event.clientX, y: event.clientY } };
      canvas.setPointerCapture(event.pointerId);
      event.preventDefault();
      return;
    }
    if (event.button !== 0) return;

    // Shift and drag sizes the brush: the ring stays where it was pressed and
    // grows, so the size is judged against the drawing rather than a number.
    if (event.shiftKey) {
      sizing.current = {
        id: event.pointerId,
        fromX: event.clientX,
        slider: brushSliderAt(brush.peek()),
        anchor: point,
      };
      moveRing(point);
      canvas.setPointerCapture(event.pointerId);
      event.preventDefault();
      return;
    }

    const spot = screenToImage(point, size, boxSize(), viewNow());
    if (!insideImage(spot, size)) return;
    event.preventDefault();

    // The texture brush takes its tip from what you see: Alt and click, or the
    // Sample toggle for a pen with no keyboard. Until it has one, it paints
    // nothing.
    if (tool.value === "texture" && !event.ctrlKey && !event.metaKey) {
      if (event.altKey || sampleNext.value) {
        const tip = sampleTip(spot.x, spot.y, brush.value);
        if (tip) textureTip.value = tip;
        sampleNext.value = false;
        return;
      }
      if (!textureTip.value) return;
    }

    // Alt or Ctrl is the eyedropper wherever you are, as is the Pick tool
    if (tool.value === "pick" || event.altKey || event.ctrlKey || event.metaKey) {
      take(spot);
      return;
    }

    // The bucket is a two-step tool: the click puts a fill on screen, the
    // threshold can then be dragged, and Enter is what writes it down. A click
    // somewhere else settles the one that was waiting first.
    if (tool.value === "fill") {
      commitFill();
      if (startFill(spot.x, spot.y)) {
        nudging.current = { id: event.pointerId, fromX: event.clientX, base: fillThreshold.peek() };
        canvas.setPointerCapture(event.pointerId);
      }
      return;
    }

    const ctx = sketchContext();
    if (!ctx) return;
    const width = brush.value;
    beginStroke();

    if (tool.value === "blend") {
      const held = sampleCarry(ctx, spot.x, spot.y, width);
      stroke.current = { id: event.pointerId, last: spot, carry: 0, buffer: null, held };
      smudgeAt(ctx, held, spot.x, spot.y, hardness.value, strength.value);
    } else if (tool.value === "texture") {
      const buffer = strokeBuffer();
      const sampled = textureTip.value;
      const tip = sampled && tipCanvas(sampled, hardness.value, colour.value);
      if (!buffer || !tip) {
        endStroke();
        return;
      }
      stampTexture(buffer, tip, spot.x, spot.y, width);
      stroke.current = { id: event.pointerId, last: spot, carry: 0, buffer, held: null, tip };
    } else {
      const buffer = strokeBuffer();
      if (!buffer) return;
      paintDab(buffer, spot.x, spot.y, width, hardness.value, colour.value);
      stroke.current = { id: event.pointerId, last: spot, carry: 0, buffer, held: null };
    }
    markStroke(spot.x, spot.y, width / 2);
    canvas.setPointerCapture(event.pointerId);
    schedule();
  };

  /** One pointer sample of a stroke in flight, dabbed but not drawn. */
  const extend = (active: Stroke, sample: { clientX: number; clientY: number }) => {
    const spot = screenToImage(at(sample), size, boxSize(), viewNow());
    const width = brush.peek();
    const step = active.tip ? textureSpacing(width) : dabSpacing(width);
    const walk = walkSegment(active.last, spot, step, active.carry);
    active.carry = walk.carry;
    active.last = spot;
    if (!walk.points.length) return;

    if (active.buffer && active.tip) {
      for (const point of walk.points) {
        stampTexture(active.buffer, active.tip, point.x, point.y, width);
        markStroke(point.x, point.y, width / 2);
      }
    } else if (active.buffer) {
      for (const dab of walk.points) {
        paintDab(active.buffer, dab.x, dab.y, width, hardness.peek(), colour.peek());
        markStroke(dab.x, dab.y, width / 2);
      }
    } else if (active.held) {
      const ctx = sketchContext();
      if (ctx) {
        for (const dab of walk.points) {
          smudgeAt(ctx, active.held, dab.x, dab.y, hardness.peek(), strength.peek());
          markStroke(dab.x, dab.y, active.held.size / 2);
        }
      }
    }
  };

  const onPointerMove = (event: PointerEvent) => {
    const point = at(event);

    // sizing first: it owns the ring, which stays at the press point
    const resizing = sizing.current;
    if (resizing?.id === event.pointerId) {
      const step = resizing.slider + (event.clientX - resizing.fromX) * RESIZE_GAIN;
      brush.value = brushSizeAt(Math.min(BRUSH_SLIDER_MAX, Math.max(0, step)));
      moveRing(resizing.anchor);
      return;
    }

    // a held click after a bucket click widens the fill as it goes right
    const tuning = nudging.current;
    if (tuning?.id === event.pointerId) {
      moveRing(point);
      setFillThreshold(tuning.base + (event.clientX - tuning.fromX) * FILL_DRAG_GAIN);
      return;
    }

    moveRing(point);

    if (drag.current?.id === event.pointerId) {
      const delta = {
        x: event.clientX - drag.current.last.x,
        y: event.clientY - drag.current.last.y,
      };
      drag.current.last = { x: event.clientX, y: event.clientY };
      panned.current = panBy(delta, size, boxSize(), viewNow(), true);
      schedule();
      return;
    }

    const active = stroke.current;
    if (!active || active.id !== event.pointerId) return;
    // Every sample the browser held back since the last frame, so a fast
    // stroke is the line the pointer took rather than the corners it hit.
    const samples = event.getCoalescedEvents?.() ?? [];
    if (samples.length) for (const sample of samples) extend(active, sample);
    else extend(active, event);
    schedule();
  };

  const onPointerUp = (event: PointerEvent) => {
    const active = stroke.current;
    if (active?.id === event.pointerId) {
      stroke.current = null;
      if (active.buffer) {
        commitStroke(opacity.peek(), tool.peek() === "eraser");
        if (tool.peek() === "brush" || tool.peek() === "texture") remember(colour.peek());
      }
      endStroke();
      touched();
    }
    if (sizing.current?.id === event.pointerId) sizing.current = null;
    // the fill stays waiting: only the dragging of its threshold ends here
    if (nudging.current?.id === event.pointerId) nudging.current = null;
    if (drag.current?.id === event.pointerId) {
      drag.current = null;
      // the pan lands on the signal once, at the end
      const settled = panned.current;
      panned.current = null;
      if (settled) view.value = settled;
    }
    const canvas = display.current;
    if (canvas?.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
  };

  return (
    <div
      class="skbox"
      ref={box}
      data-pick={which === "pick"}
      onPointerEnter={() => {
        hovering.current = true;
        syncRing();
      }}
      onPointerLeave={() => {
        hovering.current = false;
        syncRing();
      }}
      onDragOver={(event) => {
        event.preventDefault();
        if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
      }}
      onDrop={(event) => {
        event.preventDefault();
        const file = event.dataTransfer?.files?.[0];
        if (file && file.type.startsWith("image/")) openFile(file);
      }}
    >
      <canvas
        ref={display}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onContextMenu={(event) => event.preventDefault()}
        onWheel={(event) => {
          event.preventDefault();
          // always the zoom: the threshold has its slider and the drag
          const factor = Math.exp(-event.deltaY * 0.0015);
          view.value = zoomAbout(at(event), factor, size, boxSize(), viewNow(), true);
        }}
      />
      <div class="brushring" ref={ring} />
      <span class="srcmeta mono">
        {size.width}&times;{size.height}
        {current.zoom > 1.001 ? ` · ${current.zoom.toFixed(1)}x` : ""}
      </span>
      {fillWaiting.value ? (
        /* page furniture over the sheet, never part of it: nothing exported
           reads the DOM */
        <button
          type="button"
          class="btn skconfirm"
          title="Write the fill onto the layer (Enter)"
          onClick={() => commitFill()}
        >
          <Check />
          Apply fill
        </button>
      ) : null}
    </div>
  );
}

// ---------------------------------------------------------------------------
// the size list, borrowed from the one the width and height boxes use
// ---------------------------------------------------------------------------
function NewSizes({ onPick }: { onPick: (size: PresetSize) => void }) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    if (!open) return;
    const away = (event: MouseEvent) => {
      if (!box.current?.contains(event.target as Node)) setOpen(false);
    };
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("mousedown", away);
      document.removeEventListener("keydown", key);
    };
  }, [open]);

  const sheet = sketchCanvas();

  return (
    <span class="respick" ref={box}>
      <IconButton
        label="A new sheet at a picked size"
        pressed={open}
        onClick={() => setOpen(!open)}
      >
        <Frames />
      </IconButton>
      {open ? (
        <div class="lorapick respanel">
          {GROUPS.map((group) => (
            <div class="resgroup" key={group.label}>
              <span class="reshead">{group.label}</span>
              <div class="resrow">
                {group.sizes.map((one) => (
                  <button
                    key={sizeLabel(one)}
                    type="button"
                    title={`A new ${group.label.toLowerCase()} sheet, ${sizeLabel(one)}`}
                    aria-pressed={!!sheet && sheet.width === one.w && sheet.height === one.h}
                    onClick={() => {
                      onPick(one);
                      setOpen(false);
                    }}
                  >
                    {sizeLabel(one)}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      ) : null}
    </span>
  );
}

// ---------------------------------------------------------------------------
// the strip
// ---------------------------------------------------------------------------
function download(url: string, name = "sketch.png"): void {
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.rel = "noopener";
  document.body.appendChild(link);
  link.click();
  link.remove();
}

/**
 * The generation settings of the picture this sheet started from, when it had
 * any. They are not the sheet's, so they are never shown here: they wait for
 * the sheet to be sent on, and go with it.
 */
let carried: Record<string, unknown> | null = null;

/**
 * The sheet as it stands, described for the Send menu.
 *
 * The settings the sheet started from go with it, minus the seeds: what you
 * drew is not the picture that seed made.
 */
function sendPayload(): SendPayload {
  return {
    image: async () => {
      const url = exportSketch();
      if (!url) throw new Error("there is no sheet to send");
      return { dataUrl: url, name: "sketch.png" };
    },
    params: carried ? async () => withoutSeeds(carried ?? {}) : undefined,
    source: "sketch",
  };
}

/** One key, so the Save button is the control that reports what it did. */
const SAVE_KEY = "sketch:save";

/**
 * Keep the sheet the way every other tab keeps a picture: the server writes it
 * into outputs under the house naming and copies it to the saved folder, so
 * Save here means what Save means on a generated image.
 *
 * The old client-side download is the fallback and nothing more: a build whose
 * server has no route for this still gets its file, and is told that is what
 * happened rather than being left wondering where the picture went.
 */
async function saveSheet(): Promise<void> {
  const url = exportSketch();
  if (!url) return;
  try {
    const result = await api.saveUpload(url, undefined, "sketch");
    if (isMissing(result)) {
      download(url);
      say("warn", "this build cannot save uploads, so the sheet was downloaded instead");
      return;
    }
    flashLabel(SAVE_KEY, savedLabel(result.saved, result.already, false));
  } catch (error) {
    download(url);
    const why = error instanceof Error ? error.message : String(error);
    say("warn", `the sheet could not be saved (${why}), so it was downloaded instead`);
  }
}

/** The bits of the File System Access API that Save as uses, where it exists. */
type SavePicker = (options: {
  suggestedName: string;
  types: { description: string; accept: Record<string, string[]> }[];
}) => Promise<{
  createWritable: () => Promise<{ write: (data: Blob) => Promise<void>; close: () => Promise<void> }>;
}>;

/** `sketch-20261103-142530.png`: sorts by when, and never collides in a session. */
function sheetName(when = new Date()): string {
  const two = (n: number) => String(n).padStart(2, "0");
  const day = `${when.getFullYear()}${two(when.getMonth() + 1)}${two(when.getDate())}`;
  const time = `${two(when.getHours())}${two(when.getMinutes())}${two(when.getSeconds())}`;
  return `sketch-${day}-${time}.png`;
}

/**
 * The flattened sheet to a place you pick. The browser's save dialog where
 * there is one; elsewhere an ordinary download, which asks where if the
 * browser is set to.
 */
async function saveSheetAs(): Promise<void> {
  const flat = flattenSketch();
  if (!flat) return;
  const name = sheetName();
  const picker = (window as unknown as { showSaveFilePicker?: SavePicker }).showSaveFilePicker;
  if (!picker) {
    download(flat.toDataURL("image/png"), name);
    return;
  }
  try {
    // asked for first, while the click still counts as the user's
    const handle = await picker({
      suggestedName: name,
      types: [{ description: "PNG image", accept: { "image/png": [".png"] } }],
    });
    const blob = await new Promise<Blob | null>((done) => flat.toBlob(done, "image/png"));
    if (!blob) throw new Error("the sheet could not be encoded");
    const file = await handle.createWritable();
    await file.write(blob);
    await file.close();
  } catch (error) {
    // closing the dialog is an answer, not a failure
    if (error instanceof DOMException && error.name === "AbortError") return;
    reportError(error);
  }
}

/**
 * Take a picture as the sheet. The sheet becomes the image's own size, the undo
 * history goes with the old one, and the view returns home -- whatever came in
 * is what you are now drawing on. One path for every way an image arrives here.
 */
function adoptImage(src: string, what: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      cancelFill();
      carried = null;
      loadSketchImage(image);
      view.value = { ...HOME_VIEW };
      touched();
      resolve();
    };
    image.onerror = () => reject(new Error(`${what} could not be read as an image`));
    image.src = src;
  });
}

/**
 * Take an image over to the Sketch tab and draw on it. The sheet is replaced,
 * the same as opening a file here, so there is nothing of the old drawing left
 * to undo back to.
 */
export async function sendToSketch(
  dataUrl: string,
  name?: string,
  params?: Record<string, unknown> | null,
): Promise<void> {
  await adoptImage(dataUrl, name ?? "that image");
  carried = params && Object.keys(params).length ? params : null;
  tab.value = "sketch";
}

function openFile(file: File | null): void {
  if (!file) return;
  const url = URL.createObjectURL(file);
  void adoptImage(url, "that file")
    .catch(reportError)
    .finally(() => URL.revokeObjectURL(url));
}

// -- the reference image ------------------------------------------------------
/**
 * A picture floating over the sheet to take colours from. It is only ever looked at:
 * never saved, sent or laid into a layer. Module scope, like the sheet, so it
 * is still there when you come back to the tab; a reload drops it.
 */
interface Reference {
  url: string;
  name: string;
  /** Its pixels at full size, read by the eyedropper. */
  pixels: HTMLCanvasElement;
}

const reference = signal<Reference | null>(null);

function dropReference(): void {
  const old = reference.peek();
  if (old) URL.revokeObjectURL(old.url);
  reference.value = null;
}

function openReference(file: File | null): void {
  if (!file) return;
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.onload = () => {
    const pixels = document.createElement("canvas");
    pixels.width = image.naturalWidth || image.width;
    pixels.height = image.naturalHeight || image.height;
    pixels.getContext("2d", { willReadFrequently: true })?.drawImage(image, 0, 0);
    dropReference();
    reference.value = { url, name: file.name, pixels };
  };
  image.onerror = () => {
    URL.revokeObjectURL(url);
    reportError(new Error(`${file.name} could not be read as an image`));
  };
  image.src = url;
}

function ReferencePanel({ shown }: { shown: Reference }) {
  /** The Pick tool, or Alt, Ctrl or Cmd held, lifts the colour under the click. */
  const onPointerDown = (event: PointerEvent) => {
    if (event.button !== 0) return;
    if (tool.peek() !== "pick" && !event.altKey && !event.ctrlKey && !event.metaKey) return;
    event.preventDefault();
    const img = event.currentTarget as HTMLImageElement;
    const rect = img.getBoundingClientRect();
    const spot = containedPoint(
      { x: event.clientX - rect.left, y: event.clientY - rect.top },
      { width: rect.width, height: rect.height },
      shown.pixels,
    );
    const ctx = shown.pixels.getContext("2d", { willReadFrequently: true });
    if (!spot || !ctx) return;
    const { data } = ctx.getImageData(Math.floor(spot.x), Math.floor(spot.y), 1, 1);
    if (data[3] === 0) return;
    const hex = rgbToHex({ r: data[0], g: data[1], b: data[2] });
    colour.value = hex;
  };

  return (
    <section class="skpane skref" aria-label="Reference image">
      <div class="skhead">
        <span class="label" title={shown.name}>
          Reference
        </span>
        <IconButton label="Remove the reference image" onClick={dropReference}>
          <Cross />
        </IconButton>
      </div>
      <img
        src={shown.url}
        alt={shown.name}
        draggable={false}
        data-pick={tool.value === "pick"}
        title="Pick a colour here with the Pick tool, or Alt and click"
        onPointerDown={onPointerDown}
      />
    </section>
  );
}

// -- the layers ---------------------------------------------------------------
/** A press must travel this far before a layer row is being dragged, not clicked. */
const LAYER_DRAG_SLOP = 4;

/** The stack, top first the way it is seen, and the selected layer's opacity. */
function LayersPanel() {
  // read so the list follows every add, remove, undo and redo
  void stamp.value;
  const layers = sketchLayers();
  const selected = activeLayerId();
  const chosen = layers.find((one) => one.id === selected) ?? null;
  const background = layers[0]?.id;
  const list = useRef<HTMLDivElement>(null);
  /** The row being dragged, and the line above which it would land. */
  const [lifted, setLifted] = useState<{ id: number; slot: number } | null>(null);
  const press = useRef<{ id: number; pointer: number; y: number; live: boolean } | null>(null);
  /** A drag ends in a click on the same row, which must not select it. */
  const dragged = useRef(false);

  const rows = () => Array.from(list.current?.querySelectorAll<HTMLElement>(".sklayer") ?? []);

  /** The line above the first row whose middle is below the pointer. */
  const slotAt = (clientY: number): number => {
    const all = rows();
    const found = all.findIndex((row) => {
      const box = row.getBoundingClientRect();
      return clientY < box.top + box.height / 2;
    });
    return Math.min(all.length - 1, found < 0 ? all.length : found);
  };

  const onRowMove = (event: PointerEvent) => {
    const held = press.current;
    if (!held || held.pointer !== event.pointerId) return;
    if (!held.live) {
      if (Math.abs(event.clientY - held.y) < LAYER_DRAG_SLOP) return;
      held.live = true;
      dragged.current = true;
    }
    setLifted({ id: held.id, slot: slotAt(event.clientY) });
  };

  const onRowUp = (event: PointerEvent) => {
    const held = press.current;
    if (!held || held.pointer !== event.pointerId) return;
    press.current = null;
    const target = event.currentTarget as HTMLElement;
    if (target.hasPointerCapture(event.pointerId)) target.releasePointerCapture(event.pointerId);
    setLifted(null);
    if (!held.live || event.type === "pointercancel") return;
    const from = layers.findIndex((one) => one.id === held.id);
    if (from < 1) return;
    commitFill();
    if (moveLayer(held.id, dropStackIndex(from, slotAt(event.clientY), layers.length))) touched();
  };

  /** Where the drop line is drawn, in the list's own scrolled coordinates. */
  const lineTop = (slot: number): number => {
    const all = rows();
    const box = list.current;
    if (!box || !all[slot]) return 0;
    return all[slot].getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - 1;
  };

  return (
    <section class="skpane sklayers" aria-label="Layers">
      <div class="skhead">
        <span class="label">Layers</span>
        <IconButton
          label="Add a layer above the selected one"
          onClick={() => {
            // a fill waiting on one layer is written there before the stack moves
            commitFill();
            addLayer();
            touched();
          }}
        >
          <Plus />
        </IconButton>
        <IconButton
          label="Remove the selected layer, undoable"
          disabled={selected === background}
          onClick={() => {
            commitFill();
            if (removeLayer(selected)) touched();
          }}
        >
          <Bin />
        </IconButton>
      </div>
      <div class="sklist" role="group" aria-label="Layer" ref={list}>
        {layers
          .slice()
          .reverse()
          .map((one) => {
            // the Background stays at the bottom: it is never picked up
            const movable = one.id !== background;
            return (
              <button
                key={one.id}
                type="button"
                class="btn sklayer"
                aria-pressed={one.id === selected}
                data-lift={lifted?.id === one.id}
                title={movable ? "Drag to reorder" : undefined}
                onPointerDown={
                  movable
                    ? (event) => {
                        if (event.button !== 0) return;
                        dragged.current = false;
                        press.current = {
                          id: one.id,
                          pointer: event.pointerId,
                          y: event.clientY,
                          live: false,
                        };
                        (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
                      }
                    : undefined
                }
                onPointerMove={movable ? onRowMove : undefined}
                onPointerUp={movable ? onRowUp : undefined}
                onPointerCancel={movable ? onRowUp : undefined}
                onClick={() => {
                  if (dragged.current) {
                    dragged.current = false;
                    return;
                  }
                  if (one.id === selected) return;
                  commitFill();
                  selectLayer(one.id);
                  touched();
                }}
              >
                <span class="skname">{one.name}</span>
                <span class="mono">{Math.round(one.opacity * 100)}%</span>
              </button>
            );
          })}
        {lifted ? <div class="skdrop" style={{ top: `${lineTop(lifted.slot)}px` }} /> : null}
      </div>
      {chosen ? (
        <Slider
          label="Opacity"
          value={chosen.opacity}
          min={0}
          max={1}
          step={0.01}
          inside
          onChange={(value) => {
            setLayerOpacity(chosen.id, value);
            touched();
          }}
        />
      ) : null}
    </section>
  );
}

/** Floating over the sheet: the layers always, the reference once there is one. */
function SidePanel() {
  const shown = reference.value;
  return (
    <aside class="skside">
      <LayersPanel />
      {shown ? <ReferencePanel shown={shown} /> : null}
    </aside>
  );
}

/**
 * The size slider, which is the one control here that is not linear: the track
 * carries the curve from `lib/sketch.ts` and the box next to it is still plain
 * pixels, typed or read. Same markup as `Slider`, so it sits in the same row.
 */
function SizeSlider({ value, onChange }: { value: number; onChange: (size: number) => void }) {
  const id = useId();
  const position = brushSliderAt(value);
  return (
    <div class="field">
      <div class="slider">
        <div class="sltrack" style={{ "--p": position / BRUSH_SLIDER_MAX }}>
          <label class="sllabel" for={id}>
            Size
          </label>
          <input
            id={id}
            type="range"
            min={0}
            max={BRUSH_SLIDER_MAX}
            step={1}
            value={position}
            onInput={(event) =>
              onChange(brushSizeAt(Number((event.currentTarget as HTMLInputElement).value)))
            }
          />
        </div>
        <input
          type="number"
          aria-label="Size"
          min={BRUSH_MIN}
          max={BRUSH_MAX}
          step={1}
          value={value}
          onInput={(event) => {
            const typed = Number((event.currentTarget as HTMLInputElement).value);
            if (Number.isFinite(typed) && typed > 0) onChange(typed);
          }}
        />
      </div>
    </div>
  );
}

/**
 * Everything that acts on the sheet as a whole, in one row over the tools:
 * where it comes from, what undoes it, and where it goes when it is done.
 */
function ActionRow() {
  const file = useRef<HTMLInputElement>(null);
  const refFile = useRef<HTMLInputElement>(null);
  // read so Undo and Redo know whether they have anything to do
  void stamp.value;

  const fresh = (width: number, height: number) => {
    // a fill measured against the old sheet means nothing on a new one
    cancelFill();
    newSketch(width, height);
    view.value = { ...HOME_VIEW };
    touched();
  };

  return (
    <div class="skacts skrow">
      <button
        type="button"
        class="btn"
        title="Draw on an image. It becomes the Background and the sheet takes its size"
        onClick={() => file.current?.click()}
      >
        Open
      </button>
      <button
        type="button"
        class="btn"
        title={`A new white sheet, ${DEFAULT_SIZE} by ${DEFAULT_SIZE}. This replaces the drawing`}
        onClick={() => fresh(DEFAULT_SIZE, DEFAULT_SIZE)}
      >
        New
      </button>
      <NewSizes onPick={(one) => fresh(one.w, one.h)} />
      <button
        type="button"
        class="btn"
        title="Float a reference image over the sheet to pick colours from. It is never saved or sent"
        onClick={() => refFile.current?.click()}
      >
        Add reference
      </button>
      <span class="skgap" />
      <button
        type="button"
        class="btn"
        title="Empty the selected layer, undoable"
        onClick={() => {
          cancelFill();
          clearSketch();
          touched();
        }}
      >
        Clear
      </button>
      <button
        type="button"
        class="btn"
        title="Undo the last step (Ctrl+Z)"
        disabled={!undoDepth()}
        onClick={() => {
          // the same as the key: an uncommitted fill goes back first
          if (cancelFill()) return;
          undo();
          touched();
        }}
      >
        Undo
      </button>
      <button
        type="button"
        class="btn"
        title="Redo (Ctrl+Y)"
        disabled={!redoDepth()}
        onClick={() => {
          redo();
          touched();
        }}
      >
        Redo
      </button>
      <button
        type="button"
        class="btn"
        title="Back to the fitted, unzoomed view"
        onClick={() => (view.value = { ...HOME_VIEW })}
      >
        Fit
      </button>
      <span class="skgap" />
      <button
        type="button"
        class="btn"
        title="Copy the flattened sheet into the saved folder"
        onClick={() => void saveSheet()}
      >
        <span class="saylabel">
          {saveFlash.value?.key === SAVE_KEY ? saveFlash.value.text : "Save"}
        </span>
      </button>
      <button
        type="button"
        class="btn"
        title="Save the flattened sheet as a PNG wherever you choose"
        onClick={() => void saveSheetAs()}
      >
        Save as
      </button>
      <SendButton payload={sendPayload()} title="Take the flattened sheet to another tab" />

      <input
        ref={file}
        type="file"
        accept="image/*"
        hidden
        onChange={(event) => {
          const input = event.currentTarget as HTMLInputElement;
          openFile(input.files?.[0] ?? null);
          // so picking the same file twice still fires
          input.value = "";
        }}
      />
      <input
        ref={refFile}
        type="file"
        accept="image/*"
        hidden
        onChange={(event) => {
          const input = event.currentTarget as HTMLInputElement;
          openReference(input.files?.[0] ?? null);
          input.value = "";
        }}
      />
    </div>
  );
}

/** The preview's side in CSS pixels. */
const TIP_PREVIEW = 30;

/**
 * The texture brush's tip as it will stamp, in the current colour and
 * hardness, or the
 * one line that says how to get one. Sample arms the next click on the sheet,
 * for a pen or a touch screen with no Alt key to hold.
 */
function TipPicker() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const tip = textureTip.value;
  const edge = hardness.value;
  const ink = colour.value;

  useLayoutEffect(() => {
    const element = canvas.current;
    if (!element || !tip) return;
    const dpr = window.devicePixelRatio || 1;
    const side = Math.round(TIP_PREVIEW * dpr);
    if (element.width !== side) element.width = side;
    if (element.height !== side) element.height = side;
    const ctx = element.getContext("2d");
    const masked = tipCanvas(tip, edge, ink);
    if (!ctx || !masked) return;
    ctx.clearRect(0, 0, side, side);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(masked, 0, 0, side, side);
  }, [tip, edge, ink]);

  return (
    <div class="sktip">
      {tip ? (
        <canvas
          ref={canvas}
          style={{ width: `${TIP_PREVIEW}px`, height: `${TIP_PREVIEW}px` }}
          aria-label="The sampled texture tip"
          role="img"
        />
      ) : (
        <span class="hint">Alt+click to sample</span>
      )}
      <button
        type="button"
        class="btn"
        title="Sample a new tip with the next click on the sheet"
        aria-pressed={sampleNext.value}
        onClick={() => (sampleNext.value = !sampleNext.peek())}
      >
        Sample
      </button>
    </div>
  );
}

function ToolStrip() {
  const which = tool.value;
  const blending = which === "blend";

  return (
    <div class="skbar">
      <div class="seg sktools" role="group" aria-label="Tool">
        {TOOLS.map((one) => (
          <button
            key={one.id}
            type="button"
            class="btn"
            title={`${one.label} (${one.key})`}
            aria-pressed={which === one.id}
            onClick={() => pickTool(one.id)}
          >
            {one.label}
          </button>
        ))}
      </div>

      <ColourSwatch
        value={colour.value}
        onChange={(hex) => {
          colour.value = hex;
        }}
        recents={recents.value}
      />

      {which === "texture" ? <TipPicker /> : null}

      <div class="skknobs">
        <SizeSlider value={brush.value} onChange={setBrush} />
        {blending ? (
          <Slider
            label="Strength"
            inside
            eased
            value={strength.value}
            min={0.05}
            max={1}
            step={0.01}
            onChange={(value) => (strength.value = value)}
          />
        ) : (
          <Slider
            label="Opacity"
            inside
            eased
            value={opacity.value}
            min={0.05}
            max={1}
            step={0.01}
            disabled={which === "pick"}
            onChange={(value) => (opacity.value = value)}
          />
        )}
        {which === "fill" ? (
          /* The bucket has no soft edge to set, so its threshold takes the
             hardness slot rather than a fourth column of its own. */
          <Slider
            label="Fill threshold"
            inside
            eased
            value={fillThreshold.value}
            min={0}
            max={FILL_THRESHOLD_MAX}
            step={1}
            onChange={setFillThreshold}
          />
        ) : (
          /* Below 0 the brush is softer than a plain ramp: it fades from the
             very centre and leaves no edge at all at the bottom of the range. */
          <Slider
            label="Hardness"
            inside
            eased
            value={hardness.value}
            min={HARDNESS_MIN}
            max={1}
            step={0.01}
            onChange={(value) => (hardness.value = value)}
          />
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// the whole screen
// ---------------------------------------------------------------------------
/** What Keyboard Lock offers, where the browser has it: Esc kept for the page. */
type KeyLock = { lock?: (keys: string[]) => Promise<void>; unlock?: () => void };

function keyLock(): KeyLock | undefined {
  return (navigator as unknown as { keyboard?: KeyLock }).keyboard;
}

/**
 * The tab over the whole screen, or back. The document goes fullscreen rather
 * than the sketch alone, and the sketch is pinned over the page: the Send menu
 * and the notices are drawn outside the sketch, and a fullscreen element shows
 * nothing outside itself. If the browser refuses, the tab still fills the
 * window.
 */
function toggleFull(): void {
  if (full.peek()) {
    full.value = false;
    if (document.fullscreenElement) void document.exitFullscreen().catch(() => {});
    return;
  }
  full.value = true;
  void document.documentElement.requestFullscreen?.().catch(() => {});
}

// ---------------------------------------------------------------------------
/**
 * The tab: the action row and the tools, then the sheet with the layers
 * over it. The keys live here because they belong to the tab rather than to
 * any piece of it.
 */
export function SketchPanel() {
  // A tab with nothing to draw on has nothing to show, so the first visit
  // starts the default sheet rather than asking for one.
  if (!sketchCanvas()) newSketch(DEFAULT_SIZE, DEFAULT_SIZE);
  const root = useRef<HTMLDivElement>(null);
  const whole = full.value;

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const key = event.key.toLowerCase();

      /* Undo and redo come first and answer to nothing but a text box: a range
         slider or a button keeps the focus the click that used it gave it, and
         a guard that took every focused control as "being typed into" is what
         used to eat Ctrl+Z after touching the strip. */
      if (event.ctrlKey || event.metaKey) {
        if (key !== "z" && key !== "y") return;
        if (editing()) return;
        event.preventDefault();
        // a mark in flight owns the snapshot the history is cropped from, so
        // its pointer has to lift before the history can be moved
        if (strokeActive()) return;
        if (key === "z" && !event.shiftKey) {
          // a fill on screen and unwritten is what Ctrl+Z takes back first
          if (cancelFill()) return;
          undo();
          touched();
          return;
        }
        redo();
        touched();
        return;
      }

      if (typing()) return;

      // Tab is the whole-screen switch here, not a walk through the strip
      if (event.key === "Tab" && !event.altKey) {
        event.preventDefault();
        toggleFull();
        return;
      }
      if (event.key === "Enter") {
        // Enter is the fill's, never a click on whatever button has focus
        const focused = document.activeElement;
        if (focused instanceof HTMLElement && focused.closest("button") && root.current?.contains(focused)) {
          event.preventDefault();
        }
        if (commitFill()) event.preventDefault();
        return;
      }
      if (event.key === "Escape") {
        // a waiting fill goes first, the whole screen after it
        if (cancelFill()) event.preventDefault();
        else if (full.peek()) {
          event.preventDefault();
          toggleFull();
        }
        return;
      }
      if (event.altKey) return;

      if (key === "b") pickTool("brush");
      else if (key === "e") pickTool("eraser");
      else if (key === "r") pickTool("blend");
      else if (key === "t") pickTool("texture");
      else if (key === "g") pickTool("fill");
      else if (key === "i") pickTool("pick");
      else if (event.key === "[") stepBrush(-1);
      else if (event.key === "]") stepBrush(1);
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  // The browser leaves fullscreen on its own (Esc, F11, another tab), so the
  // switch follows it. While it is on, Esc is asked for so a waiting fill can
  // take it first; holding Esc still leaves, where the browser offers that.
  useEffect(() => {
    const sync = () => {
      if (document.fullscreenElement) {
        void keyLock()?.lock?.(["Escape"]).catch(() => {});
        return;
      }
      keyLock()?.unlock?.();
      if (full.peek()) full.value = false;
    };
    document.addEventListener("fullscreenchange", sync);
    return () => {
      document.removeEventListener("fullscreenchange", sync);
      // leaving the tab leaves the whole screen with it
      if (full.peek()) toggleFull();
    };
  }, []);

  // the sheet's box changes size both ways, so the drawing is fitted again;
  // not on mount, where the view you left the tab with is kept
  const was = useRef(whole);
  useEffect(() => {
    if (was.current === whole) return;
    was.current = whole;
    view.value = { ...HOME_VIEW };
  }, [whole]);

  return (
    <div
      class="sketch"
      ref={root}
      data-full={whole}
      onMouseDown={(event) => {
        // A button clicked here does not take the focus, so a later Enter is
        // the fill's rather than a second press of whatever was clicked.
        const target = event.target as HTMLElement | null;
        if (target?.closest("button")) event.preventDefault();
      }}
    >
      <div class="skchrome">
        <ActionRow />
        <ToolStrip />
      </div>
      <div class="skstage">
        <Sheet />
        <SidePanel />
      </div>
    </div>
  );
}
