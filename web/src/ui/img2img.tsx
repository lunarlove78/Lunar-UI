/**
 * The picture tabs: the image to start from, the mask to repaint through, and
 * the handful of knobs that only make sense once there is a picture.
 *
 * One component serves both img2img and Inpaint; the `mode` prop says which.
 * img2img shows the picture and the denoising knobs, Inpaint adds the brush,
 * the mask bar and the mask knobs. Each tab keeps its own picture, its own
 * knobs and its own view, so loading an image into one leaves the other alone.
 *
 * Painting is done on an offscreen canvas at the image's natural size (see
 * `lib/mask.ts`); what is on screen is a plain display canvas redrawn from
 * the image, the mask and the current view. Screen-to-image maths lives in
 * `lib/maskview.ts` and is tested there.
 */

import { signal, type Signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useRef } from "preact/hooks";
import {
  FILL_MODES,
  INPAINT_AREAS,
  MASK_MODES,
  RESIZE_MODES,
  type Img2ImgMode,
} from "../lib/img2img";
import {
  beginStroke,
  clearMask,
  currentMask,
  endStroke,
  fillRect,
  fillRegion,
  markStroke,
  MASK_ALPHA,
  maskBounds,
  maskPaint,
  maskContext,
  normRect,
  paddedRegion,
  popUndo,
  type Rect,
} from "../lib/mask";
import {
  clampView,
  HOME_VIEW,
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
import {
  fillTolerance,
  floodFill,
  FILL_THRESHOLD_MAX,
} from "../lib/sketch";
import {
  clearInitImage,
  fileToDataUrl,
  loadInitImage,
  reportError,
  setImg2ImgParam,
  tabFields,
  tabImg2ImgParams,
  tabInitImage,
} from "../lib/store";
import { Segmented, Slider } from "./controls";
import { carriesFiles, firstImage, ImageWell } from "./imagewell";

/* Module-level so brush, erase and the view survive leaving the tab. They
   describe how you are looking at the picture, not what a component is. The
   view is per tab, because the two tabs are looking at different pictures. */
const brushSize = signal(48);
const erasing = signal(false);
/** Brush pixels per pixel of sideways drag while Shift is held. */
const RESIZE_GAIN = 0.5;

/** How the mask is painted: by hand, by the box, or by matching colour. */
type MaskTool = "brush" | "box" | "wand";

/**
 * The three tools, with the letters that pick them. Brush and Wand take the
 * letters their opposite numbers take on the Sketch tab, so one tab's muscle
 * memory is the other's; Box has no opposite number there, so it takes X.
 */
const MASK_TOOLS: { id: MaskTool; label: string; key: string }[] = [
  { id: "brush", label: "Brush", key: "B" },
  { id: "box", label: "Box", key: "X" },
  { id: "wand", label: "Wand", key: "G" },
];

const maskTool = signal<MaskTool>("brush");
/** Inpaint's picture and its tools laid over the whole window. Tab switches it. */
const inpaintFull = signal(false);
/** The wand's colour match, on the bucket's own 0..100 threshold scale. */
const wandThreshold = signal(24);

/** What a tool says about itself, under the picture. */
const TOOL_HINTS: Record<MaskTool, string> = {
  brush: "Drag to paint, Shift and drag sizes the brush.",
  box: "Drag a box to fill it.",
  wand: "Click an area to fill everything of a similar colour.",
};

/**
 * Input types that hold no text: a range or a checkbox keeps the focus the
 * click that operated it gave it, so a bare letter still belongs to the tab.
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

/**
 * True when a bare letter belongs to the focused control rather than to the
 * tab: text, and also a `<select>`, which types to jump between its options.
 */
function typing(): boolean {
  const focused = document.activeElement as HTMLElement | null;
  if (!focused) return false;
  if (focused.isContentEditable) return true;
  const tag = focused.tagName.toLowerCase();
  if (tag === "textarea" || tag === "select") return true;
  if (tag !== "input") return false;
  const kind = ((focused as HTMLInputElement).type || "text").toLowerCase();
  return !NOT_TEXT.has(kind);
}
const views: Record<Img2ImgMode, Signal<View>> = {
  img2img: signal<View>({ ...HOME_VIEW }),
  inpaint: signal<View>({ ...HOME_VIEW }),
};

/**
 * What "Only masked" would sample at the padding being dragged right now. It is
 * shown while the knob moves and for a moment after, then it goes: a rectangle
 * left on the picture for ever is one more thing to read every time you look.
 */
const padPreview = signal<Rect | null>(null);
/** How long the rectangle stays after the last change. */
const PAD_PREVIEW_MS = 1500;
let padTimer: ReturnType<typeof setTimeout> | undefined;

function flashPadding(mode: Img2ImgMode, padding: number): void {
  const source = tabInitImage[mode].value;
  const form = tabFields[mode].value;
  // The whole mask is read here, which is why this hangs off the knob and not
  // off the brush: nothing measures pixels while a stroke is in flight.
  padPreview.value = source
    ? paddedRegion(maskBounds(), padding, source, { width: form.width, height: form.height })
    : null;
  clearTimeout(padTimer);
  padTimer = setTimeout(() => {
    padPreview.value = null;
  }, PAD_PREVIEW_MS);
}

/** The brush's ceiling for one picture: half its longest side, kept in range. */
function brushMax(source: Size): number {
  const longest = Math.max(source.width, source.height);
  return Math.max(16, Math.min(512, Math.round(longest / 2)));
}

async function take(file: File | null, mode: Img2ImgMode): Promise<void> {
  if (!file) return;
  try {
    await loadInitImage(await fileToDataUrl(file), file.name, mode);
    views[mode].value = { ...HOME_VIEW };
  } catch (error) {
    reportError(error);
  }
}

// ---------------------------------------------------------------------------
// the picture, and the mask over it
// ---------------------------------------------------------------------------
function SourceCanvas({ mode }: { mode: Img2ImgMode }) {
  /* Only Inpaint paints; on img2img the canvas is a viewer with pan and zoom. */
  const paint = mode === "inpaint";
  const view = views[mode];
  const source = tabInitImage[mode].value;
  const current = view.value;

  const box = useRef<HTMLDivElement>(null);
  const display = useRef<HTMLCanvasElement>(null);
  const ring = useRef<HTMLDivElement>(null);
  const picture = useRef<HTMLImageElement | null>(null);

  const stroke = useRef<{ id: number; last: Point; ctx: CanvasRenderingContext2D } | null>(null);
  const drag = useRef<{ id: number; last: Point } | null>(null);
  const sizing = useRef<{ id: number; fromX: number; start: number; anchor: Point } | null>(null);
  /** The box being dragged right now, in image pixels. */
  const boxing = useRef<{ id: number; from: Point; to: Point } | null>(null);
  /** The picture's own pixels, read once per picture for the wand. */
  const pixels = useRef<{ url: string; data: ImageData } | null>(null);
  /** True while a flood fill is being measured, so one click cannot stack. */
  const filling = useRef(false);
  const spacing = useRef(false);
  const over = useRef(false);
  const redraw = useRef<() => void>(() => {});

  const size: Size = { width: source?.width ?? 1, height: source?.height ?? 1 };
  /* read in the body, so a change to it re-renders and the layout effect
     redraws: the canvas is not reactive on its own */
  const region = paint ? padPreview.value : null;
  const tool = paint ? maskTool.value : "brush";

  const boxSize = (): Size => {
    const rect = box.current?.getBoundingClientRect();
    return {
      width: Math.max(1, Math.round(rect?.width ?? 1)),
      height: Math.max(1, Math.round(rect?.height ?? 1)),
    };
  };

  const at = (event: { clientX: number; clientY: number }): Point => {
    const rect = box.current?.getBoundingClientRect();
    return { x: event.clientX - (rect?.left ?? 0), y: event.clientY - (rect?.top ?? 0) };
  };

  const draw = () => {
    const canvas = display.current;
    const image = picture.current;
    if (!canvas || !image || !source) return;
    const view2 = view.peek();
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
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, shell.width, shell.height);

    const scale = scaleOf(size, shell, view2);
    const origin = originOf(size, shell, view2);
    const w = size.width * scale;
    const h = size.height * scale;
    ctx.imageSmoothingEnabled = scale < 1;
    ctx.drawImage(image, origin.x, origin.y, w, h);

    if (paint) {
      const mask = currentMask();
      if (mask && mask.width === size.width && mask.height === size.height) {
        ctx.globalAlpha = MASK_ALPHA;
        ctx.drawImage(mask, origin.x, origin.y, w, h);
        ctx.globalAlpha = 1;
      }
    }

    // dark under a dashed light line, so a box reads on a light picture and on
    // a dark one without a fill that would hide what is under it
    const outline = (rect: Rect) => {
      const x = origin.x + rect.x * scale + 0.5;
      const y = origin.y + rect.y * scale + 0.5;
      const rw = rect.width * scale;
      const rh = rect.height * scale;
      ctx.save();
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(0, 0, 0, 0.7)";
      ctx.strokeRect(x, y, rw, rh);
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
      ctx.strokeRect(x, y, rw, rh);
      ctx.restore();
    };

    if (region) outline(region);

    // the box being dragged, in the same line the padding preview uses: it is
    // the same idea, a region of the picture about to be treated differently
    const dragging = boxing.current;
    if (dragging) {
      const rect = normRect(dragging.from, dragging.to, size);
      if (rect) outline(rect);
    }
  };
  redraw.current = draw;

  // decode the source once per picture
  useEffect(() => {
    if (!source) {
      picture.current = null;
      return;
    }
    let live = true;
    const image = new Image();
    image.onload = () => {
      if (!live) return;
      picture.current = image;
      redraw.current();
    };
    image.src = source.url;
    return () => {
      live = false;
      // a picture's worth of RGBA is too much to hold for a picture that is
      // gone, so the wand's cache goes with the image it was read from
      pixels.current = null;
    };
  }, [source?.url]);

  useLayoutEffect(() => {
    draw();
    // the ring belongs to the brush, so a tool change takes it away or gives
    // it back without waiting for the pointer to leave and come back
    if (ring.current) {
      ring.current.style.opacity = paint && tool === "brush" && over.current ? "1" : "0";
    }
  });

  // the box follows the column, so the backing store has to follow the box
  useEffect(() => {
    const element = box.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      view.value = clampView(size, boxSize(), view.peek());
      redraw.current();
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [source?.url]);

  /** Drop a box drag without filling anything. True when there was one. */
  const abandonBox = (): boolean => {
    if (!boxing.current) return false;
    boxing.current = null;
    redraw.current();
    return true;
  };

  // Ctrl+Z, the tool letters, and Space as the pan modifier
  useEffect(() => {
    if (!paint) return;
    const down = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
        event.preventDefault();
        if (popUndo()) redraw.current();
        return;
      }
      if (event.key === "Escape") {
        if (abandonBox()) event.preventDefault();
        else if (inpaintFull.value) {
          inpaintFull.value = false;
          event.preventDefault();
        }
        return;
      }
      // Tab fills the window with the picture, and gives it back. A text box
      // keeps its own Tab, so the form can still be walked from the keyboard.
      if (event.key === "Tab" && !event.ctrlKey && !event.metaKey && !event.altKey && !typing()) {
        event.preventDefault();
        inpaintFull.value = !inpaintFull.value;
        return;
      }
      // the letters answer to the tab, not to whatever is being typed into
      if (!event.ctrlKey && !event.metaKey && !event.altKey && !typing()) {
        const picked = MASK_TOOLS.find((one) => one.key.toLowerCase() === event.key.toLowerCase());
        if (picked) {
          maskTool.value = picked.id;
          return;
        }
      }
      if (event.code === "Space" && !event.repeat) {
        if (typing()) return;
        spacing.current = true;
        // Over the picture Space is the pan key and nothing else: it must not
        // scroll the page, and it must not press whichever button was clicked
        // last, which is what a focused button does with Space on its own.
        if (over.current || inpaintFull.value) {
          event.preventDefault();
          const focused = document.activeElement;
          if (focused instanceof HTMLButtonElement) focused.blur();
        }
        box.current?.setAttribute("data-pan", "true");
      } else if (event.code === "Space" && spacing.current) {
        // held down: the repeats must not scroll either
        if (over.current || inpaintFull.value) event.preventDefault();
      }
    };
    const up = (event: KeyboardEvent) => {
      if (event.code === "Space") {
        spacing.current = false;
        box.current?.removeAttribute("data-pan");
      }
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      spacing.current = false;
      // leaving the tab, or the picture going, takes the full view with it
      inpaintFull.value = false;
    };
  }, [paint]);

  const moveRing = (point: Point) => {
    const element = ring.current;
    if (!element) return;
    // never smaller than a few pixels: a 1px brush zoomed out leaves a ring
    // with no size at all, and the pointer then has nothing on it
    const diameter = Math.max(4, brushSize.value * scaleOf(size, boxSize(), view.peek()));
    element.style.width = `${diameter}px`;
    element.style.height = `${diameter}px`;
    element.style.transform = `translate(${point.x - diameter / 2}px, ${point.y - diameter / 2}px)`;
  };

  /**
   * The picture's own pixels at natural size, read once and kept until the
   * picture changes. The wand matches against what is in the photograph, not
   * against the mask over it, so it cannot read the mask canvas.
   */
  const sourcePixels = (): ImageData | null => {
    const image = picture.current;
    if (!image || !source) return null;
    const held = pixels.current;
    if (held && held.url === source.url) return held.data;

    const scratch = document.createElement("canvas");
    scratch.width = size.width;
    scratch.height = size.height;
    const ctx = scratch.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(image, 0, 0, size.width, size.height);
    const data = ctx.getImageData(0, 0, size.width, size.height);
    pixels.current = { url: source.url, data };
    return data;
  };

  /**
   * One click of the wand: flood the picture from the pixel under the pointer
   * and write where it reached into the mask, as one undoable step. A very
   * large picture takes a moment, so a second click while the first is still
   * being measured is dropped rather than queued.
   */
  const castWand = (spot: Point): void => {
    if (filling.current) return;
    filling.current = true;
    try {
      const data = sourcePixels();
      if (!data) return;
      const fill = floodFill(data, spot.x, spot.y, fillTolerance(wandThreshold.value));
      if (!fill) return;
      if (!maskContext(size.width, size.height)) return;
      if (fillRegion(fill, erasing.value)) draw();
    } finally {
      filling.current = false;
    }
  };

  if (!source) return null;

  const onPointerDown = (event: PointerEvent) => {
    const canvas = display.current;
    if (!canvas) return;
    const point = at(event);

    if (!paint || event.button === 1 || spacing.current) {
      if (event.button !== 0 && event.button !== 1) return;
      drag.current = { id: event.pointerId, last: { x: event.clientX, y: event.clientY } };
      canvas.setPointerCapture(event.pointerId);
      event.preventDefault();
      return;
    }
    if (event.button !== 0) return;

    // Shift and drag sizes the brush: the ring stays where it was pressed and
    // grows, so the size is judged against the picture rather than a number.
    // Only the brush has a size to set, so the other two leave Shift alone.
    if (event.shiftKey && tool === "brush") {
      sizing.current = {
        id: event.pointerId,
        fromX: event.clientX,
        start: brushSize.peek(),
        anchor: point,
      };
      moveRing(point);
      canvas.setPointerCapture(event.pointerId);
      event.preventDefault();
      return;
    }

    const shell = boxSize();
    const spot = screenToImage(point, size, shell, view.peek());
    if (!insideImage(spot, size)) return;

    if (tool === "box") {
      boxing.current = { id: event.pointerId, from: spot, to: spot };
      canvas.setPointerCapture(event.pointerId);
      event.preventDefault();
      draw();
      return;
    }

    if (tool === "wand") {
      event.preventDefault();
      castWand(spot);
      return;
    }

    const ctx = maskContext(size.width, size.height);
    if (!ctx) return;
    beginStroke();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = brushSize.value;
    ctx.globalCompositeOperation = erasing.value ? "destination-out" : "source-over";
    const paintColor = maskPaint();
    ctx.strokeStyle = paintColor;
    ctx.fillStyle = paintColor;
    ctx.beginPath();
    ctx.arc(spot.x, spot.y, brushSize.value / 2, 0, Math.PI * 2);
    ctx.fill();
    markStroke(spot.x, spot.y, brushSize.value / 2);

    stroke.current = { id: event.pointerId, last: spot, ctx };
    canvas.setPointerCapture(event.pointerId);
    event.preventDefault();
    draw();
  };

  const onPointerMove = (event: PointerEvent) => {
    const point = at(event);

    // sizing first: it owns the ring, which stays at the press point
    const resizing = sizing.current;
    if (resizing?.id === event.pointerId) {
      const step = Math.round(resizing.start + (event.clientX - resizing.fromX) * RESIZE_GAIN);
      brushSize.value = Math.min(brushMax(size), Math.max(1, step));
      moveRing(resizing.anchor);
      return;
    }

    if (paint && tool === "brush") moveRing(point);

    const dragging = boxing.current;
    if (dragging?.id === event.pointerId) {
      dragging.to = screenToImage(point, size, boxSize(), view.peek());
      draw();
      return;
    }

    if (drag.current?.id === event.pointerId) {
      const delta = {
        x: event.clientX - drag.current.last.x,
        y: event.clientY - drag.current.last.y,
      };
      drag.current.last = { x: event.clientX, y: event.clientY };
      view.value = panBy(delta, size, boxSize(), view.peek());
      return;
    }

    const active = stroke.current;
    if (!active || active.id !== event.pointerId) return;
    const spot = screenToImage(point, size, boxSize(), view.peek());
    active.ctx.beginPath();
    active.ctx.moveTo(active.last.x, active.last.y);
    active.ctx.lineTo(spot.x, spot.y);
    active.ctx.stroke();
    markStroke(spot.x, spot.y, active.ctx.lineWidth / 2);
    active.last = spot;
    draw();
  };

  /**
   * The end of whatever gesture that pointer was holding. A cancel abandons a
   * box rather than filling it: the drag never finished, so there is nothing
   * to commit.
   */
  const endGesture = (event: PointerEvent, cancelled: boolean) => {
    if (stroke.current?.id === event.pointerId) {
      stroke.current = null;
      endStroke();
    }
    const boxed = boxing.current;
    if (boxed?.id === event.pointerId) {
      boxing.current = null;
      const rect = cancelled ? null : normRect(boxed.from, boxed.to, size);
      if (rect && maskContext(size.width, size.height)) fillRect(rect, erasing.value);
      draw();
    }
    if (sizing.current?.id === event.pointerId) sizing.current = null;
    if (drag.current?.id === event.pointerId) drag.current = null;
    const canvas = display.current;
    if (canvas?.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
  };

  const onPointerUp = (event: PointerEvent) => endGesture(event, false);
  const onPointerCancel = (event: PointerEvent) => endGesture(event, true);

  return (
    <div
      class="srcbox"
      ref={box}
      data-paint={paint}
      /* the cursor follows the tool: only the brush has a footprint for the
         ring to stand in for, so the other two keep a crosshair */
      data-tool={paint ? tool : undefined}
      /* a picture already loaded is replaced by a drop, the same way the picker
         replaces it: on Inpaint the mask goes with the old one */
      onDragOver={(event) => {
        if (!carriesFiles(event)) return;
        event.preventDefault();
        if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
      }}
      onDrop={(event) => {
        event.preventDefault();
        const file = firstImage(event.dataTransfer?.files);
        if (file) void take(file, mode);
      }}
      onPointerEnter={() => {
        over.current = true;
        if (ring.current) ring.current.style.opacity = paint && tool === "brush" ? "1" : "0";
      }}
      onPointerLeave={() => {
        over.current = false;
        if (ring.current) ring.current.style.opacity = "0";
      }}
    >
      <canvas
        ref={display}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerCancel}
        onContextMenu={(event) => paint && event.preventDefault()}
        onWheel={(event) => {
          event.preventDefault();
          const factor = Math.exp(-event.deltaY * 0.0015);
          view.value = zoomAbout(at(event), factor, size, boxSize(), view.peek());
        }}
      />
      {paint ? <div class="brushring" ref={ring} /> : null}
      <button
        type="button"
        class="btn srcclear"
        title="Remove the source image"
        onClick={() => clearInitImage(mode)}
      >
        Remove
      </button>
      <span class="srcmeta mono" title={source.name}>
        {source.width}&times;{source.height}
        {current.zoom > 1.001 ? ` · ${current.zoom.toFixed(1)}x` : ""}
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// the row under the picture
// ---------------------------------------------------------------------------
function MaskBar() {
  const view = views.inpaint;
  const source = tabInitImage.inpaint.value;
  if (!source) return null;
  const max = brushMax(source);
  const tool = maskTool.value;

  return (
    <div class="maskbar">
      <div class="seg masktools" role="group" aria-label="Mask tool">
        {MASK_TOOLS.map((one) => (
          <button
            key={one.id}
            type="button"
            class="btn"
            title={`${one.label} (${one.key})`}
            aria-pressed={tool === one.id}
            onClick={() => (maskTool.value = one.id)}
          >
            {one.label}
          </button>
        ))}
      </div>
      {/* One slot for the tool's one knob, so the row is the same height
          whichever tool is holding it. The box has nothing to set. */}
      <div class="brush">
        {tool === "brush" ? (
          <Slider
            label="Brush size"
            value={Math.min(brushSize.value, max)}
            min={1}
            max={max}
            step={1}
            onChange={(v) => (brushSize.value = v)}
          />
        ) : null}
        {tool === "wand" ? (
          <Slider
            label="Threshold"
            value={wandThreshold.value}
            min={0}
            max={FILL_THRESHOLD_MAX}
            step={1}
            onChange={(v) => (wandThreshold.value = v)}
          />
        ) : null}
      </div>
      <div class="maskbtns">
        <button
          type="button"
          class="btn"
          aria-pressed={erasing.value}
          title="Erase instead of paint"
          onClick={() => (erasing.value = !erasing.value)}
        >
          Erase
        </button>
        <button
          type="button"
          class="btn"
          title="Undo the last stroke (Ctrl+Z)"
          onClick={() => {
            popUndo();
            // the display canvas is redrawn by the next render
            view.value = { ...view.value };
          }}
        >
          Undo
        </button>
        <button
          type="button"
          class="btn"
          title="Clear the whole mask"
          onClick={() => {
            clearMask();
            view.value = { ...view.value };
          }}
        >
          Clear
        </button>
        <button
          type="button"
          class="btn"
          title="Back to the fitted, unzoomed view"
          onClick={() => (view.value = { ...HOME_VIEW })}
        >
          Reset view
        </button>
        <button
          type="button"
          class="btn"
          title="Fill the window with the picture, or put it back (Tab)"
          aria-pressed={inpaintFull.value}
          onClick={() => (inpaintFull.value = !inpaintFull.value)}
        >
          Full window
        </button>
      </div>
      <p class="hint">
        {TOOL_HINTS[tool]} Wheel zooms around the pointer, Space and drag or middle drag pans. Tab
        fills the window.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------------------
// the knobs
// ---------------------------------------------------------------------------
function Img2ImgParams({ mode }: { mode: Img2ImgMode }) {
  const p = tabImg2ImgParams[mode].value;
  const inpaint = mode === "inpaint";

  return (
    <div class="panel">
      <Segmented
        label="Resize mode"
        value={p.resize_mode}
        options={RESIZE_MODES}
        onChange={(v) => setImg2ImgParam("resize_mode", v, mode)}
      />
      <Slider
        label="Denoising strength"
        value={p.denoising_strength}
        min={0}
        max={1}
        step={0.01}
        onChange={(v) => setImg2ImgParam("denoising_strength", v, mode)}
      />

      {inpaint ? (
        <>
          <Slider
            label="Mask blur"
            value={p.mask_blur}
            min={0}
            max={64}
            step={1}
            onChange={(v) => setImg2ImgParam("mask_blur", v, mode)}
          />
          <Segmented
            label="Mask mode"
            value={p.inpainting_mask_invert}
            options={MASK_MODES}
            onChange={(v) => setImg2ImgParam("inpainting_mask_invert", v, mode)}
          />
          <Segmented
            label="Masked content"
            value={p.inpainting_fill}
            options={FILL_MODES}
            onChange={(v) => setImg2ImgParam("inpainting_fill", v, mode)}
          />
          <Segmented
            label="Inpaint area"
            value={p.inpaint_full_res}
            options={INPAINT_AREAS}
            onChange={(v) => setImg2ImgParam("inpaint_full_res", v, mode)}
          />
          <Slider
            label="Only masked padding"
            value={p.inpaint_full_res_padding}
            min={0}
            max={256}
            step={4}
            hint="pixels, used only when the area is Only masked"
            onChange={(v) => {
              setImg2ImgParam("inpaint_full_res_padding", v, mode);
              flashPadding(mode, v);
            }}
          />
        </>
      ) : null}
    </div>
  );
}

// ---------------------------------------------------------------------------
/**
 * Everything a picture tab adds, above the params txt2img already shows. The
 * mode is the tab: img2img gets the picture and the denoising knobs, Inpaint
 * the same plus the brush, the mask bar and the mask knobs.
 */
export function Img2ImgPanel({ mode }: { mode: Img2ImgMode }) {
  const source = tabInitImage[mode].value;
  const inpaint = mode === "inpaint";

  return (
    <div class="i2i">
      {source ? (
        /* one box for the picture and its tools, so Tab can lay the pair of
           them over the window without either being taken apart */
        <div class="srcstage" data-full={inpaint && inpaintFull.value ? "true" : undefined}>
          <SourceCanvas mode={mode} />
          {inpaint ? <MaskBar /> : null}
        </div>
      ) : (
        <ImageWell
          label="Drop an image, click to pick one, or paste with Ctrl+V"
          onFile={(file) => void take(file, mode)}
        />
      )}

      <Img2ImgParams mode={mode} />
    </div>
  );
}
