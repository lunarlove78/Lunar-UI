/**
 * One picture, filling the window, with a wheel zoom over it.
 *
 * The output panel's full size view and the Image Browser's are the same
 * object looking at different lists, so the zoom, the pan and the scrim live
 * here once. What differs is passed in: the buttons laid over the picture, the
 * line under it, and what closing means. Keys are the caller's too, because
 * only the caller knows what "next" is.
 *
 * The frame is the window, not the picture: zoom 1 is the picture fitted and
 * centred in it, and zooming in grows the picture out to the window's edges
 * rather than cropping it to the shape it had when it was fitted.
 *
 * The fit is worked out here from the picture's own size, not left to CSS:
 * max-width and max-height inside a grid cell can each resolve against a
 * different track and pull the picture out of its shape.
 */

import type { ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { HOME_VIEW, type Size, type View } from "../lib/maskview";
import { fullOrigin, fullPan, fullZoom } from "../lib/fullview";
import { Cross } from "./icons";

export function FullView({
  src,
  name,
  resetKey,
  caption,
  tools,
  bar,
  content,
  onClose,
}: {
  src: string;
  name: string;
  /** Changes when the picture does, so a zoom never carries over to the next. */
  resetKey: string;
  caption: ComponentChildren;
  /** Buttons over the picture's top-left corner, outside the zoom. */
  tools?: ComponentChildren;
  /** A toolbar strip above the picture, so it never covers it. */
  bar?: ComponentChildren;
  /** A crop workspace can share the viewer scrim without its zoom surface. */
  content?: ComponentChildren;
  onClose: () => void;
}) {
  const frame = useRef<HTMLDivElement | null>(null);
  const picture = useRef<HTMLImageElement | null>(null);
  const [view, setView] = useState<View>(HOME_VIEW);
  // the wheel listener is bound once, so it reads the live view through a ref
  const held = useRef<View>(HOME_VIEW);
  const move = (next: View) => {
    held.current = next;
    setView(next);
  };

  // Another picture is another fit: a zoom that belonged to the last one would
  // land somewhere arbitrary on this one.
  useEffect(() => move(HOME_VIEW), [resetKey]);

  /** The window the picture is fitted into and zooms out to the edges of. */
  const stageSize = (): Size => {
    const stage = frame.current;
    return { width: stage?.clientWidth ?? 0, height: stage?.clientHeight ?? 0 };
  };
  /**
   * The fitted picture's size on screen, before any zoom: the whole picture
   * in the window, at its own shape, up or down to whichever side meets the
   * window first.
   */
  const shownSize = (): Size => {
    const shown = picture.current;
    const width = shown?.naturalWidth ?? 0;
    const height = shown?.naturalHeight ?? 0;
    const stage = stageSize();
    if (!width || !height || !stage.width || !stage.height) return { width: 0, height: 0 };
    const scale = Math.min(stage.width / width, stage.height / height);
    return {
      width: Math.max(1, Math.round(width * scale)),
      height: Math.max(1, Math.round(height * scale)),
    };
  };

  // The picture's size is not known until it has loaded, and the stage's
  // changes with the window: both move the buttons and the pan limits.
  const [, setMeasured] = useState(0);
  const remeasure = () => setMeasured((count) => count + 1);
  useEffect(() => {
    const onResize = () => {
      move(fullPan({ x: 0, y: 0 }, shownSize(), stageSize(), held.current));
      remeasure();
    };
    addEventListener("resize", onResize);
    return () => removeEventListener("resize", onResize);
  }, []);

  // Non-passive, or the browser scrolls the page under the zoom.
  useEffect(() => {
    const element = frame.current;
    if (!element) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const size = shownSize();
      if (!size.width || !size.height) return;
      const rect = element.getBoundingClientRect();
      const at = { x: event.clientX - rect.left, y: event.clientY - rect.top };
      move(fullZoom(at, Math.exp(-event.deltaY * 0.0015), size, stageSize(), held.current));
    };
    element.addEventListener("wheel", onWheel, { passive: false });
    return () => element.removeEventListener("wheel", onWheel);
  }, []);

  const drag = useRef<{ id: number; x: number; y: number } | null>(null);

  /**
   * True when the press in hand began on the empty window around the picture.
   * That is the scrim in all but name, so a click there closes the viewer the
   * way a click on the scrim always has.
   */
  const beside = useRef(false);

  const onPointerDown = (event: PointerEvent) => {
    // a button over the picture keeps its own press: it must not start a pan
    if ((event.target as HTMLElement | null)?.closest("button")) return;
    event.stopPropagation();
    beside.current = event.target === event.currentTarget;
    if (beside.current) return;
    if (event.button !== 0 || held.current.zoom <= 1) return;
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
    (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
  };

  const onPointerMove = (event: PointerEvent) => {
    const from = drag.current;
    if (!from || from.id !== event.pointerId) return;
    const delta = { x: event.clientX - from.x, y: event.clientY - from.y };
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
    move(fullPan(delta, shownSize(), stageSize(), held.current));
  };

  const onPointerUp = (event: PointerEvent) => {
    if (drag.current?.id === event.pointerId) drag.current = null;
  };

  /**
   * The scrim closes only on a click that BEGAN on the scrim. A pan that runs
   * off the edge of the picture ends over the scrim, and letting that shut the
   * viewer would make dragging a zoomed image a way of losing it.
   */
  const fromScrim = useRef(false);

  const zoom = view.zoom;
  const size = shownSize();
  const stage = stageSize();
  // Where the picture's corner is, against where the layout already put it:
  // the transform only has to carry the difference.
  const origin = fullOrigin(size, stage, view);
  const rest = fullOrigin(size, stage, HOME_VIEW);

  return (
    <div
      class="scrim"
      role="dialog"
      aria-modal="true"
      aria-label={name}
      onPointerDown={(event) => (fromScrim.current = event.target === event.currentTarget)}
      onClick={() => {
        if (fromScrim.current) onClose();
      }}
    >
      {content ? content : <div class={bar ? "lightbox withbar" : "lightbox"}>
        {bar ? <div class="lbbar">{bar}</div> : null}
        <div
          class="lbframe"
          data-zoomed={zoom > 1.001}
          ref={frame}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
          onDblClick={() => move(HOME_VIEW)}
          onClick={(event) => {
            event.stopPropagation();
            if (beside.current && event.target === event.currentTarget) onClose();
          }}
        >
          <img
            src={src}
            alt={name}
            ref={picture}
            onLoad={remeasure}
            // At the fit a press-and-drag carries the picture out of the page;
            // zoomed in, the same gesture is the pan, so the two never compete.
            draggable={zoom <= 1.001}
            style={{
              // before it has loaded there is no shape to fit, so CSS holds it
              ...(size.width ? { width: `${size.width}px`, height: `${size.height}px` } : {}),
              transform: `translate(${origin.x - rest.x}px, ${origin.y - rest.y}px) scale(${zoom})`,
            }}
          />
          {/* over the picture, not in the caption: the line under it is for
              reading, and these are the things you do to what you see. They
              ride the picture's corner until it leaves the window, then stay. */}
          {tools ? (
            <span
              class="lbtools"
              style={{
                left: `${Math.max(0, origin.x) + 10}px`,
                top: `${Math.max(0, origin.y) + 10}px`,
              }}
            >
              {tools}
            </span>
          ) : null}
          {/* the window's corner, not the picture's: always in the same place */}
          <button
            type="button"
            class="lbbtn lbclose"
            title="Close (Esc)"
            aria-label="Close"
            onClick={(event) => {
              event.stopPropagation();
              onClose();
            }}
          >
            <Cross size={18} />
          </button>
        </div>
        <p class="cap">{caption}</p>
      </div>}
    </div>
  );
}
