/**
 * Zoom and pan for the full size viewer.
 *
 * The inpaint canvas fits its picture to its box and calls that zoom 1. The
 * viewer's zoom 1 is the picture as the layout already fitted it -- never
 * enlarged past its own size -- so the scale on screen is the zoom itself and
 * the fit plays no part. The stage is the window the picture grows into: a
 * zoomed picture may fill all of it, and can only be dragged as far as keeps
 * the stage covered.
 */

import { clamp, MAX_ZOOM, MIN_ZOOM, type Point, type Size, type View } from "./maskview";

/** Stage-relative position of the picture's top-left corner. */
export function fullOrigin(shown: Size, stage: Size, view: View): Point {
  return {
    x: (stage.width - shown.width * view.zoom) / 2 + view.panX,
    y: (stage.height - shown.height * view.zoom) / 2 + view.panY,
  };
}

/** Keep the pan inside what the zoomed picture overhangs the stage by. */
export function fullClamp(shown: Size, stage: Size, view: View): View {
  const zoom = clamp(view.zoom, MIN_ZOOM, MAX_ZOOM);
  const limitX = Math.max(0, (shown.width * zoom - stage.width) / 2);
  const limitY = Math.max(0, (shown.height * zoom - stage.height) / 2);
  return {
    zoom,
    panX: clamp(view.panX, -limitX, limitX),
    panY: clamp(view.panY, -limitY, limitY),
  };
}

/** Zoom about a stage point, holding the picture still under it. */
export function fullZoom(at: Point, factor: number, shown: Size, stage: Size, view: View): View {
  const origin = fullOrigin(shown, stage, view);
  const anchor = { x: (at.x - origin.x) / view.zoom, y: (at.y - origin.y) / view.zoom };
  const zoom = clamp(view.zoom * factor, MIN_ZOOM, MAX_ZOOM);
  return fullClamp(shown, stage, {
    zoom,
    panX: at.x - (stage.width - shown.width * zoom) / 2 - anchor.x * zoom,
    panY: at.y - (stage.height - shown.height * zoom) / 2 - anchor.y * zoom,
  });
}

/** Drag the picture by a screen-pixel delta. */
export function fullPan(delta: Point, shown: Size, stage: Size, view: View): View {
  return fullClamp(shown, stage, {
    zoom: view.zoom,
    panX: view.panX + delta.x,
    panY: view.panY + delta.y,
  });
}
