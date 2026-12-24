/**
 * The maths behind the inpaint canvas: where an image pixel lands on screen,
 * where a screen pixel lands in the image, and how zoom and pan move between
 * the two. Kept out of the component so it can be tested without a DOM.
 *
 * The model is deliberately small. At zoom 1 the image is fitted inside the
 * box and centred; zoom multiplies that fit scale; pan is a screen-pixel
 * offset from centred. Nothing here knows about canvases or events.
 */

export interface Size {
  width: number;
  height: number;
}

export interface Point {
  x: number;
  y: number;
}

export interface View {
  zoom: number;
  panX: number;
  panY: number;
}

export const MIN_ZOOM = 1;
export const MAX_ZOOM = 8;

/** Centred, unzoomed: what "Reset view" goes back to. */
export const HOME_VIEW: View = { zoom: 1, panX: 0, panY: 0 };

export function clamp(value: number, min: number, max: number): number {
  if (Number.isNaN(value)) return min;
  const result = Math.min(max, Math.max(min, value));
  // -0 and 0 are the same offset but not the same value; normalising keeps a
  // "back to centred" view comparable with the one it started from.
  return result === 0 ? 0 : result;
}

/** The image-to-screen scale at zoom 1: the whole image fitted in the box. */
export function fitScale(image: Size, box: Size): number {
  if (image.width <= 0 || image.height <= 0) return 1;
  if (box.width <= 0 || box.height <= 0) return 1;
  return Math.min(box.width / image.width, box.height / image.height);
}

/** The total image-to-screen scale under `view`. */
export function scaleOf(image: Size, box: Size, view: View): number {
  return fitScale(image, box) * view.zoom;
}

/** Screen position, box-relative, of the image's top-left corner. */
export function originOf(image: Size, box: Size, view: View): Point {
  const scale = scaleOf(image, box, view);
  return {
    x: (box.width - image.width * scale) / 2 + view.panX,
    y: (box.height - image.height * scale) / 2 + view.panY,
  };
}

export function imageToScreen(point: Point, image: Size, box: Size, view: View): Point {
  const scale = scaleOf(image, box, view);
  const origin = originOf(image, box, view);
  return { x: origin.x + point.x * scale, y: origin.y + point.y * scale };
}

export function screenToImage(point: Point, image: Size, box: Size, view: View): Point {
  const scale = scaleOf(image, box, view);
  const origin = originOf(image, box, view);
  if (scale === 0) return { x: 0, y: 0 };
  return { x: (point.x - origin.x) / scale, y: (point.y - origin.y) / scale };
}

/**
 * Hold the image still under the pointer while the zoom changes: the point
 * the wheel was over keeps the same screen position afterwards. The result is
 * already clamped, so a caller never has to remember to do it.
 */
export function zoomAbout(
  at: Point,
  factor: number,
  image: Size,
  box: Size,
  view: View,
  loose = false,
): View {
  const anchor = screenToImage(at, image, box, view);
  const zoom = clamp(view.zoom * factor, MIN_ZOOM, MAX_ZOOM);
  const next = { ...view, zoom };
  const scale = scaleOf(image, box, next);
  return clampView(image, box, {
    zoom,
    panX: at.x - (box.width - image.width * scale) / 2 - anchor.x * scale,
    panY: at.y - (box.height - image.height * scale) / 2 - anchor.y * scale,
  }, loose);
}

/** How much of the picture stays on screen when it is panned as far as it goes. */
export const LOOSE_KEEP = 48;

/**
 * Keep the picture where it can be seen. An axis that still fits in the box
 * stays centred; an axis larger than the box may pan until its edge reaches
 * the corresponding edge of the box, and no further.
 *
 * `loose` lets either axis pan past that, until only `LOOSE_KEEP` pixels of
 * the picture are left at the far side of the box, so any edge of the picture
 * can be brought to the middle of the screen (and the far edge of it too).
 */
export function clampView(image: Size, box: Size, view: View, loose = false): View {
  const zoom = clamp(view.zoom, MIN_ZOOM, MAX_ZOOM);
  const scale = scaleOf(image, box, { ...view, zoom });
  const reach = (picture: number, room: number) =>
    loose ? Math.max(0, (picture + room) / 2 - LOOSE_KEEP) : Math.max(0, (picture - room) / 2);
  const limitX = reach(image.width * scale, box.width);
  const limitY = reach(image.height * scale, box.height);
  return {
    zoom,
    panX: clamp(view.panX, -limitX, limitX),
    panY: clamp(view.panY, -limitY, limitY),
  };
}

/** Drag the picture by a screen-pixel delta. */
export function panBy(delta: Point, image: Size, box: Size, view: View, loose = false): View {
  return clampView(
    image,
    box,
    { zoom: view.zoom, panX: view.panX + delta.x, panY: view.panY + delta.y },
    loose,
  );
}

/** True when the image point is inside the picture, so a stroke should land. */
export function insideImage(point: Point, image: Size): boolean {
  return point.x >= 0 && point.y >= 0 && point.x < image.width && point.y < image.height;
}
