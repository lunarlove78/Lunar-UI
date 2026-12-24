/**
 * "Resize by": what a scale factor does to the source image's natural size.
 *
 * Pure so the readout under the slider and the width/height the request
 * carries can never disagree -- both call this.
 */

export interface Size {
  width: number;
  height: number;
}

/** The smallest side the backend will accept. */
export const MIN_SIDE = 64;
/** Latent geometry: every side has to land on a multiple of this. */
export const SIDE_STEP = 8;

export const SCALE_MIN = 0.05;
export const SCALE_MAX = 4;
export const SCALE_STEP = 0.05;

/** Round to the nearest multiple of 8, never below 64. */
export function snapSide(value: number): number {
  if (!Number.isFinite(value)) return MIN_SIDE;
  const snapped = Math.round(value / SIDE_STEP) * SIDE_STEP;
  return Math.max(MIN_SIDE, snapped);
}

/** The largest side the width and height sliders allow. */
export const MAX_SIDE = 4096;

/**
 * A measured side as the width/height sliders would hold it: nearest multiple
 * of eight, never outside their own 64..4096. Used when a source picture's size
 * is written into the form.
 */
export function fitSide(value: number): number {
  return Math.min(MAX_SIDE, snapSide(value));
}

/**
 * The size "Resize by" asks for: the source's natural size times the scale,
 * each side snapped. A missing source has no answer, so the caller shows
 * "load an image" rather than a made-up number.
 */
export function scaledSize(source: Size | null | undefined, scale: number): Size | null {
  if (!source || !(source.width > 0) || !(source.height > 0)) return null;
  const factor = Number.isFinite(scale) ? Math.max(0, scale) : 0;
  return {
    width: snapSide(source.width * factor),
    height: snapSide(source.height * factor),
  };
}

/** The readout, e.g. "1216 × 832". */
export function sizeLabel(size: Size | null): string {
  return size ? `${size.width} × ${size.height}` : "load an image";
}
