/**
 * The upscale pass: the knobs Extras has always had, plus the cap, shared
 * with the Upscale block the two generation tabs now carry.
 *
 * Everything here is pure. The cap is the only new rule and it is the one
 * worth pinning down: a factor is never allowed to grow the longest side past
 * the cap, and never allowed to shrink the picture either -- a cap smaller
 * than what the pass already produces means "no growth", not "make it
 * smaller". The backend does the same arithmetic; both read from here in
 * spirit so the readout under the slider and the file on disk agree.
 */

export interface Size {
  width: number;
  height: number;
}

/** The knobs an upscale pass takes, whichever tab is asking. */
export interface UpscaleSettings {
  /** 0 scale by a factor, 1 scale to an exact size. */
  resize_mode: number;
  upscaling_resize: number;
  /** Longest side in pixels the "scale by" pass may reach; 0 is no cap. */
  max_side: number;
  upscaling_resize_w: number;
  upscaling_resize_h: number;
  upscaling_crop: boolean;
  upscaler_1: string;
  upscaler_2: string;
  extras_upscaler_2_visibility: number;
}

/** The same knobs with the switch the accordion header owns. */
export interface UpscaleParams extends UpscaleSettings {
  enabled: boolean;
}

export const DEFAULT_UPSCALE_SETTINGS: UpscaleSettings = {
  resize_mode: 0,
  upscaling_resize: 2,
  max_side: 0,
  upscaling_resize_w: 1024,
  upscaling_resize_h: 1024,
  upscaling_crop: true,
  upscaler_1: "Lanczos",
  upscaler_2: "None",
  extras_upscaler_2_visibility: 0,
};

export const DEFAULT_UPSCALE: UpscaleParams = {
  enabled: false,
  ...DEFAULT_UPSCALE_SETTINGS,
};

export const MAX_SIDE_MIN = 0;
export const MAX_SIDE_MAX = 16384;
export const MAX_SIDE_STEP = 64;

/**
 * The factor the pass will really use. Without a cap it is the factor asked
 * for; with one it is whatever keeps the longest side at or under the cap,
 * and never less than 1: a cap below the picture's own size is a ceiling, not
 * an instruction to shrink.
 */
export function cappedFactor(
  scale: number,
  maxSide: number,
  width: number,
  height: number,
): number {
  const wanted = Number.isFinite(scale) ? Math.max(0, scale) : 0;
  const longest = Math.max(width, height);
  if (!(maxSide > 0) || !(longest > 0)) return wanted;
  return Math.max(1, Math.min(wanted, maxSide / longest));
}

/**
 * What the pass will produce. "Scale to" reads straight off the two boxes;
 * "scale by" needs a source, and without one there is no answer to give.
 */
export function cappedSize(
  source: Size | null | undefined,
  params: UpscaleSettings,
): Size | null {
  if (params.resize_mode === 1) {
    return {
      width: Math.round(params.upscaling_resize_w),
      height: Math.round(params.upscaling_resize_h),
    };
  }
  if (!source || !(source.width > 0) || !(source.height > 0)) return null;
  const factor = cappedFactor(
    params.upscaling_resize,
    params.max_side,
    source.width,
    source.height,
  );
  return {
    width: Math.max(1, Math.round(source.width * factor)),
    height: Math.max(1, Math.round(source.height * factor)),
  };
}

/** "640 × 480", the size this pass will produce, or null without a source. */
export function upscaleSizeLabel(
  source: Size | null | undefined,
  params: UpscaleSettings,
): string | null {
  const size = cappedSize(source, params);
  return size ? `${size.width} × ${size.height}` : null;
}

/**
 * The `upscale` block a generation request carries. Unlike the Extras body
 * this one is always whole: the backend needs the switch either way, and a
 * disabled block that still carries its settings is what lets the form
 * remember them without a second place to keep them.
 */
export function buildUpscaleBody(params: UpscaleParams): Record<string, unknown> {
  return {
    enabled: params.enabled,
    resize_mode: params.resize_mode,
    upscaling_resize: params.upscaling_resize,
    max_side: Math.round(params.max_side),
    upscaling_resize_w: Math.round(params.upscaling_resize_w),
    upscaling_resize_h: Math.round(params.upscaling_resize_h),
    upscaling_crop: params.upscaling_crop,
    upscaler_1: params.upscaler_1,
    upscaler_2: params.upscaler_2,
    extras_upscaler_2_visibility: params.extras_upscaler_2_visibility,
  };
}
