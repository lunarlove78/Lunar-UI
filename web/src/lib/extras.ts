/**
 * Extras: one picture, one or two upscalers, no sampler.
 *
 * The request shape and the two dropdown lists are built here, away from the
 * DOM, because the interesting rules are all about what is *not* sent: a
 * scale-by job carries no width or height, a scale-to job carries no factor,
 * and neither carries a prompt, a seed or anything else the generation tabs
 * argue about.
 */

import type { NamedItem } from "./api";
import {
  DEFAULT_UPSCALE_SETTINGS,
  upscaleSizeLabel,
  type UpscaleSettings,
} from "./upscale";

/**
 * Extras asks for exactly the same pass the generation tabs now ask for, so
 * the knobs are the shared ones and nothing here re-declares them.
 */
export type ExtrasParams = UpscaleSettings;

export const DEFAULT_EXTRAS: ExtrasParams = { ...DEFAULT_UPSCALE_SETTINGS };

export const EXTRAS_RESIZE_MODES: { value: number; label: string }[] = [
  { value: 0, label: "Scale by" },
  { value: 1, label: "Scale to" },
];

export const SCALE_MIN = 1;
export const SCALE_MAX = 8;
export const SCALE_STEP = 0.05;
export const SIDE_MIN = 64;
export const SIDE_MAX = 8192;

/**
 * The three modes that need no model file on disk. Shown while the catalogue
 * has not arrived -- they are always available, so offering them is not a
 * guess, and an empty dropdown would make the tab look broken.
 */
export const PIXEL_UPSCALERS: NamedItem[] = [
  { id: "None", label: "None", kind: "pixel" },
  { id: "Lanczos", label: "Lanczos", kind: "pixel" },
  { id: "Nearest", label: "Nearest", kind: "pixel" },
];

/**
 * Extras has no VAE and no sampler, so the latent modes -- which resize a
 * latent and re-sample it -- cannot appear here at all. The backend refuses
 * them too; this only keeps them out of sight.
 */
export function upscalerOptions(items: NamedItem[]): { id: string; label: string }[] {
  const source = items.length ? items : PIXEL_UPSCALERS;
  return source
    .filter((item) => item.kind !== "latent")
    .map((item) => ({ id: item.id, label: item.label || item.id }));
}

/** The same list with "None" first, because that is Upscaler 2's default. */
export function upscaler2Options(items: NamedItem[]): { id: string; label: string }[] {
  const options = upscalerOptions(items);
  const none = options.filter((option) => option.id === "None");
  const rest = options.filter((option) => option.id !== "None");
  return [...(none.length ? none : [{ id: "None", label: "None" }]), ...rest];
}

/**
 * Assemble the body. Only the fields the chosen mode actually uses travel:
 * a stale width left behind on "Scale to" must not silently decide the size
 * of a "Scale by" job, and the backend's defaults are ours.
 */
export function buildExtrasBody(
  params: ExtrasParams,
  image: string,
): Record<string, unknown> {
  const body: Record<string, unknown> = {
    image,
    resize_mode: params.resize_mode,
    upscaler_1: params.upscaler_1,
    upscaler_2: params.upscaler_2,
    extras_upscaler_2_visibility: params.extras_upscaler_2_visibility,
  };

  if (params.resize_mode === 1) {
    body.upscaling_resize_w = params.upscaling_resize_w;
    body.upscaling_resize_h = params.upscaling_resize_h;
    body.upscaling_crop = params.upscaling_crop;
  } else {
    body.upscaling_resize = params.upscaling_resize;
    // The cap only means anything to a factor, so it travels with one.
    body.max_side = Math.round(params.max_side);
  }
  return body;
}

/**
 * "640 × 480", the size this job will produce, or null without a source. The
 * cap is applied here too, so the readout never promises a size the pass will
 * not reach.
 */
export const extrasSizeLabel = upscaleSizeLabel;
