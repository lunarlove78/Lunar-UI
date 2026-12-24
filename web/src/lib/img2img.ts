/**
 * The img2img request body: txt2img's fields plus the picture to start from.
 *
 * Built here rather than inline in the store so the two shapes -- plain
 * img2img and inpainting -- can be tested without a browser. The rule the
 * tests pin down: the inpaint fields travel only with a mask, and an empty
 * mask makes the request plain img2img, which is exactly what the backend
 * does with a missing mask.
 */

import { buildTxt2ImgBody, type BodyOptions, type Fields, type SeedState } from "./fields";

export type Img2ImgMode = "img2img" | "inpaint";

/** How the output size is decided on the img2img tab. */
export type SizeMode = "to" | "by";

export const SIZE_MODES: { value: SizeMode; label: string }[] = [
  { value: "to", label: "Resize to" },
  { value: "by", label: "Resize by" },
];

/** Everything img2img adds to the shared form. */
export interface Img2ImgParams {
  denoising_strength: number;
  /** 0 just resize, 1 crop and resize, 2 resize and fill. */
  resize_mode: number;
  mask_blur: number;
  /** true inpaints everything the mask does NOT cover. */
  inpainting_mask_invert: boolean;
  /** 0 fill, 1 original, 2 latent noise, 3 latent nothing. */
  inpainting_fill: number;
  /** false whole picture, true only masked. */
  inpaint_full_res: boolean;
  inpaint_full_res_padding: number;
}

export const DEFAULT_IMG2IMG: Img2ImgParams = {
  denoising_strength: 0.75,
  resize_mode: 0,
  mask_blur: 4,
  inpainting_mask_invert: false,
  inpainting_fill: 1,
  inpaint_full_res: false,
  inpaint_full_res_padding: 32,
};

export const RESIZE_MODES: { value: number; label: string }[] = [
  { value: 0, label: "Just resize" },
  { value: 1, label: "Crop and resize" },
  { value: 2, label: "Resize and fill" },
];

export const MASK_MODES: { value: boolean; label: string }[] = [
  { value: false, label: "Inpaint masked" },
  { value: true, label: "Inpaint not masked" },
];

export const FILL_MODES: { value: number; label: string }[] = [
  { value: 0, label: "fill" },
  { value: 1, label: "original" },
  { value: 2, label: "latent noise" },
  { value: 3, label: "latent nothing" },
];

export const INPAINT_AREAS: { value: boolean; label: string }[] = [
  { value: false, label: "Whole picture" },
  { value: true, label: "Only masked" },
];

export interface BuildOptions extends BodyOptions {
  mode: Img2ImgMode;
  /** base64, with or without a data: prefix. */
  initImage: string;
  /** The painted mask as a PNG data URL, or null when nothing is painted. */
  mask?: string | null;
  /** img2img's own seed group, which is not the one in `fields`. */
  seed?: SeedState;
  /** The size "Resize by" worked out; absent leaves the form's width/height. */
  size?: { width: number; height: number } | null;
}

/**
 * Every hires. fix key. img2img has no second pass, so none of them travel:
 * a stale `enable_hr` from the txt2img tab must not upscale a repaint.
 */
const HIRES_KEYS = [
  "enable_hr",
  "hr_upscaler",
  "hr_steps",
  "hr_denoising_strength",
  "hr_scale",
  "hr_resize_x",
  "hr_resize_y",
  "hr_checkpoint",
  "hr_sampler",
  "hr_scheduler",
  "hr_cfg_scale",
  "hr_rescale_cfg",
  "hr_prompt",
  "hr_negative_prompt",
] as const;

/**
 * Assemble the body. `fields` goes over whole apart from the three groups
 * that are not shared: the seed (img2img keeps its own), the hires keys (it
 * has no second pass) and the size when "Resize by" is deciding it.
 */
export function buildImg2ImgBody(
  fields: Fields,
  params: Img2ImgParams,
  options: BuildOptions,
): Record<string, unknown> {
  const body: Record<string, unknown> = {
    ...buildTxt2ImgBody(fields, options),
    init_image: options.initImage,
    denoising_strength: params.denoising_strength,
    resize_mode: params.resize_mode,
  };

  for (const key of HIRES_KEYS) delete body[key];
  if (options.seed) Object.assign(body, options.seed);
  if (options.size) {
    body.width = options.size.width;
    body.height = options.size.height;
  }

  const mask = (options.mask ?? "").trim();
  // No mask means no inpainting, whichever sub-tab asked for the job. Sending
  // the inpaint knobs with nothing to apply them to would only be noise.
  if (options.mode !== "inpaint" || !mask) return body;

  body.mask = mask;
  body.mask_blur = params.mask_blur;
  body.inpainting_mask_invert = params.inpainting_mask_invert;
  body.inpainting_fill = params.inpainting_fill;
  body.inpaint_full_res = params.inpaint_full_res;
  body.inpaint_full_res_padding = params.inpaint_full_res_padding;
  return body;
}
