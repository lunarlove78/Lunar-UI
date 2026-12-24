/**
 * `/api/infotext/parse` answers in the engine's own vocabulary, which is NOT
 * the txt2img request vocabulary: it says `denoising_strength` where the
 * request says `hr_denoising_strength`, `model` where the request says
 * `checkpoint`, and it writes sampler/scheduler as A1111 display names rather
 * than comfy ids. This module is the translation, kept pure so it is testable.
 */

import type { Fields } from "./fields";
import { modelRefs } from "./modelref";

export interface NamedItem {
  id: string;
  label: string;
}

/** engine parse key -> txt2img request field */
export const RENAMED: Record<string, keyof Fields> = {
  model: "checkpoint",
  denoising_strength: "hr_denoising_strength",
  hires_upscale: "hr_scale",
  hires_steps: "hr_steps",
  hires_upscaler: "hr_upscaler",
  hires_resize_x: "hr_resize_x",
  hires_resize_y: "hr_resize_y",
  hires_cfg_scale: "hr_cfg_scale",
  hires_checkpoint: "hr_checkpoint",
  hires_sampler: "hr_sampler",
  hires_prompt: "hr_prompt",
  hires_negative_prompt: "hr_negative_prompt",
};

/** Keys whose name already matches the request body. */
const PASSTHROUGH = new Set<keyof Fields>([
  "prompt",
  "negative_prompt",
  "vae",
  "steps",
  "cfg_scale",
  "rescale_cfg",
  "width",
  "height",
  "seed",
  "subseed",
  "subseed_strength",
  "seed_resize_from_w",
  "seed_resize_from_h",
  "clip_skip",
]);

/**
 * The parsed keys that name a seed, in the vocabulary `/api/infotext/parse`
 * answers in. Every tab keeps its own seed, so a picture handed to img2img or
 * Inpaint brings its settings and leaves these behind.
 */
export const SEED_KEYS: readonly string[] = [
  "seed",
  "subseed",
  "subseed_strength",
  "seed_resize_from",
  "seed_resize_from_w",
  "seed_resize_from_h",
  "variation_seed",
  "variation_seed_strength",
];

/** The same parsed params with every seed key dropped. The input is untouched. */
export function withoutSeeds(params: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(params)) {
    if (SEED_KEYS.includes(key)) continue;
    out[key] = value;
  }
  return out;
}

/** Parsed keys that describe the image, not the request. Dropped. */
const IGNORED = new Set([
  "extra",
  "model_hash",
  "lora_hashes",
  "app_version",
  "rng",
  "ensd",
  "emphasis",
]);

const HR_TRIGGERS = new Set([
  "hr_scale",
  "hr_steps",
  "hr_upscaler",
  "hr_resize_x",
  "hr_resize_y",
  "hr_cfg_scale",
  "hr_checkpoint",
  "hr_sampler",
  "hr_prompt",
  "hr_negative_prompt",
]);

/**
 * Resolve an A1111 display name ("DPM++ 2M") back to the comfy id the request
 * needs ("dpmpp_2m"). An id that is already an id passes straight through; a
 * name nothing matches is dropped rather than sent as a bad value.
 */
export function resolveNamed(value: string, items: NamedItem[]): string | null {
  const wanted = value.trim().toLowerCase();
  if (!wanted) return null;
  for (const item of items) if (item.id.toLowerCase() === wanted) return item.id;
  for (const item of items) if (item.label.toLowerCase() === wanted) return item.id;
  return null;
}

/** Match "sdxl/foo" against a checkpoint list that holds "sdxl/foo.safetensors". */
export function resolveFile(value: string, names: string[]): string | null {
  const wanted = value.trim().toLowerCase();
  if (!wanted) return null;
  const stem = (name: string) => name.replace(/\.[^./\\]+$/, "").toLowerCase();
  const base = (name: string) => stem(name).split(/[/\\]/).pop() || "";
  for (const name of names) if (name.toLowerCase() === wanted) return name;
  for (const name of names) if (stem(name) === wanted) return name;
  for (const name of names) if (base(name) === wanted) return name;
  return null;
}

export interface ResolveLists {
  samplers: NamedItem[];
  schedulers: NamedItem[];
  checkpoints: string[];
  /**
   * Split diffusion models, bare names. A model is resolved against these too,
   * so an infotext written by one restores to the right dropdown entry rather
   * than being dropped. Absent means "none installed".
   */
  diffusionModels?: string[];
  /** Standalone text encoders, for the `Text encoder` key. */
  textEncoders?: string[];
}

/**
 * Turn one `/api/infotext/parse` result into the subset of txt2img fields it
 * actually describes. Anything the parse did not mention is left alone by the
 * caller, so pasting a short infotext does not reset the whole form.
 */
export function paramsToFields(
  params: Record<string, unknown>,
  lists: ResolveLists,
): Partial<Fields> {
  const out: Partial<Fields> = {};
  let sawHires = false;

  for (const [key, value] of Object.entries(params)) {
    if (IGNORED.has(key) || value === null || value === undefined) continue;

    if (key === "sampler" || key === "hires_sampler") {
      const id = resolveNamed(String(value), lists.samplers);
      if (id) out[key === "sampler" ? "sampler" : "hr_sampler"] = id;
      if (key === "hires_sampler") sawHires = true;
      continue;
    }
    if (key === "scheduler") {
      const id = resolveNamed(String(value), lists.schedulers);
      if (id) out.scheduler = id;
      continue;
    }
    if (key === "text_encoder") {
      const name = resolveFile(String(value), lists.textEncoders ?? []);
      if (name) out.text_encoder = name;
      continue;
    }
    if (key === "model" || key === "hires_checkpoint") {
      // The main model may be either kind, since either can have written the
      // picture. The hires pass loads a second *checkpoint* and nothing else,
      // so that one is resolved against the checkpoints alone.
      const names =
        key === "model"
          ? modelRefs(lists.checkpoints, lists.diffusionModels ?? [])
          : lists.checkpoints;
      const name = resolveFile(String(value), names);
      if (!name) continue;
      if (key === "model") out.checkpoint = name;
      else {
        out.hr_checkpoint = name;
        sawHires = true;
      }
      continue;
    }

    const field = (RENAMED[key] ?? (PASSTHROUGH.has(key as keyof Fields) ? key : null)) as
      | keyof Fields
      | null;
    if (!field) continue;
    if (HR_TRIGGERS.has(field)) sawHires = true;
    (out as Record<string, unknown>)[field] = value;
  }

  // In a txt2img infotext every one of these keys can only have come from a
  // hires pass, so seeing any of them opens the accordion. A bare "Denoising
  // strength" is not one: an img2img picture writes it too, so on its own it
  // is dropped rather than leaked into the hires denoise field.
  if (sawHires) out.enable_hr = true;
  else delete out.hr_denoising_strength;
  return out;
}

/**
 * An infotext as the three things it is written as: the prompt, the negative
 * prompt, and the line of parameters. Read straight off the text, so a viewer
 * can show all three the moment it has the text, before any parse comes back.
 *
 * The parameters are the last line that starts `Steps:`, the way A1111 writes
 * it; everything before it is the prompts, split at `Negative prompt:`.
 */
export function splitInfotext(text: string): {
  positive: string;
  negative: string;
  params: string;
} {
  const lines = (text ?? "").replace(/\r\n?/g, "\n").split("\n");
  let cut = lines.length;
  for (let index = lines.length - 1; index >= 0; index -= 1) {
    if (lines[index].trimStart().startsWith("Steps:")) {
      cut = index;
      break;
    }
  }
  const params = lines.slice(cut).join("\n").trim();
  const head = lines.slice(0, cut);
  const split = head.findIndex((line) => line.trimStart().startsWith("Negative prompt:"));
  if (split < 0) return { positive: head.join("\n").trim(), negative: "", params };
  const negative = [head[split].trimStart().slice("Negative prompt:".length), ...head.slice(split + 1)]
    .join("\n")
    .trim();
  return { positive: head.slice(0, split).join("\n").trim(), negative, params };
}
