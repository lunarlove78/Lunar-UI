import { applyNetworks } from "./networks";
import { buildUpscaleBody, type UpscaleParams } from "./upscale";

/**
 * One LoRA the bar is holding. The tag it writes is built from `stem`; `name`
 * is the server's own name for the file, which is what a card is matched by
 * because two folders may hold the same stem. The two texts ride along so the
 * bar can put them in the prompt without the card list being loaded.
 */
export interface LoraEntry {
  name: string;
  stem: string;
  weight: number;
  activation?: string;
  negative?: string;
}

/** One embedding the bar is holding, and which box it writes into. */
export interface EmbeddingEntry {
  name: string;
  stem: string;
  negative: boolean;
}

/** The txt2img request body, exactly the field names the backend takes. */
export interface Fields {
  prompt: string;
  negative_prompt: string;
  /**
   * The extra networks the bar is holding. Not request fields: they are
   * folded into the two prompts when a body is built, and stripped again.
   */
  loras: LoraEntry[];
  embeddings: EmbeddingEntry[];
  /**
   * The model, either a checkpoint name or `diffusion_models/<name>` for a
   * split diffusion model. See lib/modelref.ts.
   */
  checkpoint: string | null;
  /** Only used by a split diffusion model, which has no text encoder inside. */
  text_encoder: string;
  vae: string;
  sampler: string;
  scheduler: string;
  steps: number;
  cfg_scale: number;
  rescale_cfg: number;
  width: number;
  height: number;
  seed: number;
  subseed: number;
  subseed_strength: number;
  seed_resize_from_w: number;
  seed_resize_from_h: number;
  batch_size: number;
  batch_count: number;
  clip_skip: number;
  enable_hr: boolean;
  hr_upscaler: string;
  hr_steps: number;
  hr_denoising_strength: number;
  hr_scale: number;
  hr_resize_x: number;
  hr_resize_y: number;
  hr_checkpoint: string;
  hr_sampler: string;
  hr_scheduler: string;
  hr_cfg_scale: number;
  hr_rescale_cfg: number;
  hr_prompt: string;
  hr_negative_prompt: string;
  save: boolean;
}

export const DEFAULT_FIELDS: Fields = {
  prompt: "",
  negative_prompt: "",
  loras: [],
  embeddings: [],
  checkpoint: null,
  text_encoder: "",
  vae: "Automatic",
  sampler: "euler",
  scheduler: "normal",
  steps: 20,
  cfg_scale: 5,
  rescale_cfg: 0,
  width: 1024,
  height: 1024,
  seed: -1,
  subseed: -1,
  subseed_strength: 0,
  seed_resize_from_w: 0,
  seed_resize_from_h: 0,
  batch_size: 1,
  batch_count: 1,
  clip_skip: 2,
  enable_hr: false,
  hr_upscaler: "Latent",
  hr_steps: 0,
  hr_denoising_strength: 0.5,
  hr_scale: 2,
  hr_resize_x: 0,
  hr_resize_y: 0,
  hr_checkpoint: "",
  hr_sampler: "",
  hr_scheduler: "",
  hr_cfg_scale: 0,
  hr_rescale_cfg: -1,
  hr_prompt: "",
  hr_negative_prompt: "",
  save: true,
};

// ---------------------------------------------------------------------------
// the two lists, read back
//
// A preset written before the bar existed has neither key, and one hand-edited
// in user.yaml may have anything at all in them, so both are rebuilt entry by
// entry rather than trusted.
// ---------------------------------------------------------------------------
function text(source: Record<string, unknown>, key: string): string {
  const value = source[key];
  return typeof value === "string" ? value : "";
}

export function readLoras(raw: unknown): LoraEntry[] {
  if (!Array.isArray(raw)) return [];
  const out: LoraEntry[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const source = item as Record<string, unknown>;
    const stem = text(source, "stem") || text(source, "name");
    if (!stem) continue;
    const weight = source.weight;
    const entry: LoraEntry = {
      name: text(source, "name") || stem,
      stem,
      weight: typeof weight === "number" && Number.isFinite(weight) ? weight : 1,
    };
    if (text(source, "activation")) entry.activation = text(source, "activation");
    if (text(source, "negative")) entry.negative = text(source, "negative");
    out.push(entry);
  }
  return out;
}

export function readEmbeddings(raw: unknown): EmbeddingEntry[] {
  if (!Array.isArray(raw)) return [];
  const out: EmbeddingEntry[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const source = item as Record<string, unknown>;
    const stem = text(source, "stem") || text(source, "name");
    if (!stem) continue;
    out.push({
      name: text(source, "name") || stem,
      stem,
      negative: source.negative === true,
    });
  }
  return out;
}

/** Only the keys the extra-seed row reveals; used to decide if it opens. */
export const EXTRA_SEED_KEYS = [
  "subseed",
  "subseed_strength",
  "seed_resize_from_w",
  "seed_resize_from_h",
] as const;

/**
 * The seed group, which each generation tab keeps its own copy of: a seed you
 * pinned for a txt2img composition means nothing to a picture you are
 * repainting, so switching tabs must not carry it over.
 */
export const SEED_KEYS = [
  "seed",
  "subseed",
  "subseed_strength",
  "seed_resize_from_w",
  "seed_resize_from_h",
] as const;

export type SeedKey = (typeof SEED_KEYS)[number];
export type SeedState = Pick<Fields, SeedKey>;

export const DEFAULT_SEED: SeedState = {
  seed: -1,
  subseed: -1,
  subseed_strength: 0,
  seed_resize_from_w: 0,
  seed_resize_from_h: 0,
};

/** Lift the seed group out of a full form. */
export function seedOf(fields: Fields): SeedState {
  return {
    seed: fields.seed,
    subseed: fields.subseed,
    subseed_strength: fields.subseed_strength,
    seed_resize_from_w: fields.seed_resize_from_w,
    seed_resize_from_h: fields.seed_resize_from_h,
  };
}

export interface BodyOptions {
  /**
   * False means the Rescale CFG control is not on screen, so whatever the
   * form still remembers must not reach the job: 0 is its neutral value.
   */
  showRescaleCfg?: boolean;
  /**
   * The Upscale block for the tab asking. It travels whole, switch and all:
   * the backend reads `enabled` and a disabled block is how the form keeps
   * its settings without a second place to put them.
   */
  upscale?: UpscaleParams;
}

/**
 * The txt2img body. Built rather than posted straight from `fields` so the
 * one rule that depends on what is visible -- a hidden Rescale CFG sends 0 --
 * lives in one tested place, the same one img2img uses.
 */
export function buildTxt2ImgBody(fields: Fields, options: BodyOptions = {}): Record<string, unknown> {
  // The bar's two lists are state, not request fields: what they mean is the
  // tags and words they put in the prompts, and the backend never sees them.
  const body: Record<string, unknown> = { ...fields, ...applyNetworks(fields) };
  delete body.loras;
  delete body.embeddings;
  if (!options.showRescaleCfg) body.rescale_cfg = 0;
  if (options.upscale) body.upscale = buildUpscaleBody(options.upscale);
  return body;
}
