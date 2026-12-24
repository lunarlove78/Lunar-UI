/**
 * How one string names either kind of model.
 *
 * A checkpoint carries its UNet, text encoder and VAE in one file. A *split*
 * diffusion model is the UNet alone and needs a text encoder and a VAE picked
 * beside it. Both appear in the same dropdown and travel in the same
 * `checkpoint` field of every job, preset and infotext, so they are told apart
 * by a prefix: a plain name is a checkpoint, `diffusion_models/<name>` is a
 * split diffusion model. `lunar/engine/models.py` reads exactly the same rule
 * (`DIFFUSION_PREFIX`, `split_model_ref`) at the other end.
 *
 * The one ambiguous case is a checkpoint really sitting in a subfolder called
 * `diffusion_models`; the backend documents the same caveat.
 */

export const DIFFUSION_PREFIX = "diffusion_models/";

export function isDiffusionRef(name: string | null | undefined): boolean {
  return typeof name === "string" && name.startsWith(DIFFUSION_PREFIX);
}

/** The name without the prefix, which is what the file is called on disk. */
export function bareModelName(name: string | null | undefined): string {
  if (!name) return "";
  return isDiffusionRef(name) ? name.slice(DIFFUSION_PREFIX.length) : name;
}

/** The listed name for a diffusion model file. Adding the prefix twice is not a thing. */
export function diffusionRef(name: string): string {
  return isDiffusionRef(name) ? name : DIFFUSION_PREFIX + name;
}

export interface ModelOption {
  id: string;
  label: string;
}

/**
 * The checkpoint dropdown: every checkpoint, then every diffusion model. The
 * second group is labelled so the two can never be confused for one another,
 * and its ids carry the prefix.
 */
export function modelOptions(checkpoints: string[], diffusion: string[]): ModelOption[] {
  const out: ModelOption[] = checkpoints.map((name) => ({ id: name, label: name }));
  for (const name of diffusion) {
    out.push({ id: diffusionRef(name), label: `${name} · diffusion model` });
  }
  return out;
}

/** Every name the dropdown can hold, for resolving one out of an infotext. */
export function modelRefs(checkpoints: string[], diffusion: string[]): string[] {
  return [...checkpoints, ...diffusion.map(diffusionRef)];
}
