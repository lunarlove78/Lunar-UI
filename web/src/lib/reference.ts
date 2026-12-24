/**
 * The Character reference script: its settings, and what it adds to a txt2img
 * request.
 *
 * The settings are a way of working and travel in a preset. The picture, and
 * the box drawn on it, are a piece of work and never do.
 */

import { mergeKnown } from "./persist";

export interface ReferenceSettings {
  /** One of MEDIA: the drawing style asked for in the prompt. */
  medium: string;
  character: number;
  style: number;
  color: number;
  /** How far into the first pass the reference stays out of it, 0 to 0.8. */
  start: number;
  layout: number;
  /** Boxed details may appear anywhere (Free) or stay where they are (Fixed). */
  follow: boolean;
  detail: number;
}

/** Left, top, right, bottom of the picture, each 0 to 1. */
export type ReferenceBox = [number, number, number, number];

export const DEFAULT_REFERENCE: ReferenceSettings = {
  medium: "prompt",
  character: 0.95,
  style: 0.25,
  color: 0.12,
  start: 0,
  layout: 0,
  follow: true,
  detail: 0.9,
};

const MAXIMUM = { character: 1, style: 1, color: 1, start: 0.8, layout: 0.6, detail: 1 };

export interface Medium {
  id: string;
  label: string;
  /** Put in front of the prompt. None for the prompt's own style. */
  tags: string;
  strength: number;
}

export const MEDIA: Medium[] = [
  { id: "prompt", label: "Use my prompt", tags: "", strength: 0.95 },
  { id: "toon", label: "Flat cartoon", tags: "(flat color:1.4), (vector art:1.35), cartoon, thick outlines, simple shading, 2d", strength: 0.68 },
  { id: "watercolor", label: "Watercolor", tags: "(watercolor painting:1.45), traditional media, wet on wet, paper texture, loose brushstrokes", strength: 0.68 },
  { id: "ink", label: "Ink and cel shading", tags: "(ink drawing:1.5), (bold outlines:1.3), high contrast, halftone, cel shading, 2d", strength: 0.5 },
  { id: "sketch", label: "Colored pencil", tags: "(colored pencil \\(medium\\):1.45), (sketch:1.35), hatching, visible pencil strokes, traditional media, white background", strength: 0.5 },
  { id: "anime", label: "Anime sunset", tags: "(anime screencap:1.4), thin lineart, cel shading, 2d, sunset, warm rim light", strength: 0.5 },
  { id: "gouache", label: "Gouache sunset", tags: "(gouache painting:1.5), painterly, visible brushstrokes, impasto, sunset, warm colors", strength: 0.5 },
];

/** What a drawn style asks the model to stay away from. */
const AGAINST_3D = "(3d:1.5), render, source filmmaker, realistic, photorealistic, glossy, depth of field";

/** Ready-made strengths. Each names only the knobs it sets. */
export const STRENGTHS: { value: string; label: string; set: Partial<ReferenceSettings> }[] = [
  { value: "closer", label: "Closer match", set: { medium: "prompt", character: 0.95, style: 0.25, color: 0.12, start: 0 } },
  { value: "balanced", label: "Balanced", set: { medium: "prompt", character: 0.75, style: 0.3, color: 0.16, start: 0.04 } },
  { value: "pose", label: "Pose first", set: { medium: "prompt", character: 0.65, style: 0.3, color: 0.12, start: 0.25 } },
  {
    value: "expression",
    label: "New expression",
    set: { medium: "prompt", character: 0.88, style: 0.18, color: 0, start: 0.08, layout: 0, detail: 0.94, follow: true },
  },
];

/** The ready-made strength the settings match, or "" once a knob was moved. */
export function strengthOf(settings: ReferenceSettings): string {
  const same = STRENGTHS.find(({ set }) =>
    Object.entries(set).every(([key, value]) => settings[key as keyof ReferenceSettings] === value));
  return same?.value ?? "";
}

/** What picking a drawing style sets: the style, and strengths that leave it room. */
export function withMedium(id: string): Partial<ReferenceSettings> {
  const medium = MEDIA.find((item) => item.id === id);
  if (!medium) return {};
  const drawn = medium.tags !== "";
  return { medium: id, character: medium.strength, style: drawn ? 0 : 0.25, color: drawn ? 0.08 : 0.12, start: 0 };
}

/** Settings out of a preset: known keys only, every number inside its range. */
export function readReference(raw: unknown): ReferenceSettings {
  const out = mergeKnown(DEFAULT_REFERENCE, raw);
  for (const key of Object.keys(MAXIMUM) as (keyof typeof MAXIMUM)[]) {
    const value = out[key];
    out[key] = Number.isFinite(value) ? Math.min(MAXIMUM[key], Math.max(0, value)) : DEFAULT_REFERENCE[key];
  }
  if (!MEDIA.some((item) => item.id === out.medium)) out.medium = DEFAULT_REFERENCE.medium;
  if (typeof out.follow !== "boolean") out.follow = DEFAULT_REFERENCE.follow;
  return out;
}

/** A box from two corners, or null when the drag was too small to mean one. */
export function boxFrom(a: [number, number], b: [number, number]): ReferenceBox | null {
  const clamp = (value: number) => Math.min(1, Math.max(0, value));
  const [ax, ay, bx, by] = [clamp(a[0]), clamp(a[1]), clamp(b[0]), clamp(b[1])];
  if (Math.abs(ax - bx) < 0.015 || Math.abs(ay - by) < 0.015) return null;
  return [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)];
}

/** The txt2img body with the reference on it. The body handed in is not changed. */
export function withReference(
  body: Record<string, unknown>,
  settings: ReferenceSettings,
  image: string,
  box: ReferenceBox | null,
): Record<string, unknown> {
  const tags = MEDIA.find((item) => item.id === settings.medium)?.tags;
  const join = (...parts: unknown[]) => parts.filter(Boolean).join(", ");
  return {
    ...body,
    ...(tags
      ? { prompt: join(tags, body.prompt), negative_prompt: join(body.negative_prompt, AGAINST_3D) }
      : {}),
    reference_image: image,
    reference_medium: settings.medium,
    reference_character: settings.character,
    reference_style: settings.style,
    reference_color: settings.color,
    reference_start: settings.start,
    reference_layout: settings.layout,
    reference_follow: settings.follow,
    reference_detail: box ? settings.detail : 0,
    reference_box: box,
  };
}
