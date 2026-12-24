/**
 * What a saved generation preset contains, and how one is read back.
 *
 * A preset is one generation tab's form, frozen: the shared fields, that tab's
 * upscale block, the script axes, and on img2img the denoising knobs and how
 * the output size is decided. Never the source picture or the mask -- a
 * preset is a way of working, not a piece of work, and a data URL would blow
 * past any sane size cap anyway.
 *
 * Everything here is pure, so the round trip can be tested without a browser
 * and without the store. The store owns the signals; this module owns the
 * shape. Reading is deliberately forgiving: a preset written by an older
 * build, hand-edited in ``user.yaml``, or half the wrong type still has to
 * produce a usable form, so every part is merged onto the stock defaults and
 * anything unrecognised is dropped.
 */

import { DEFAULT_FIELDS, readEmbeddings, readLoras, type Fields } from "./fields";
import {
  DEFAULT_IMG2IMG,
  type Img2ImgMode,
  type Img2ImgParams,
  type SizeMode,
} from "./img2img";
import { mergeKnown } from "./persist";
import { readReference, type ReferenceSettings } from "./reference";
import { DEFAULT_UPSCALE, type UpscaleParams } from "./upscale";
import { normalizeXyz, type XyzState } from "./xyz";

/** The tabs that own a preset set. Extras has no form to save. */
export type PresetTab = "txt2img" | "img2img" | "inpaint";

export const PRESET_TABS: readonly PresetTab[] = ["txt2img", "img2img", "inpaint"];

/** Whether this tab carries the picture half of a snapshot. */
export function hasImg2ImgHalf(tab: PresetTab): boolean {
  return tab === "img2img" || tab === "inpaint";
}

/** The half of a snapshot the two picture tabs add. */
export interface Img2ImgSnapshot {
  params: Img2ImgParams;
  /**
   * Which of the two picture tabs this was saved from. The tab a preset is
   * loaded into decides the mode now, so this is written for the record and
   * read only so an older preset still round-trips.
   */
  mode: Img2ImgMode;
  sizeMode: SizeMode;
  scale: number;
}

/**
 * How tall each prompt box was left, in px. A box with nothing stored keeps
 * its stock row count, so an absent number is not the same as a small one.
 */
export interface PromptHeights {
  prompt?: number;
  negative_prompt?: number;
}

/** The range a stored height may be; anything finite outside it is pulled in. */
export const PROMPT_HEIGHT_MIN = 40;
export const PROMPT_HEIGHT_MAX = 1200;

/**
 * The part of a snapshot that is how the tab LOOKED rather than what it will
 * generate. Optional throughout: a preset written before it existed says
 * nothing about it, and nothing about it must reset anything.
 */
export interface GenUiSnapshot {
  promptHeights?: PromptHeights;
}

/** One tab's form, in the shape it is stored and sent in. */
export interface GenSnapshot {
  /** Bumped only if a stored preset would otherwise be misread. */
  v: 1;
  fields: Fields;
  upscale: UpscaleParams;
  xyz: XyzState;
  /** The Character reference settings, while that script is picked. Never its picture. */
  reference?: ReferenceSettings;
  /** Present on img2img presets only. */
  img2img?: Img2ImgSnapshot;
  ui?: GenUiSnapshot;
}

export const SNAPSHOT_VERSION = 1;

export const DEFAULT_IMG2IMG_SNAPSHOT: Img2ImgSnapshot = {
  params: { ...DEFAULT_IMG2IMG },
  mode: "img2img",
  sizeMode: "to",
  scale: 1,
};

/** What the store hands over to be frozen. */
export interface SnapshotInput {
  fields: Fields;
  upscale: UpscaleParams;
  xyz: XyzState;
  reference?: ReferenceSettings;
  img2img?: Img2ImgSnapshot;
  ui?: GenUiSnapshot;
}

/** The script state as this tab can run it: only txt2img takes a reference. */
function scriptFor(tab: PresetTab, raw: unknown): XyzState {
  const xyz = normalizeXyz(raw);
  return tab !== "txt2img" && xyz.script === "reference" ? { ...xyz, script: "none" } : xyz;
}

/**
 * Freeze one tab's form. The picture half travels on img2img and Inpaint
 * presets only: applying a txt2img preset must not silently reset a denoising
 * strength the other tabs never showed you.
 */
export function buildSnapshot(tab: PresetTab, input: SnapshotInput): GenSnapshot {
  const snapshot: GenSnapshot = {
    v: SNAPSHOT_VERSION,
    fields: {
      ...input.fields,
      loras: input.fields.loras.map((entry) => ({ ...entry })),
      embeddings: input.fields.embeddings.map((entry) => ({ ...entry })),
    },
    upscale: { ...input.upscale },
    xyz: scriptFor(tab, input.xyz),
  };
  if (input.reference && snapshot.xyz.script === "reference") {
    snapshot.reference = readReference(input.reference);
  }
  if (hasImg2ImgHalf(tab)) {
    const source = input.img2img ?? DEFAULT_IMG2IMG_SNAPSHOT;
    snapshot.img2img = {
      params: { ...source.params },
      // The tab is the mode: a preset saved on Inpaint says so, whatever the
      // caller happened to hand over.
      mode: tab === "inpaint" ? "inpaint" : "img2img",
      sizeMode: source.sizeMode,
      scale: source.scale,
    };
  }
  // nothing dragged, nothing written: an absent block reads as "leave it alone"
  const heights = input.ui?.promptHeights;
  if (heights && (heights.prompt !== undefined || heights.negative_prompt !== undefined)) {
    snapshot.ui = { promptHeights: { ...heights } };
  }
  return snapshot;
}

function part(raw: unknown, key: string): unknown {
  if (!raw || typeof raw !== "object") return null;
  return (raw as Record<string, unknown>)[key];
}

function readImg2Img(raw: unknown): Img2ImgSnapshot {
  const mode = part(raw, "mode");
  const sizeMode = part(raw, "sizeMode");
  const scale = part(raw, "scale");
  return {
    params: mergeKnown(DEFAULT_IMG2IMG, part(raw, "params")),
    mode: mode === "inpaint" ? "inpaint" : "img2img",
    sizeMode: sizeMode === "by" ? "by" : "to",
    scale: typeof scale === "number" && Number.isFinite(scale) && scale > 0 ? scale : 1,
  };
}

/** One stored height, pulled into range. Anything but a real number is dropped. */
function readHeight(value: unknown): number | undefined {
  if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  return Math.round(Math.min(PROMPT_HEIGHT_MAX, Math.max(PROMPT_HEIGHT_MIN, value)));
}

/** The prompt-box heights a stored preset holds, or nothing if it holds none. */
export function readPromptHeights(raw: unknown): PromptHeights | undefined {
  const prompt = readHeight(part(raw, "prompt"));
  const negative = readHeight(part(raw, "negative_prompt"));
  if (prompt === undefined && negative === undefined) return undefined;
  const out: PromptHeights = {};
  if (prompt !== undefined) out.prompt = prompt;
  if (negative !== undefined) out.negative_prompt = negative;
  return out;
}

/**
 * Read anything at all back as a usable snapshot. Missing parts come from the
 * stock defaults, unknown keys and wrong types are dropped, and the picture
 * half is only filled in for the tabs that have one.
 */
export function readSnapshot(tab: PresetTab, raw: unknown): GenSnapshot {
  // `mergeKnown` only checks that a value is the right sort of thing, which
  // for the two lists means "an object": their entries are rebuilt one by one.
  const saved = part(raw, "fields");
  const fields = mergeKnown(DEFAULT_FIELDS, saved);
  fields.loras = readLoras(part(saved, "loras"));
  fields.embeddings = readEmbeddings(part(saved, "embeddings"));

  const snapshot: GenSnapshot = {
    v: SNAPSHOT_VERSION,
    fields,
    upscale: mergeKnown(DEFAULT_UPSCALE, part(raw, "upscale")),
    xyz: scriptFor(tab, part(raw, "xyz")),
  };
  const reference = part(raw, "reference");
  if (reference && snapshot.xyz.script === "reference") snapshot.reference = readReference(reference);
  if (hasImg2ImgHalf(tab)) snapshot.img2img = readImg2Img(part(raw, "img2img"));
  const heights = readPromptHeights(part(part(raw, "ui"), "promptHeights"));
  if (heights) snapshot.ui = { promptHeights: heights };
  return snapshot;
}
