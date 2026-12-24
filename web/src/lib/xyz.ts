/**
 * The X/Y/Z plot script: what each axis can vary, how its value list is
 * written, and what the server is handed.
 *
 * Everything here is pure. The axis list, the value grammar and the cell
 * count are the same three things the backend enforces, so the form can say
 * "12 images" -- or exactly which axis is wrong -- before anything is posted.
 * A plot is expensive; finding out at the server is the wrong time.
 */

import type { LoraEntry } from "./fields";
import { loraKey } from "./networks";

/** Which generation tab a job belongs to. */
export type XyzMode = "txt2img" | "img2img";

export type AxisKind = "none" | "int" | "float" | "enum" | "text";

/** Which catalogue an enum axis picks its values out of. */
export type EnumSource =
  | "samplers"
  | "schedulers"
  | "checkpoints"
  | "vaes"
  | "upscalers"
  | "loras";

export interface AxisDef {
  id: string;
  label: string;
  kind: AxisKind;
  /** Set when the axis exists on one tab only. */
  only?: XyzMode;
  source?: EnumSource;
  /** -1 is a value in its own right, not a range and not out of bounds. */
  minusOne?: boolean;
}

/** No plot may be larger than this, however the axes multiply out. */
export const MAX_CELLS = 400;

/**
 * Every axis, in the order the picker offers them. The ids are the contract
 * with the server; the labels are the only thing on screen.
 */
export const AXES: readonly AxisDef[] = [
  { id: "none", label: "Nothing", kind: "none" },
  { id: "seed", label: "Seed", kind: "int", minusOne: true },
  { id: "steps", label: "Steps", kind: "int" },
  { id: "cfg_scale", label: "CFG scale", kind: "float" },
  { id: "rescale_cfg", label: "Rescale CFG", kind: "float" },
  { id: "sampler", label: "Sampler", kind: "enum", source: "samplers" },
  { id: "scheduler", label: "Scheduler", kind: "enum", source: "schedulers" },
  { id: "checkpoint", label: "Checkpoint", kind: "enum", source: "checkpoints" },
  { id: "vae", label: "VAE", kind: "enum", source: "vaes" },
  { id: "clip_skip", label: "Clip skip", kind: "int" },
  { id: "prompt_sr", label: "Prompt S/R", kind: "text" },
  { id: "lora", label: "LoRA", kind: "enum", source: "loras" },
  { id: "lora_weight", label: "LoRA weight", kind: "float" },
  { id: "lora_weight_tab", label: "LoRA weight (tab)", kind: "float" },
  { id: "width", label: "Width", kind: "int" },
  { id: "height", label: "Height", kind: "int" },
  { id: "subseed", label: "Var. seed", kind: "int", minusOne: true },
  { id: "subseed_strength", label: "Var. strength", kind: "float" },
  { id: "hr_steps", label: "Hires steps", kind: "int", only: "txt2img" },
  { id: "hr_denoising_strength", label: "Hires denoising", kind: "float", only: "txt2img" },
  { id: "hr_scale", label: "Hires scale", kind: "float", only: "txt2img" },
  { id: "hr_upscaler", label: "Hires upscaler", kind: "enum", source: "upscalers", only: "txt2img" },
  { id: "denoising_strength", label: "Denoising", kind: "float", only: "img2img" },
];

const BY_ID = new Map(AXES.map((axis) => [axis.id, axis]));

export function axisById(id: string): AxisDef | undefined {
  return BY_ID.get(id);
}

/** The axes offered on one tab: everything shared, plus that tab's own. */
export function axesFor(mode: XyzMode): AxisDef[] {
  return AXES.filter((axis) => !axis.only || axis.only === mode);
}

// ---------------------------------------------------------------------------
// the value list
// ---------------------------------------------------------------------------

/**
 * Split on commas, CSV style: a comma inside double quotes belongs to the
 * value, and a doubled quote is one literal quote. Blanks are dropped, so a
 * trailing comma is not an empty cell.
 */
export function splitValues(raw: string): string[] {
  const out: string[] = [];
  let current = "";
  let quoted = false;

  for (let i = 0; i < raw.length; i += 1) {
    const char = raw[i];
    if (quoted) {
      if (char !== '"') current += char;
      else if (raw[i + 1] === '"') {
        current += '"';
        i += 1;
      } else quoted = false;
    } else if (char === '"') {
      quoted = true;
    } else if (char === ",") {
      out.push(current);
      current = "";
    } else {
      current += char;
    }
  }
  out.push(current);

  return out.map((value) => value.trim()).filter((value) => value.length > 0);
}

/** The inverse, for the fill button: quote only what would otherwise split. */
export function quoteValue(value: string): string {
  return /[",]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
}

/** Comma-join a list of option labels into a value string. */
export function joinValues(values: readonly string[]): string {
  return values.map(quoteValue).join(", ");
}

export type ParseResult =
  | { ok: true; values: (string | number)[] }
  | { ok: false; error: string };

const INT = "[+-]?\\d+";
const FLOAT = "[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)";

function ranges(kind: "int" | "float") {
  const n = kind === "int" ? INT : FLOAT;
  return {
    count: new RegExp(`^(${n})\\s*-\\s*(${n})\\s*\\[\\s*(\\d+)\\s*\\]$`),
    step: new RegExp(`^(${n})\\s*-\\s*(${n})\\s*\\(\\s*([+-]\\s*(?:\\d+(?:\\.\\d*)?|\\.\\d+))\\s*\\)$`),
    plain: new RegExp(`^(${n})\\s*-\\s*(${n})$`),
    lone: new RegExp(`^${n}$`),
  };
}

/** Kill the float noise a repeated addition leaves behind. */
function tidy(value: number): number {
  return Math.round(value * 1e8) / 1e8;
}

function fixed(value: number, kind: "int" | "float"): number {
  return kind === "int" ? Math.round(value) : tidy(value);
}

function expandNumeric(token: string, kind: "int" | "float"): ParseResult {
  const pattern = ranges(kind);

  // A lone number wins over every range shape, so `-1` is the value -1.
  if (pattern.lone.test(token)) {
    return { ok: true, values: [fixed(Number(token), kind)] };
  }

  const counted = pattern.count.exec(token);
  if (counted) {
    const start = Number(counted[1]);
    const end = Number(counted[2]);
    const steps = Number(counted[3]);
    if (steps < 1) return { ok: false, error: `"${token}" asks for no values` };
    if (steps > MAX_CELLS) {
      return { ok: false, error: `"${token}" makes ${steps} values (${MAX_CELLS} is the most)` };
    }
    if (steps === 1) return { ok: true, values: [fixed(start, kind)] };
    const gap = (end - start) / (steps - 1);
    const values: number[] = [];
    for (let i = 0; i < steps; i += 1) values.push(fixed(start + gap * i, kind));
    return { ok: true, values };
  }

  const stepped = pattern.step.exec(token);
  const plain = stepped ? null : pattern.plain.exec(token);
  const match = stepped ?? plain;
  if (!match) {
    return { ok: false, error: `"${token}" is not a ${kind === "int" ? "whole number" : "number"}` };
  }

  const start = Number(match[1]);
  const end = Number(match[2]);
  let step: number;
  if (stepped) {
    step = Number(match[3].replace(/\s+/g, ""));
    if (step === 0) return { ok: false, error: `"${token}" steps by zero` };
    if (step > 0 && end < start) {
      return { ok: false, error: `"${token}" counts up but ends below where it starts` };
    }
    if (step < 0 && end > start) {
      return { ok: false, error: `"${token}" counts down but ends above where it starts` };
    }
  } else {
    step = end >= start ? 1 : -1;
  }

  const values: number[] = [];
  const count = Math.floor(tidy(Math.abs(end - start) / Math.abs(step))) + 1;
  if (count > MAX_CELLS) {
    return { ok: false, error: `"${token}" makes ${count} values (${MAX_CELLS} is the most)` };
  }
  for (let i = 0; i < count; i += 1) values.push(fixed(start + step * i, kind));
  return { ok: true, values };
}

/** The catalogue an enum axis matches against, already flattened. */
export type EnumList = readonly { id: string; label: string }[];

export interface XyzContext {
  mode: XyzMode;
  prompt: string;
  negative: string;
  /** Stems of the bar's LoRAs, which reach the engine as tags in the prompt. */
  loras?: readonly string[];
  /** Missing or empty means the catalogue has not arrived; nothing is judged. */
  enums: Partial<Record<EnumSource, EnumList>>;
}

/** The LoRA axis's baseline: the cell with none of them. */
export const NO_LORA = "None";

/**
 * A LoRA is matched by stem, not by name: the catalogue holds relative paths
 * with an extension and a plot is written the way a tag is, so `style/foo`,
 * `foo.safetensors` and `foo` all have to find the same file.
 */
function matchLora(token: string, options: EnumList): string | null {
  if (token.toLowerCase() === NO_LORA.toLowerCase()) return NO_LORA;
  const wanted = loraKey(token);
  for (const option of options) {
    if (loraKey(option.id) === wanted || loraKey(option.label) === wanted) return option.label;
  }
  return null;
}

function matchEnum(token: string, options: EnumList): string | null {
  const wanted = token.toLowerCase();
  for (const option of options) {
    if (option.id.toLowerCase() === wanted || option.label.toLowerCase() === wanted) {
      return option.label;
    }
  }
  return null;
}

/**
 * Read one axis's value box. Numbers expand their ranges, enums are matched
 * against the live catalogue, and Prompt S/R takes the words as typed.
 */
export function parseValues(
  type: string,
  raw: string,
  context?: Pick<XyzContext, "enums">,
): ParseResult {
  const axis = axisById(type);
  if (!axis) return { ok: false, error: `there is no "${type}" axis` };
  if (axis.kind === "none") return { ok: true, values: [] };

  const tokens = splitValues(raw);
  if (!tokens.length) return { ok: false, error: "add at least one value" };

  if (axis.kind === "text") return { ok: true, values: tokens };

  if (axis.kind === "enum") {
    const options = (axis.source && context?.enums?.[axis.source]) ?? [];
    // An empty catalogue means the worker is still booting, not that every
    // value is wrong: the same rule the dropdowns follow.
    if (!options.length) return { ok: true, values: tokens };
    const values: string[] = [];
    for (const token of tokens) {
      const found = axis.id === "lora" ? matchLora(token, options) : matchEnum(token, options);
      if (found === null) return { ok: false, error: `no ${axis.label.toLowerCase()} called "${token}"` };
      values.push(found);
    }
    return { ok: true, values };
  }

  const values: (string | number)[] = [];
  for (const token of tokens) {
    const expanded = expandNumeric(token, axis.kind);
    if (!expanded.ok) return expanded;
    values.push(...expanded.values);
    if (values.length > MAX_CELLS) {
      return { ok: false, error: `that is ${values.length}+ values (${MAX_CELLS} is the most)` };
    }
  }
  return { ok: true, values };
}

// ---------------------------------------------------------------------------
// the form's state
// ---------------------------------------------------------------------------

export interface AxisState {
  type: string;
  values: string;
}

export interface XyzOptions {
  draw_legend: boolean;
  /**
   * False -- the default -- gives every cell the same seed when the seed is
   * random, which is the only way a comparison means anything.
   */
  keep_random_seeds: boolean;
  save_cells: boolean;
  include_subgrids: boolean;
}

export interface XyzState {
  /** Which script is picked. The character reference keeps its own settings. */
  script: "none" | "xyz" | "reference";
  x: AxisState;
  y: AxisState;
  z: AxisState;
  options: XyzOptions;
  /**
   * The weight a bar LoRA is given inside the plot and nowhere else, by stem.
   * Only the LoRAs no axis names can have one: the rest are the plot's own
   * variable, and a second weight for them would be a second answer.
   */
  loraWeights: Record<string, number>;
  /** The weight assigned to each LoRA selected by a LoRA axis. */
  loraAxisWeight: number;
}

export type AxisName = "x" | "y" | "z";

export const AXIS_NAMES: readonly AxisName[] = ["x", "y", "z"];

/**
 * What each axis is called on screen. The letters stay the contract with the
 * server and the shape of this state; nothing reads X, Y or Z to a user, who
 * has no reason to know which way Z runs. Z is the grid the other two make,
 * repeated: a second row of columns rather than a third dimension.
 */
export const AXIS_LABELS: Record<AxisName, string> = {
  x: "Horizontal",
  y: "Vertical",
  z: "Grouped horizontal",
};

/** The same three, short enough to sit on a swap button's face. */
export const AXIS_SHORT: Record<AxisName, string> = { x: "H", y: "V", z: "G" };

export const DEFAULT_XYZ: XyzState = {
  script: "none",
  // The two axes a plot almost always starts from, so a fresh form is one
  // typed value away from a grid rather than three dropdowns away.
  x: { type: "prompt_sr", values: "" },
  y: { type: "seed", values: "" },
  z: { type: "none", values: "" },
  options: {
    draw_legend: true,
    keep_random_seeds: false,
    save_cells: true,
    include_subgrids: false,
  },
  loraWeights: {},
  loraAxisWeight: 1,
};

function axisState(raw: unknown): AxisState {
  const source = (raw ?? {}) as Record<string, unknown>;
  const type = typeof source.type === "string" && BY_ID.has(source.type) ? source.type : "none";
  return { type, values: typeof source.values === "string" ? source.values : "" };
}

/** Rebuild the state out of whatever localStorage held, keeping nothing odd. */
export function normalizeXyz(raw: unknown): XyzState {
  if (!raw || typeof raw !== "object") return structuredXyz(DEFAULT_XYZ);
  const source = raw as Record<string, unknown>;
  const savedOptions = (source.options ?? {}) as Record<string, unknown>;
  const options = { ...DEFAULT_XYZ.options };
  for (const key of Object.keys(options) as (keyof XyzOptions)[]) {
    if (typeof savedOptions[key] === "boolean") options[key] = savedOptions[key] as boolean;
  }
  return {
    script: source.script === "xyz" || source.script === "reference" ? source.script : "none",
    x: axisState(source.x),
    y: axisState(source.y),
    z: axisState(source.z),
    options,
    loraWeights: loraWeightsOf(source.loraWeights),
    loraAxisWeight: loraAxisWeightOf(source.loraAxisWeight),
  };
}

function loraAxisWeightOf(raw: unknown): number {
  return typeof raw === "number" && Number.isFinite(raw)
    ? Math.min(5, Math.max(-5, raw))
    : 1;
}

/** A state saved before plot weights existed has none; nor has a junk one. */
function loraWeightsOf(raw: unknown): Record<string, number> {
  if (!raw || typeof raw !== "object") return {};
  const out: Record<string, number> = {};
  for (const [stem, weight] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof weight === "number" && Number.isFinite(weight)) out[stem] = weight;
  }
  return out;
}

function structuredXyz(state: XyzState): XyzState {
  return {
    script: state.script,
    x: { ...state.x },
    y: { ...state.y },
    z: { ...state.z },
    options: { ...state.options },
    loraWeights: { ...state.loraWeights },
    loraAxisWeight: state.loraAxisWeight,
  };
}

// ---------------------------------------------------------------------------
// validation
// ---------------------------------------------------------------------------

export interface XyzValidation {
  errors: Record<AxisName, string | null>;
  counts: Record<AxisName, number>;
  /** How many pictures the plot would make. */
  cells: number;
  /** At least one axis is actually varying something. */
  active: boolean;
  /** The one line the header and the Generate button show; null when fine. */
  summary: string | null;
}

/** The product of every axis that varies, with the idle ones counting once. */
export function cellCount(counts: Record<AxisName, number>): number {
  return AXIS_NAMES.reduce((total, name) => total * Math.max(1, counts[name]), 1);
}


export const LORA_WEIGHT_NEEDS_SR =
  "LoRA weight needs a LoRA axis or a Prompt S/R axis with <lora:...> tags; for the LoRA tab's LoRAs use LoRA weight (tab)";

export const LORA_WEIGHT_TAB_NEEDS =
  "LoRA weight (tab) needs a LoRA in the LoRA tab that the plot does not name";

/**
 * The plot's own LoRAs, by key: the files a LoRA axis names (matched against
 * `options` when given) and the tags a Prompt S/R axis carries.
 */
function plotLoraKeys(state: XyzState, options?: EnumList): Set<string> {
  const named = new Set<string>();
  for (const name of AXIS_NAMES) {
    const axis = state[name];
    if (axis.type === "lora") {
      for (const token of splitValues(axis.values)) {
        if (token.toLowerCase() === NO_LORA.toLowerCase()) continue;
        const found = options ? matchLora(token, options) : token;
        named.add(loraKey(found ?? token));
      }
    } else if (axis.type === "prompt_sr") {
      for (const tag of axis.values.matchAll(LORA_TAG_NAME)) named.add(loraKey(tag[1]));
    }
  }
  return named;
}

/** The LoRA tab's LoRAs, by key: the bar's, plus tags typed in the prompts. */
function tabLoraKeys(context: XyzContext): Set<string> {
  const keys = new Set<string>();
  for (const stem of context.loras ?? []) keys.add(loraKey(stem));
  for (const text of [context.prompt, context.negative]) {
    for (const tag of text.matchAll(LORA_TAG_NAME)) keys.add(loraKey(tag[1]));
  }
  return keys;
}

/**
 * LoRA weight rewrites the plot's LoRAs only: the files a LoRA axis names or
 * the tags a Prompt S/R axis carries. Without either, every cell would come
 * out identical. LoRA weight (tab) rewrites the LoRA tab's LoRAs, less any
 * the plot names (the plot wins those), so it needs at least one left over.
 */
function loraWeightError(id: string, state: XyzState, context: XyzContext): string | null {
  const plot = plotLoraKeys(state);
  if (id === "lora_weight") return plot.size ? null : LORA_WEIGHT_NEEDS_SR;
  for (const key of tabLoraKeys(context)) if (!plot.has(key)) return null;
  return LORA_WEIGHT_TAB_NEEDS;
}

export function validate(state: XyzState, context: XyzContext): XyzValidation {
  const errors: Record<AxisName, string | null> = { x: null, y: null, z: null };
  const counts: Record<AxisName, number> = { x: 0, y: 0, z: 0 };
  const used = new Map<string, AxisName>();
  let active = false;

  for (const name of AXIS_NAMES) {
    const { type, values } = state[name];
    const axis = axisById(type);

    if (!axis) {
      errors[name] = `there is no "${type}" axis`;
      continue;
    }
    if (axis.kind === "none") continue;

    active = true;

    if (axis.only && axis.only !== context.mode) {
      errors[name] = `${axis.label} is a ${axis.only} axis`;
      continue;
    }

    const seen = used.get(axis.id);
    if (seen) {
      errors[name] = `${axis.label} is already on ${AXIS_LABELS[seen]}`;
      continue;
    }
    used.set(axis.id, name);

    const parsed = parseValues(type, values, context);
    if (!parsed.ok) {
      errors[name] = parsed.error;
      continue;
    }

    // The search term has to be somewhere to search, or every cell is the
    // same picture and the plot says nothing.
    if (axis.kind === "text") {
      const term = parsed.values[0] as string;
      const haystack = `${context.prompt}\n${context.negative}`;
      if (!haystack.includes(term)) {
        errors[name] = `"${term}" is not in either prompt`;
        continue;
      }
    }

    if (axis.id === "lora_weight" || axis.id === "lora_weight_tab") {
      const missing = loraWeightError(axis.id, state, context);
      if (missing) {
        errors[name] = missing;
        continue;
      }
    }

    counts[name] = parsed.values.length;
  }

  const cells = active ? cellCount(counts) : 0;
  let summary = AXIS_NAMES.map((name) =>
    errors[name] ? `${AXIS_LABELS[name]}: ${errors[name]}` : null,
  ).find((line): line is string => line !== null) ?? null;

  if (!summary && cells > MAX_CELLS) {
    summary = `${cells} images is over the ${MAX_CELLS} limit`;
  }

  return { errors, counts, cells, active, summary };
}

/** The one line the Script header carries: the shape of the plot, or why not. */
export function describe(result: XyzValidation): string {
  if (result.summary) return result.summary;
  if (!result.active) return "X/Y/Z plot";
  const dims = AXIS_NAMES.map((name) => result.counts[name]).filter((count) => count > 0);
  const shape = dims.length > 1 ? `${dims.join("×")} = ` : "";
  return `X/Y/Z plot · ${shape}${result.cells} image${result.cells === 1 ? "" : "s"}`;
}

// ---------------------------------------------------------------------------
// the bar's LoRAs inside the plot
// ---------------------------------------------------------------------------

/** The same tag, with the file's name kept, so every one in a box can be read. */
const LORA_TAG_NAME = /<(?:lora|lyco):([^:<>]+?)(?::[-+]?[0-9]*\.?[0-9]+){0,2}\s*>/gi;

/**
 * The bar's LoRAs that no axis has anything to say about.
 *
 * A LoRA named by a LoRA axis, or carried as a tag by a Prompt S/R axis, is
 * the thing the plot is varying: its weight belongs to the axes. The rest ride
 * along in every cell at one weight, and that weight is worth setting for the
 * plot without disturbing the bar.
 */
export function freeLoras(bar: readonly LoraEntry[], state: XyzState): LoraEntry[] {
  if (!bar.length) return [];
  // LoRA weight (tab) varies every bar LoRA the plot does not name, so none is
  // left riding at one weight and an override would have nothing to set.
  if (AXIS_NAMES.some((name) => state[name].type === "lora_weight_tab")) return [];
  // Matched against the bar itself rather than the catalogue: a path, a stem
  // and a file name all have to find the same entry, which is what `matchLora`
  // already does.
  const options: EnumList = bar.map((entry) => ({ id: entry.name, label: entry.stem }));
  const named = plotLoraKeys(state, options);
  return bar.filter((entry) => !named.has(loraKey(entry.stem)));
}

/**
 * The bar's LoRAs the plot names too. In those cells the plot's weight wins
 * over the bar's, which the Script block says out loud.
 */
export function overlapLoras(bar: readonly LoraEntry[], state: XyzState): LoraEntry[] {
  if (!bar.length) return [];
  const options: EnumList = bar.map((entry) => ({ id: entry.name, label: entry.stem }));
  const named = plotLoraKeys(state, options);
  return bar.filter((entry) => named.has(loraKey(entry.stem)));
}

/**
 * The bar's LoRAs as the plot should send them: a free LoRA takes its plot
 * weight where one is set, and everything else is handed back untouched.
 */
export function applyLoraWeights(
  loras: readonly LoraEntry[],
  state: XyzState,
): LoraEntry[] {
  const free = new Set(freeLoras(loras, state).map((entry) => entry.stem));
  return loras.map((entry) => {
    const override = state.loraWeights[entry.stem];
    if (override === undefined || !free.has(entry.stem)) return entry;
    return { ...entry, weight: override };
  });
}

// ---------------------------------------------------------------------------
// reading a grid's infotext back
// ---------------------------------------------------------------------------

/**
 * The labels the server writes into a grid's infotext where they differ from
 * the ones the picker shows. Only a fallback: the suffix also carries the axis
 * id, which wins whenever it is there.
 */
const SERVER_LABELS: Record<string, string> = {
  "cfg rescale": "rescale_cfg",
  "schedule type": "scheduler",
  "variation seed": "subseed",
  "variation strength": "subseed_strength",
  "hires denoising strength": "hr_denoising_strength",
  "hires upscale": "hr_scale",
  "denoising strength": "denoising_strength",
};

function pick(extra: Record<string, unknown>, key: string): string | null {
  const wanted = key.toLowerCase();
  for (const [name, value] of Object.entries(extra)) {
    if (name.trim().toLowerCase() === wanted && typeof value === "string") return value;
  }
  return null;
}

/** An axis id from the id key or, failing that, from the label it was written with. */
function axisIdFor(label: string | null, id: string | null): string | null {
  const byId = id?.trim();
  if (byId && byId !== "none" && BY_ID.has(byId)) return byId;
  const text = label?.trim().toLowerCase();
  if (!text) return null;
  const found = AXES.find((axis) => axis.id !== "none" && axis.label.toLowerCase() === text);
  return found?.id ?? SERVER_LABELS[text] ?? null;
}

export interface XyzImport {
  x: AxisState;
  y: AxisState;
  z: AxisState;
  loraAxisWeight: number;
  /** One line per axis that named something this build does not know. */
  warnings: string[];
}

const IDLE_AXIS: AxisState = { type: "none", values: "" };

/**
 * The plot a grid was made with, read out of its parsed infotext (the `extra`
 * bag `/api/infotext/parse` fills with every key it has no field for). Null
 * when the infotext is not a plot's. An axis whose type is unknown, or does not
 * exist on `mode`, comes back idle with a warning rather than failing the lot.
 */
export function xyzFromInfotext(
  extra: unknown,
  mode: XyzMode = "txt2img",
): XyzImport | null {
  if (!extra || typeof extra !== "object") return null;
  const bag = extra as Record<string, unknown>;
  const script = pick(bag, "Script");
  if (script === null || script.trim().toLowerCase() !== "x/y/z plot") return null;

  const warnings: string[] = [];
  const read = (name: AxisName): AxisState => {
    const slot = name.toUpperCase();
    const label = pick(bag, `${slot} Type`);
    const id = pick(bag, `${slot} Type Id`);
    if (label === null && id === null) return { ...IDLE_AXIS };
    const type = axisIdFor(label, id);
    if (!type) {
      warnings.push(`${slot} axis "${label ?? id}" is not one this build knows`);
      return { ...IDLE_AXIS };
    }
    const axis = BY_ID.get(type);
    if (axis?.only && axis.only !== mode) {
      warnings.push(`${slot} axis "${axis.label}" is not available in ${mode}`);
      return { ...IDLE_AXIS };
    }
    return { type, values: pick(bag, `${slot} Values`) ?? "" };
  };

  const weight = pick(bag, "LoRA axis weight");
  return {
    x: read("x"), y: read("y"), z: read("z"), warnings,
    loraAxisWeight: loraAxisWeightOf(weight?.trim() ? Number(weight) : undefined),
  };
}

// ---------------------------------------------------------------------------
// the request
// ---------------------------------------------------------------------------

function axisBody(axis: AxisState): { type: string; values: string } {
  // An idle axis carries no values, whatever is still typed in its box.
  return axis.type === "none"
    ? { type: "none", values: "" }
    : { type: axis.type, values: axis.values };
}

/**
 * Wrap a request the tab would have posted on its own. The inner body is
 * untouched: the plot varies it, so anything this layer rewrote would be a
 * difference the grid could not account for.
 */
export function buildXyzBody(
  mode: XyzMode,
  request: Record<string, unknown>,
  state: XyzState,
): Record<string, unknown> {
  return {
    mode,
    request,
    x: axisBody(state.x),
    y: axisBody(state.y),
    z: axisBody(state.z),
    options: {
      ...state.options,
      ...(AXIS_NAMES.some((name) => state[name].type === "lora")
        ? { lora_axis_weight: state.loraAxisWeight }
        : {}),
    },
  };
}
