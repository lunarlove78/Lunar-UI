/**
 * The Tagger's shapes and the pure part of its behaviour.
 *
 * Everything the panel sends to `/api/tagger/*` is one `TaggerConfig`, which
 * the server hands back fully populated as `options.defaults`. The UI edits a
 * copy of that object and posts it back, so a key the server adds later
 * survives a round trip untouched.
 *
 * The list-shaped operators (replace rules, removals, prepends, appends) are
 * typed as text, one entry per line, and only become arrays on the way out.
 * Holding them as arrays while they are being typed would reformat the box
 * under the caret on every keystroke.
 */

import { signal } from "@preact/signals";

// ---------------------------------------------------------------------------
// the config
// ---------------------------------------------------------------------------
export interface TaggerReplaceRule {
  find: string;
  replace: string;
  regex: boolean;
  case_sensitive: boolean;
}

export interface TaggerFurryConfig {
  threshold: number;
  include_rating: boolean;
  model_file: string;
  max_seqlen: number;
  /** "threshold" | "confidence" | "f" | "csi" */
  calibration: string;
  confidence: number;
  /** The F score's beta, or CSI's false-positive weight. */
  beta: number;
  /** The calibrated modes' hard floor on each tag's precision. */
  precision_floor: number;
  implications: string;
  exclude_categories: string[];
  exclude_tags: string;
  exclusive_groups: string;
  spaces: boolean;
  prefix: string;
}

/** The furry repo's two checkpoints, for when the server has not said. */
export const FURRY_MODELS: { id: string; label: string }[] = [
  { id: "jtp-3-hydra.safetensors", label: "JTP-3 Hydra" },
  { id: "hydra-3.5.safetensors", label: "Hydra 3.5" },
];

export const FURRY_CALIBRATIONS: { id: string; label: string }[] = [
  { id: "threshold", label: "Plain threshold" },
  { id: "confidence", label: "Confidence" },
  { id: "f", label: "F score" },
  { id: "csi", label: "CSI" },
];

/** Upstream's implication modes, in its order; the server sends the same list. */
export const FURRY_IMPLICATIONS: string[] = [
  "preserve",
  "inherit",
  "constrain",
  "enforce",
  "remove",
  "constrain-remove",
  "enforce-inherit",
  "enforce-constrain",
  "enforce-remove",
  "off",
];

/** The e621 categories a furry tag can be dropped by, color being a subcategory. */
export const FURRY_CATEGORIES: { id: string; label: string }[] = [
  { id: "general", label: "General" },
  { id: "species", label: "Species" },
  { id: "character", label: "Characters" },
  { id: "copyright", label: "Copyrights" },
  { id: "artist", label: "Artists" },
  { id: "contributor", label: "Contributors" },
  { id: "meta", label: "Meta" },
  { id: "lore", label: "Lore" },
  { id: "invalid", label: "Invalid" },
  { id: "color", label: "Colors" },
];

/** What the shut furry filters section is doing, or "" when it does nothing. */
export function furryFilterNote(furry: TaggerFurryConfig): string {
  const parts: string[] = [];
  const count = (n: number, one: string, many: string) => (n === 1 ? `1 ${one}` : `${n} ${many}`);
  if (furry.implications !== "off") parts.push(furry.implications);
  if (furry.exclude_categories.length) {
    parts.push(`${count(furry.exclude_categories.length, "category", "categories")} out`);
  }
  const tags = parseLines(furry.exclude_tags).length;
  if (tags) parts.push(`${count(tags, "tag", "tags")} out`);
  const groups = furry.exclusive_groups.split("\n").filter((line) => line.trim()).length;
  if (groups) parts.push(count(groups, "group", "groups"));
  if (furry.spaces) parts.push("spaces");
  if (furry.prefix.trim()) parts.push("prefix");
  return parts.join(", ");
}

/** The model select's entries, each with its size until it is on disk. */
export function furryModelOptions(options: TaggerOptions | null): { id: string; label: string }[] {
  const listed = options?.models?.furry?.models;
  if (!listed || !Object.keys(listed).length) return FURRY_MODELS;
  return Object.entries(listed).map(([id, model]) => ({
    id,
    label: model.downloaded ? model.label : `${model.label}, ${model.size} download`,
  }));
}

export interface TaggerAnimeConfig {
  general_threshold: number;
  character_threshold: number;
  copyright_threshold: number;
  style_threshold: number;
  meta_threshold: number;
  rating_threshold: number;
  include_rating: boolean;
  exclude_categories: string[];
}

export interface TaggerTaggerineConfig {
  threshold: number;
  /** Artists are kept from this lower score, when they are included at all. */
  artist_threshold: number;
  max_size: number;
  /** e621 category names left out of the output. */
  exclude_categories: string[];
  use_aliases: boolean;
}

/** The categories Taggerine's tags fall into, in the order the form lists them. */
export const TAGGERINE_CATEGORIES: { id: string; label: string }[] = [
  { id: "character", label: "Characters" },
  { id: "species", label: "Species" },
  { id: "copyright", label: "Copyrights" },
  { id: "artist", label: "Artists" },
  { id: "meta", label: "Meta" },
  { id: "lore", label: "Lore" },
];

/** Switch one category on or off in the list of those left out. */
export function toggleExcluded(excluded: readonly string[], id: string, include: boolean): string[] {
  const rest = excluded.filter((name) => name !== id);
  return include ? rest : [...rest, id];
}

export interface TaggerCaptionConfig {
  caption_type: string;
  caption_length: string;
  extra_options: string[];
  name_input: string;
  system_prompt: string;
  temperature: number;
  top_p: number;
  max_new_tokens: number;
  greedy: boolean;
}

export interface TaggerCombineConfig {
  order: string;
  separator: string;
  caption_as_taglist: boolean;
}

export interface TaggerOperatorsConfig {
  underscores_to_spaces: boolean;
  lowercase: boolean;
  dedupe: boolean;
  sort: string;
  /** Null or 0 both mean "no ceiling"; the UI writes null. */
  max_tags: number | null;
  remove_tags: string[];
  remove_regex: boolean;
  remove_case_sensitive: boolean;
  replace_rules: TaggerReplaceRule[];
  add_tags_prepend: string[];
  add_tags_append: string[];
}

export interface TaggerConfig {
  mode: string;
  /** Only filled in when a run starts: the box is shared by the three tabs. */
  input_dir: string;
  existing_txt: string;
  /** Only read when `existing_txt` is `merge`. */
  merge_position: string;
  device: string;
  furry: TaggerFurryConfig;
  anime: TaggerAnimeConfig;
  taggerine: TaggerTaggerineConfig;
  caption: TaggerCaptionConfig;
  combine: TaggerCombineConfig;
  operators: TaggerOperatorsConfig;
}

// ---------------------------------------------------------------------------
// what the routes answer
// ---------------------------------------------------------------------------
export interface TaggerModelInfo {
  repo_id: string;
  label: string;
  size: string;
  downloaded: boolean;
  path: string;
  usable: boolean;
  unusable_reason?: string | null;
  /** Furry only: its checkpoints by file name, each fetched on its own. */
  models?: Record<string, { label: string; size: string; downloaded: boolean }>;
}

export interface TaggerCaptionOptions {
  model_id: string;
  types: string[];
  lengths: string[];
  extra_options: string[];
  /** The one entry in `extra_options` that consumes `caption.name_input`. */
  name_option: string;
}

export interface TaggerOptions {
  modes: string[];
  mode_backends: Record<string, string[]>;
  existing_txt: string[];
  sort_modes: string[];
  combine_orders: string[];
  image_extensions: string[];
  defaults: TaggerConfig;
  models: Record<string, TaggerModelInfo>;
  caption: TaggerCaptionOptions;
  /** Older servers leave it out; the constants above stand in. */
  furry?: { calibrations: string[]; implications: string[]; categories: string[] };
}

export interface TaggerScanResult {
  ok: boolean;
  count: number;
  with_txt: number;
  sample: string[];
  /** The numbered folders found, and what was left out. */
  folders: { name: string; count: number }[];
  notes: string[];
  input_dir: string;
}

export interface TaggerTag {
  tag: string;
  score: number;
  category: string;
}

export interface TaggerPreviewResult {
  ok: boolean;
  tags: TaggerTag[];
  /** Null when the mode has no caption backend. */
  caption: string | null;
  text: string;
  /**
   * Taggerine only: every tag above a low floor, before the threshold and the
   * category filter, so the form can count what another threshold keeps.
   * Missing or null for every other backend.
   */
  candidates?: TaggerTag[] | null;
}

export interface TaggerBatchError {
  file: string;
  error: string;
}

export interface TaggerBatchResult {
  status: string;
  job_id: string;
  total: number;
  written: number;
  skipped: number;
  failed: number;
  errors: TaggerBatchError[];
  input_dir: string;
  elapsed: number;
}

// ---------------------------------------------------------------------------
// the text drafts behind the list-shaped operators
// ---------------------------------------------------------------------------
export interface TaggerDrafts {
  /** Comma-separated rules, each `find => replace`. */
  replace: string;
  remove: string;
  prepend: string;
  append: string;
}

export const EMPTY_DRAFTS: TaggerDrafts = { replace: "", remove: "", prepend: "", append: "" };

/** What separates the two halves of a replace-rule line. */
export const RULE_ARROW = "=>";

/**
 * Every non-blank entry, trimmed. A comma and a line break both separate, so
 * a list pasted from a .txt reads the same as one typed into the box.
 */
export function parseLines(text: string): string[] {
  return text
    .split(/[,\n]/)
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0);
}

export function formatLines(items: readonly string[] | null | undefined): string {
  return (items ?? []).join(", ");
}

/**
 * `find => replace`, comma separated. An entry with no arrow is a removal
 * written in the wrong box rather than a rule, so it is read as "find, replace
 * with nothing" -- the same thing the server would do with an empty
 * replacement. An entry whose find half is empty is dropped: the server skips
 * it anyway.
 */
export function parseReplaceRules(
  text: string,
  regex: boolean,
  caseSensitive: boolean,
): TaggerReplaceRule[] {
  const rules: TaggerReplaceRule[] = [];
  for (const entry of parseLines(text)) {
    const at = entry.indexOf(RULE_ARROW);
    const find = (at === -1 ? entry : entry.slice(0, at)).trim();
    const replace = at === -1 ? "" : entry.slice(at + RULE_ARROW.length).trim();
    if (!find) continue;
    rules.push({ find, replace, regex, case_sensitive: caseSensitive });
  }
  return rules;
}

export function formatReplaceRules(rules: readonly TaggerReplaceRule[] | null | undefined): string {
  return (rules ?? [])
    .filter((rule) => rule.find.trim().length > 0)
    .map((rule) => `${rule.find} ${RULE_ARROW} ${rule.replace}`)
    .join(", ");
}

/** Read the four boxes back out of a config, for seeding the form. */
export function draftsFromConfig(config: TaggerConfig): TaggerDrafts {
  return {
    replace: formatReplaceRules(config.operators.replace_rules),
    remove: formatLines(config.operators.remove_tags),
    prepend: formatLines(config.operators.add_tags_prepend),
    append: formatLines(config.operators.add_tags_append),
  };
}

/**
 * The body to post: the edited config with the four text boxes folded back in
 * and the two values the server is stricter about than the form is normalised.
 */
export function requestConfig(config: TaggerConfig, drafts: TaggerDrafts): TaggerConfig {
  const max = config.operators.max_tags;
  return {
    ...config,
    input_dir: config.input_dir.trim(),
    operators: {
      ...config.operators,
      max_tags: max && max > 0 ? Math.floor(max) : null,
      replace_rules: parseReplaceRules(
        drafts.replace,
        config.operators.remove_regex,
        config.operators.remove_case_sensitive,
      ),
      remove_tags: parseLines(drafts.remove),
      add_tags_prepend: parseLines(drafts.prepend),
      add_tags_append: parseLines(drafts.append),
    },
  };
}

// ---------------------------------------------------------------------------
// modes
// ---------------------------------------------------------------------------
/** True when this mode runs the caption backend as well as, or instead of, tags. */
export function modeHasCaption(mode: string): boolean {
  return mode.includes("caption");
}

/** True when the mode produces a tag list too, so both halves get combined. */
export function modeHasTags(mode: string): boolean {
  return mode !== "caption";
}

/** Which of furry/anime/caption a mode loads. */
export function backendsFor(options: TaggerOptions | null, mode: string): string[] {
  const listed = options?.mode_backends?.[mode];
  if (listed?.length) return listed;
  return mode.split("+").map((part) => part.trim()).filter(Boolean);
}

/**
 * Why this mode cannot run, or null when it can. A backend the server has
 * marked unusable -- a missing native library, say -- blocks every mode that
 * loads it, and the reason is the server's own sentence.
 */
export function modeBlockedReason(options: TaggerOptions | null, mode: string): string | null {
  if (!options) return null;
  for (const name of backendsFor(options, mode)) {
    const model = options.models?.[name];
    if (model && model.usable === false) {
      return model.unusable_reason?.trim() || `the ${name} model cannot run on this install`;
    }
  }
  return null;
}

/**
 * Every distinct reason a backend cannot run, in the server's own words.
 *
 * A blocked mode's option is disabled, so its reason can never be read off the
 * selected value -- it has to be stated under the select instead, once per
 * reason however many modes it takes out.
 */
export function blockedReasons(options: TaggerOptions | null): string[] {
  const out: string[] = [];
  for (const [name, model] of Object.entries(options?.models ?? {})) {
    if (model.usable !== false) continue;
    const reason = model.unusable_reason?.trim() || `the ${name} model cannot run on this install`;
    if (!out.includes(reason)) out.push(reason);
  }
  return out;
}

/**
 * Which backends of a runnable mode still have to be fetched. The furry
 * backend is judged by the checkpoint the form has picked, not its default.
 */
export function pendingDownloads(
  options: TaggerOptions | null,
  mode: string,
  furryModel?: string,
): TaggerModelInfo[] {
  if (!options) return [];
  const out: TaggerModelInfo[] = [];
  for (const name of backendsFor(options, mode)) {
    let model = options.models?.[name];
    const picked = name === "furry" && furryModel ? model?.models?.[furryModel] : undefined;
    if (model && picked) model = { ...model, ...picked };
    if (model && model.usable !== false && !model.downloaded) out.push(model);
  }
  return out;
}

/** The line under the mode select for models that are not on disk yet. */
export function downloadNote(
  options: TaggerOptions | null,
  mode: string,
  furryModel?: string,
): string {
  const pending = pendingDownloads(options, mode, furryModel);
  if (!pending.length) return "";
  const parts = pending.map((model) => `${model.label} ${model.size}`);
  return `not downloaded, downloads on first use: ${parts.join(", ")}`;
}

/** A length entry that is all digits is a word count, not a named length. */
export function lengthLabel(value: string): string {
  return /^\d+$/.test(value) ? `${value} words` : value;
}

// ---------------------------------------------------------------------------
// readouts
// ---------------------------------------------------------------------------
/** Most confident first. A copy: the caller's array is never reordered. */
export function sortedTags(tags: readonly TaggerTag[]): TaggerTag[] {
  return [...tags].sort((a, b) => b.score - a.score);
}

/** Matches CANDIDATE_FLOOR and CANDIDATE_LIMIT in lunar/tagger/taggerine.py. */
export const CANDIDATE_FLOOR = 0.01;
export const CANDIDATE_LIMIT = 2000;

/**
 * How many tags a preview's Taggerine candidates keep at these settings. The
 * count is a floor (`atLeast`) when a threshold sits under what the server
 * sent, or the server's list was cut at its limit.
 */
export function keptCount(
  candidates: readonly TaggerTag[],
  config: TaggerTaggerineConfig,
): { count: number; atLeast: boolean } {
  const excluded = new Set(config.exclude_categories.map((name) => name.toLowerCase()));
  const artists = !excluded.has("artist");
  let count = 0;
  for (const item of candidates) {
    if (excluded.has(item.category)) continue;
    const limit = item.category === "artist" ? config.artist_threshold : config.threshold;
    if (item.score >= limit) count += 1;
  }
  const lowest = artists ? Math.min(config.threshold, config.artist_threshold) : config.threshold;
  const atLeast = lowest < CANDIDATE_FLOOR || candidates.length >= CANDIDATE_LIMIT;
  return { count, atLeast };
}

/** "37 tags" or "at least 2000 tags", for the line under the threshold. */
export function keptLabel(kept: { count: number; atLeast: boolean }): string {
  const noun = kept.count === 1 && !kept.atLeast ? "tag" : "tags";
  return `${kept.atLeast ? "at least " : ""}${kept.count} ${noun}`;
}

export function formatScore(score: number): string {
  if (!Number.isFinite(score)) return "--";
  return score.toFixed(3);
}

/** What a run needs to know about the folder. */
export type TaggedCount = Pick<TaggerScanResult, "count" | "with_txt" | "input_dir">;

/** What a scan found, and what Start would then do to it. */
export function scanSummary(scan: TaggedCount, existing: string): string {
  if (scan.count === 0) return "no images found in that folder";
  const images = `${scan.count} ${scan.count === 1 ? "image" : "images"}`;
  if (scan.with_txt === 0) return `${images}, none with a .txt yet`;
  const had = `${scan.with_txt} already ${scan.with_txt === 1 ? "has" : "have"} a .txt`;
  const verb =
    existing === "overwrite"
      ? "those will be overwritten"
      : existing === "merge"
        ? "those will be merged into"
        : "those will be skipped";
  return `${images}, ${had}, ${verb}`;
}

/** The sentence the confirmation asks, because this one writes files. */
export function startConfirmation(scan: TaggedCount, existing: string): string {
  const lines = [
    `Write .txt files for ${scan.count} ${scan.count === 1 ? "image" : "images"}?`,
    `In: ${scan.input_dir}, beside each image`,
    `Existing .txt (${scan.with_txt}): ${existing}`,
  ];
  return lines.join("\n");
}

/** The result line after a batch, counts first. */
export function resultLine(result: TaggerBatchResult): string {
  const head = result.status === "interrupted" ? "stopped" : "done";
  return `${head}: ${result.written} written, ${result.skipped} skipped, ${result.failed} failed of ${result.total}`;
}

// ---------------------------------------------------------------------------
// merging a saved form over the server's defaults
// ---------------------------------------------------------------------------
const SECTIONS = ["furry", "anime", "taggerine", "caption", "combine", "operators"] as const;

function mergeSection<T extends object>(defaults: T, saved: unknown): T {
  if (!saved || typeof saved !== "object" || Array.isArray(saved)) return { ...defaults };
  const base = defaults as Record<string, unknown>;
  const out: Record<string, unknown> = { ...base };
  for (const [key, value] of Object.entries(saved as Record<string, unknown>)) {
    if (!(key in base)) continue;
    const expected = base[key];
    if (expected === null || value === null) out[key] = value;
    else if (Array.isArray(expected)) {
      if (Array.isArray(value)) out[key] = value;
    } else if (typeof expected === typeof value && typeof value !== "object") {
      out[key] = value;
    }
  }
  return out as T;
}

/**
 * A form restored from localStorage, held to the shape the server just sent.
 * An unknown key is dropped and a key of the wrong type falls back to the
 * default, so a stale or hand-edited entry can never produce a 422.
 */
export function mergeConfig(defaults: TaggerConfig, saved: unknown): TaggerConfig {
  const top = mergeSection(defaults, saved) as TaggerConfig;
  if (!saved || typeof saved !== "object") return top;
  const from = saved as Record<string, unknown>;
  const out = { ...top };
  for (const section of SECTIONS) {
    out[section] = mergeSection(defaults[section], from[section]) as never;
  }
  return out;
}

/**
 * The four boxes, restored. A draft saved by an older build holds one entry per
 * line, so anything with a line break in it is rewritten as the comma form the
 * boxes use now; the entries themselves are untouched.
 */
export function mergeDrafts(saved: unknown): TaggerDrafts {
  const merged = mergeSection(EMPTY_DRAFTS, saved);
  for (const key of ["replace", "remove", "prepend", "append"] as const) {
    if (merged[key].includes("\n")) merged[key] = formatLines(parseLines(merged[key]));
  }
  return merged;
}

// ---------------------------------------------------------------------------
// presets
//
// A preset is the form without the folder path: that is about the set of
// images in front of you, not about the way of tagging. The server validates
// the config half as a job, so what is saved is always something Start can run.
// ---------------------------------------------------------------------------
export interface TaggerSnapshot {
  config: Partial<TaggerConfig>;
  drafts: TaggerDrafts;
}

/** Freeze the form, folder left out. */
export function buildTaggerSnapshot(config: TaggerConfig, drafts: TaggerDrafts): TaggerSnapshot {
  const { input_dir: _in, ...rest } = config;
  return { config: rest, drafts: { ...drafts } };
}

/**
 * Read a snapshot back over the server's defaults. Forgiving in the same way `mergeConfig` is: a preset written
 * by an older build, or hand-edited in `user.yaml`, still has to produce a
 * usable form.
 */
export function applyTaggerSnapshot(
  defaults: TaggerConfig,
  snapshot: unknown,
): { config: TaggerConfig; drafts: TaggerDrafts } {
  const raw = snapshot && typeof snapshot === "object" ? (snapshot as Record<string, unknown>) : {};
  const config = mergeConfig(defaults, raw.config);
  const saved = raw.drafts;
  return {
    config,
    drafts: saved ? mergeDrafts(saved) : draftsFromConfig(config),
  };
}

// ---------------------------------------------------------------------------
// batch run state
//
// The tag_batch job speaks the same job_start / progress / job_end events
// generation does, so the shared `progress` signal already drives the bar.
// These two hold the parts that only a tagger job sends: which file it is on,
// and the log line that is the only sign a multi-gigabyte download is in
// flight. `live.ts` fills them; the panel reads them.
// ---------------------------------------------------------------------------
export interface TaggerStep {
  file: string;
  written: number;
  skipped: number;
  failed: number;
}

export const taggerStep = signal<TaggerStep | null>(null);
export const taggerLog = signal<string>("");

/** Read a `progress` frame's tagger-only fields, or ignore a generation one. */
export function noteTaggerStep(event: Record<string, unknown>): void {
  if (typeof event.file !== "string") return;
  taggerStep.value = {
    file: event.file,
    written: Number(event.written ?? 0),
    skipped: Number(event.skipped ?? 0),
    failed: Number(event.failed ?? 0),
  };
}

export function clearTaggerRun(): void {
  taggerStep.value = null;
  taggerLog.value = "";
}
