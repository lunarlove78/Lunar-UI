/**
 * The Tagger's Resize tab, minus the DOM: the form's shape, holding a saved or
 * imported form to that shape, and the sentences the tab says about a plan.
 *
 * The sizes themselves are worked out by the server (lunar/tagger/resize.py),
 * which is the only place that reads the images.
 */

export interface ResizeSettings {
  min_side: number;
  max_side: number;
  /** Bring every long side up to max_side; min_side then has no say. */
  fill_max: boolean;
  bucket: number;
  upscaler: string;
  format: string;
  quality: number;
}

export interface ResizeConfig extends ResizeSettings {
  input_dir: string;
}

export interface ResizeOptions {
  defaults: ResizeSettings;
  upscalers: string[];
  formats: string[];
  presets: Record<string, unknown>;
  default: string | null;
}

export interface ResizePresetsResponse {
  presets: Record<string, unknown>;
  default: string | null;
}

export interface ResizeSize {
  width: number;
  height: number;
  count: number;
}

export interface ResizePlan {
  count: number;
  upscaled: number;
  downscaled: number;
  unchanged: number;
  trimmed: number;
  /** the largest share of one picture the trim removes, 0..1 */
  worst_trim: number;
  under_min: number;
  unreadable: number;
  /** files that change format, and so get a new name */
  converted: number;
  /** images whose see-through parts would turn white */
  transparent: number;
  animated: number;
  /** images left alone because two would end up with one name */
  clashing: number;
  sizes: ResizeSize[];
  more_sizes: number;
  input_dir: string;
}

export interface ResizeResult {
  status: string;
  total: number;
  written: number;
  skipped: number;
  failed: number;
  upscaled: number;
  errors: { file: string; error: string }[];
  input_dir: string;
  elapsed: number;
}

/**
 * Lay a saved form, a preset or an imported file over the server's defaults.
 * Only keys the defaults have are taken, and only values of the same type, so
 * nothing stale or hand-edited can turn into a 422 on Start.
 */
export function mergeSettings(defaults: ResizeSettings, saved: unknown): ResizeSettings {
  const out: Record<string, unknown> = { ...defaults };
  if (!saved || typeof saved !== "object" || Array.isArray(saved)) return out as unknown as ResizeSettings;
  const base = defaults as unknown as Record<string, unknown>;
  for (const [key, value] of Object.entries(saved as Record<string, unknown>)) {
    if (!(key in base) || typeof value !== typeof base[key]) continue;
    if (typeof value === "number" && !Number.isFinite(value)) continue;
    out[key] = value;
  }
  // Saved when Resize still wrote copies, whose format was png unless changed.
  // Read as it stands it would turn every original into a png.
  if ("copy_txt" in saved && out.format === "png") out.format = base.format;
  return out as unknown as ResizeSettings;
}

/** A form as a preset holds it. */
export function settingsOf(defaults: ResizeSettings, config: ResizeSettings): ResizeSettings {
  return mergeSettings(defaults, config);
}

// ---------------------------------------------------------------------------
// export and import
// ---------------------------------------------------------------------------
const KIND = "lunar-resize-preset";

/** The text of an exported preset file. */
export function exportText(name: string, settings: ResizeSettings): string {
  return JSON.stringify({ kind: KIND, name, settings }, null, 2);
}

/** A file name that is safe on every disk, from whatever the preset is called. */
export function exportFileName(name: string): string {
  const clean = name.trim().replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "");
  return `resize-${clean || "preset"}.json`;
}

/**
 * Read an exported file back. Returns null for anything that is not one,
 * rather than loading half of some other JSON into the form.
 */
export function parseImport(
  text: string,
  defaults: ResizeSettings,
): { name: string; settings: ResizeSettings } | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object") return null;
  const raw = parsed as Record<string, unknown>;
  if (raw.kind !== KIND || !raw.settings || typeof raw.settings !== "object") return null;
  return {
    name: typeof raw.name === "string" ? raw.name.trim() : "",
    settings: mergeSettings(defaults, raw.settings),
  };
}

// ---------------------------------------------------------------------------
// sentences
// ---------------------------------------------------------------------------
function images(count: number): string {
  return `${count} ${count === 1 ? "image" : "images"}`;
}

/** The share of a picture, as a percentage that never reads as zero when it is not. */
export function percent(share: number): string {
  if (share <= 0) return "0%";
  const value = share * 100;
  return value < 0.1 ? "under 0.1%" : `${value.toFixed(1)}%`;
}

/** One line about what a run would do to the folder. */
export function planSummary(plan: ResizePlan): string {
  if (plan.count === 0) return "No images in that folder.";
  const parts = [
    `${plan.upscaled} upscaled`,
    `${plan.downscaled} downscaled`,
    `${plan.unchanged} already fit`,
  ];
  return `${images(plan.count)}: ${parts.join(", ")}`;
}

/** The lines under the summary: only the ones that have something to say. */
export function planNotes(plan: ResizePlan, config: ResizeSettings): string[] {
  const notes: string[] = [];
  if (plan.trimmed) {
    notes.push(
      `${images(plan.trimmed)} trimmed to reach a multiple of ${config.bucket}, ${percent(plan.worst_trim)} of the picture at most`,
    );
  }
  if (plan.under_min) {
    notes.push(
      `${images(plan.under_min)} too long and narrow to reach ${Math.min(config.min_side, config.max_side)} on the short side`,
    );
  }
  if (plan.unreadable) notes.push(`${images(plan.unreadable)} could not be read`);
  if (plan.converted) notes.push(`${images(plan.converted)} changed to ${config.format}, replacing the old file`);
  if (plan.transparent) notes.push(`${images(plan.transparent)} with see-through parts, which turn white`);
  if (plan.animated) notes.push(`${images(plan.animated)} animated, left alone`);
  if (plan.clashing) {
    notes.push(`${images(plan.clashing)} left alone, because two with the same name would both become ${config.format}`);
  }
  return notes;
}

/** What the confirm box says before a run. */
export function resizeConfirmation(plan: ResizePlan, config: ResizeSettings): string {
  return [
    `Resize the images in ${plan.input_dir}?`,
    planSummary(plan),
    ...(config.fill_max ? [`Every image goes to ${config.max_side} on the long side.`] : []),
    ...(plan.converted ? [`${images(plan.converted)} changed to ${config.format}.`] : []),
    ...(plan.transparent ? [`${images(plan.transparent)} with see-through parts, which turn white.`] : []),
    `Upscaler: ${config.upscaler}`,
    "",
    "This overwrites your original images and cannot be undone. Check that you have a backup.",
  ].join("\n");
}

/** Whether a run would change any file. */
export function planChanges(plan: ResizePlan): boolean {
  return plan.upscaled + plan.downscaled + plan.converted > 0;
}

/** The result line after a run, counts first. */
export function resizeResultLine(result: ResizeResult): string {
  const head = result.status === "interrupted" ? "stopped" : "done";
  return `${head}: ${result.written} written (${result.upscaled} upscaled), ${result.skipped} already fit, ${result.failed} failed of ${result.total}`;
}

/** Why Start is not available, or "" when it is. */
export function resizeBlocked(config: ResizeSettings): string {
  if (!config.fill_max && config.min_side > config.max_side) return "The smallest side is larger than the largest side";
  if (config.bucket > config.max_side) return "The bucket step is larger than the largest side";
  return "";
}
