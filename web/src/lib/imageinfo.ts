/**
 * Pure reading of what a dropped image's parameters actually ask for.
 *
 * An infotext names models by whatever string the machine that made the image
 * had on disk. Before any of it is applied it is worth knowing which of those
 * names this install can honour, so the panel can say "missing" instead of
 * quietly dropping the value. No DOM and no signals in here, so it is all
 * testable without a browser.
 */

export interface LoraRef {
  name: string;
  weight: number;
}

/** Anything with a filename we can match an infotext name against. */
export interface NetworkLike {
  name: string;
  stem?: string;
  rel?: string;
}

const LORA_PATTERN = /<(?:lora|lyco):([^:>]+)(?::([-\d.]+))?(?::[-\d.]+)?>/gi;

/**
 * Pull every `<lora:name:weight>` out of a prompt, in the order written.
 *
 * A second weight (the CLIP weight, `<lora:x:1:0.5>`) is accepted and ignored:
 * it is not a field the form carries, and dropping the tag because of it would
 * be worse than reading the first number.
 */
export function extractLoras(prompt: string): LoraRef[] {
  const out: LoraRef[] = [];
  if (!prompt) return out;
  for (const match of prompt.matchAll(LORA_PATTERN)) {
    const name = match[1].trim();
    if (!name) continue;
    const weight = Number.parseFloat(match[2] ?? "1");
    out.push({ name, weight: Number.isFinite(weight) ? weight : 1 });
  }
  return out;
}

function stemOf(name: string): string {
  return name.replace(/\.[^./\\]+$/, "").toLowerCase();
}

function baseOf(name: string): string {
  return stemOf(name).split(/[/\\]/).pop() ?? "";
}

/**
 * Is `wanted` present in `items`? Matched on the full name, the name without
 * its extension, and the bare filename, because an infotext may carry any of
 * the three and a subfolder is not a difference worth flagging.
 */
export function hasNetwork(wanted: string, items: NetworkLike[]): boolean {
  const needle = wanted.trim().toLowerCase();
  if (!needle) return false;
  const bare = baseOf(needle);
  for (const item of items) {
    for (const candidate of [item.name, item.stem, item.rel]) {
      if (!candidate) continue;
      const value = candidate.toLowerCase();
      if (value === needle || stemOf(value) === needle || baseOf(value) === needle) return true;
      if (baseOf(value) === bare) return true;
    }
  }
  return false;
}

/** The same question for a plain list of filenames, e.g. the checkpoints. */
export function hasFile(wanted: string, names: string[]): boolean {
  return hasNetwork(
    wanted,
    names.map((name) => ({ name })),
  );
}

/** "832x1216" from whatever the parse gave us, or null if it gave neither. */
export function sizeLabel(width: unknown, height: unknown): string | null {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return null;
  return `${w}x${h}`;
}

function plain(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  const text = String(value).trim();
  return text ? text : null;
}

/**
 * The details a read is worth showing, as plain sentences rather than a
 * label/value grid: the checkpoint, then how it was sampled, then seed and
 * size. A line whose values are all absent is not written at all, so nothing
 * reads as an empty field.
 */
export function detailLines(params: Record<string, unknown>): string[] {
  const lines: string[] = [];

  const model = plain(params.model);
  if (model) lines.push(model);

  const steps = plain(params.steps);
  const cfg = plain(params.cfg_scale);
  const how = [
    plain(params.sampler),
    plain(params.scheduler),
    steps ? `${steps} steps` : null,
    cfg ? `CFG ${cfg}` : null,
  ].filter(Boolean);
  if (how.length) lines.push(how.join(", "));

  const seed = plain(params.seed);
  const what = [seed ? `Seed ${seed}` : null, sizeLabel(params.width, params.height)].filter(
    Boolean,
  );
  if (what.length) lines.push(what.join(", "));

  return lines;
}

/** Trim a value to something a one-line summary can hold. */
export function shorten(value: string, limit = 42): string {
  const text = value.trim();
  if (text.length <= limit) return text;
  return `${text.slice(0, Math.max(1, limit - 3))}...`;
}
