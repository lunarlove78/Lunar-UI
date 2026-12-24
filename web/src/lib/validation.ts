/** Validation owns its axes; nothing here reads or writes the Script form. */
import { axisById, buildXyzBody, DEFAULT_XYZ, joinValues, parseValues, validate, type AxisState, type XyzContext, type XyzState } from "./xyz";
import type { JobImage, JobResult } from "./api";

export interface ValidationState {
  folder: string;
  folderLoras: string[];
  baseline: boolean;
  weight: number;
  y: AxisState;
  seedCount: number;
  seeds: number[];
  keepSeeds: boolean;
  preload: "off" | "ram" | "vram";
}

export const DEFAULT_VALIDATION: ValidationState = {
  folder: "", folderLoras: [], baseline: true, weight: 1,
  y: { type: "seed", values: "" }, seedCount: 4, seeds: [], keepSeeds: false, preload: "off",
};

export function randomSeeds(count: number, random: () => number = Math.random): number[] {
  return Array.from({ length: Math.max(1, Math.min(64, Math.round(count))) }, () =>
    Math.min(0xffffffff, Math.floor(Math.max(0, random()) * 0x100000000)));
}

export function seedsForRun(state: ValidationState, random: () => number = Math.random): number[] {
  return state.keepSeeds && state.seeds.length === state.seedCount
    ? [...state.seeds] : randomSeeds(state.seedCount, random);
}

export function validationPlot(state: ValidationState, loras: readonly string[], seeds = state.seeds): XyzState {
  return {
    ...DEFAULT_XYZ, script: "xyz", loraWeights: {}, loraAxisWeight: state.weight,
    x: { type: "lora", values: joinValues([...(state.baseline ? ["None"] : []), ...loras, ...state.folderLoras]) },
    y: state.y.type === "seed" ? { type: "seed", values: joinValues(seeds.map(String)) } : { ...state.y },
    z: { type: "none", values: "" },
    options: { ...DEFAULT_XYZ.options, save_cells: true },
  };
}

/** Absolute folder paths must survive catalogue matching without becoming stems. */
export function validationContext(context: XyzContext): XyzContext {
  return { ...context, mode: "txt2img", enums: { ...context.enums, loras: [] } };
}

export function validationError(state: ValidationState, loras: readonly string[], context: XyzContext, allowBaselineOnly = false): string | null {
  if (!loras.length && !state.folderLoras.length && !(allowBaselineOnly && state.baseline)) return "Pick at least one LoRA";
  if (state.folderLoras.length && !state.folder.trim()) return "Scan a LoRA folder first";
  const seeds = state.seeds.length === state.seedCount ? state.seeds : Array.from({ length: state.seedCount }, (_, i) => i);
  return validate(validationPlot(state, loras, seeds), validationContext(context)).summary;
}

export function buildValidationBody(request: Record<string, unknown>, state: ValidationState, loras: readonly string[], seeds: number[]): Record<string, unknown> & { options: Record<string, unknown> } {
  const body = buildXyzBody("txt2img", request, validationPlot(state, loras, seeds));
  return { ...body, options: {
    ...(body.options as Record<string, unknown>), lora_axis_weight: state.weight,
    lora_major: true, save_cells: true, preload: state.preload,
    ...(state.folderLoras.length ? { lora_folder: state.folder } : {}),
  } };
}

export interface CellPosition { x: number; y: number; z: number }
export interface ValidationCell { image: JobImage; position: CellPosition; infotext: string; seed: number | null; batchId?: string; key?: string }
export interface ValidationResult {
  grids: JobImage[];
  cells: ValidationCell[];
  columns: string[];
  rows: string[];
  rowLabel: string;
  baseline: boolean;
  preloadNote: string | null;
}

export function validationResult(result: JobResult, state: ValidationState, loras: readonly string[], context: XyzContext): ValidationResult {
  const grids = result.grid_count ?? 1;
  const y = parseValues(state.y.type, state.y.type === "seed" ? joinValues(state.seeds.map(String)) : state.y.values, context);
  return {
    grids: result.images.slice(0, grids),
    cells: result.images.slice(grids).flatMap((image, index) => {
      const position = result.cell_positions?.[index];
      return position ? [{ image, position, infotext: result.infotexts?.[index + grids] ?? "", seed: result.seeds?.[index + grids] ?? null }] : [];
    }),
    columns: [...(state.baseline ? ["Baseline"] : []), ...loras, ...state.folderLoras.map((path) => {
      const normal = path.replace(/\\/g, "/");
      const folder = state.folder.replace(/\\/g, "/").replace(/\/$/, "") + "/";
      return (normal.toLowerCase().startsWith(folder.toLowerCase()) ? normal.slice(folder.length) : normal).replace(/\.[^.]+$/, "");
    })],
    rows: y.ok && y.values.length ? y.values.map(String) : [""],
    rowLabel: axisById(state.y.type)?.label ?? state.y.type,
    baseline: state.baseline, preloadNote: result.preload_note ?? null,
  };
}

/** Follow spatial neighbours even though the worker returns LoRA-major cells. */
export function neighbour(cells: readonly ValidationCell[], index: number, key: string): number {
  const at = cells[index]?.position;
  if (!at) return index;
  const dx = key === "ArrowLeft" ? -1 : key === "ArrowRight" ? 1 : 0;
  const dy = key === "ArrowUp" ? -1 : key === "ArrowDown" ? 1 : 0;
  if (!dx && !dy) return index;
  const next = cells.findIndex(({ position: p }) => p.x === at.x + dx && p.y === at.y + dy && p.z === at.z);
  return next < 0 ? index : next;
}

export function selectCells(selected: readonly number[], index: number, anchor: number, order: readonly number[], toggle: boolean, range: boolean): number[] {
  if (range && anchor >= 0) {
    const a = order.indexOf(anchor), b = order.indexOf(index);
    if (a >= 0 && b >= 0) return [...new Set([...(toggle ? selected : []), ...order.slice(Math.min(a, b), Math.max(a, b) + 1)])];
  }
  return toggle ? selected.includes(index) ? selected.filter((i) => i !== index) : [...selected, index] : [index];
}

/** Column identities stay fixed; a batch records only the columns it requested. */
export interface BatchCell { image: JobImage; infotext: string; seed?: number | null }
export interface Batch {
  id: string;
  prompt: string;
  weight: number;
  seeds: number[];
  status: "pending" | "running" | "done" | "error";
  loras: string[];
  cells: Record<string, BatchCell>;
  crossed: string[];
  rows?: string[];
  rowLabel?: string;
  grids?: JobImage[];
  preloadNote?: string | null;
  error?: string;
}
export interface Session { loras: string[]; crossedLoras: string[]; batches: Batch[]; folder?: string }
export interface BatchDraft { id: string; prompt: string; weight: number; seedCount: number; keepSeeds: boolean; seeds: number[] }

/** Add a picture's prompt and seed as a batch, in the first empty one if there is one. */
export function withBatch(
  drafts: readonly BatchDraft[],
  from: { prompt: string; seed: number | null },
  state: Pick<ValidationState, "weight" | "seedCount">,
): BatchDraft[] {
  const seeds = from.seed !== null && from.seed >= 0 ? [from.seed] : [];
  const part = { prompt: from.prompt, seeds, keepSeeds: seeds.length > 0, seedCount: seeds.length || state.seedCount };
  const at = drafts.findIndex((draft) => !draft.prompt.trim());
  if (at >= 0) return drafts.map((draft, i) => (i === at ? { ...draft, ...part } : draft));
  return [...drafts, { id: crypto.randomUUID(), weight: state.weight, ...part }];
}

export const emptySession = (): Session => ({ loras: [], crossedLoras: [], batches: [] });
/** Dropping the last block also releases the session's fixed column identities. */
export function removeBatch(session: Session, id: string): Session {
  if (!session.batches.some((batch) => batch.id === id)) return session;
  const batches = session.batches.filter((batch) => batch.id !== id);
  return batches.length ? { ...session, batches } : emptySession();
}
export const cellKey = (lora: string, seed: number): string => `${lora}|${seed}`;
export function sessionLoras(state: ValidationState, loras: readonly string[]): string[] {
  return [...new Set([...(state.baseline ? ["None"] : []), ...loras, ...state.folderLoras])];
}
export function nextRunLoras(session: Session): string[] {
  return session.loras.filter((lora) => !session.crossedLoras.includes(lora));
}
export function toggleCell(session: Session, batchId: string, key: string): Session {
  return { ...session, batches: session.batches.map((batch) => batch.id === batchId && batch.cells[key]
    ? { ...batch, crossed: batch.crossed.includes(key) ? batch.crossed.filter((item) => item !== key) : [...batch.crossed, key] } : batch) };
}
export function toggleColumn(session: Session, lora: string): Session {
  if (!session.loras.includes(lora)) return session;
  return { ...session, crossedLoras: session.crossedLoras.includes(lora)
    ? session.crossedLoras.filter((item) => item !== lora) : [...session.crossedLoras, lora] };
}
export function keptCells(session: Session): (BatchCell & { batchId: string; key: string })[] {
  return session.batches.flatMap((batch) => batch.seeds.flatMap((seed) => session.loras.flatMap((lora) => {
    const key = cellKey(lora, seed), cell = batch.cells[key];
    return cell && !batch.crossed.includes(key) && !session.crossedLoras.includes(lora) ? [{ ...cell, batchId: batch.id, key }] : [];
  })));
}

/** Decode positions against this batch, never against the session's X indices. */
export function fillBatch(batch: Batch, result: JobResult): Batch {
  const grids = result.grid_count ?? 1;
  const cells = { ...batch.cells };
  result.images.slice(grids).forEach((image, i) => {
    const position = result.cell_positions?.[i];
    if (!position || position.z !== 0) return;
    const lora = batch.loras[position.x], seed = batch.seeds[position.y];
    if (lora === undefined || seed === undefined) return;
    cells[cellKey(lora, seed)] = { image, infotext: result.infotexts?.[i + grids] ?? "", seed: result.seeds?.[i + grids] ?? seed };
  });
  return { ...batch, status: "done", cells, grids: result.images.slice(0, grids), preloadNote: result.preload_note ?? null };
}

export function loraLabel(lora: string): string {
  const normal = lora.replace(/\\/g, "/");
  return lora === "None" ? "Baseline" : (/^(?:[a-z]:\/|\/)/i.test(normal) ? normal.replace(/^.*\//, "") : normal).replace(/\.(safetensors|pt|ckpt)$/i, "");
}

/** Keep the epoch separate so a shortened label can still emphasise it. */
export function loraParts(lora: string): { name: string; epoch: string | null } {
  const label = loraLabel(lora);
  const epoch = label.match(/\d+$/)?.[0] ?? null;
  return { name: epoch ? label.slice(0, -epoch.length) : label, epoch };
}

export function middleTrim(text: string, max: number): string {
  const limit = Math.max(0, Math.floor(max));
  if (text.length <= limit) return text;
  if (limit < 2) return limit ? "…" : "";
  const tail = Math.min(12, Math.max(1, limit - 2));
  return `${text.slice(0, limit - tail - 1)}…${text.slice(-tail)}`;
}

/** Fixed seed labels and headers do not scale with the image under the pointer. */
export function zoomScroll(scroll: number, pointer: number, fixed: number, ratio: number): number {
  return Math.max(0, (scroll + pointer - fixed) * ratio + fixed - pointer);
}

/** Adapt the session to the existing viewer, heat maps and selection tools. */
export function sessionResult(session: Session): ValidationResult | null {
  if (!session.batches.length) return null;
  const rows: string[] = [], cells: ValidationCell[] = [];
  for (const batch of session.batches) {
    const offset = rows.length;
    rows.push(...(batch.rows ?? batch.seeds.map(String)));
    batch.seeds.forEach((seed, y) => session.loras.forEach((lora, x) => {
      const cell = batch.cells[cellKey(lora, seed)];
      if (cell) cells.push({ ...cell, seed: cell.seed === undefined ? seed : cell.seed,
        batchId: batch.id, key: cellKey(lora, seed), position: { x, y: offset + y, z: 0 } });
    }));
  }
  return { cells, rows, columns: session.loras.map(loraLabel), grids: session.batches.flatMap((batch) => batch.grids ?? []),
    rowLabel: "Seed", baseline: session.loras[0] === "None",
    preloadNote: session.batches.flatMap((batch) => batch.preloadNote ? [batch.preloadNote] : []).join("; ") || null };
}

export const SESSION_KEY = "lunar.validation.session.v1";
type SessionStorage = Pick<Storage, "getItem" | "setItem">;
const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object" && !Array.isArray(value);
const strings = (value: unknown): value is string[] => Array.isArray(value) && value.every((item) => typeof item === "string");
const numbers = (value: unknown): value is number[] => Array.isArray(value) && value.every((item) => Number.isInteger(item) && item >= 0 && item <= 0xffffffff);
const isImage = (value: unknown): value is JobImage => record(value) && ["url", "name", "path", "relative"].every((key) => typeof value[key] === "string");

export function saveSession(session: Session, storage?: SessionStorage): void {
  try { (storage ?? localStorage).setItem(SESSION_KEY, JSON.stringify(session)); } catch { /* Storage can be full or unavailable. */ }
}
export function loadSession(storage?: SessionStorage): Session {
  try {
    const value: unknown = JSON.parse((storage ?? localStorage).getItem(SESSION_KEY) ?? "null");
    if (!record(value) || !strings(value.loras) || new Set(value.loras).size !== value.loras.length ||
      (value.loras.includes("None") && value.loras[0] !== "None") || !strings(value.crossedLoras) ||
      value.crossedLoras.some((lora) => !(value.loras as string[]).includes(lora)) || !Array.isArray(value.batches) ||
      (value.folder !== undefined && typeof value.folder !== "string")) return emptySession();
    const session = value as unknown as Session;
    if (session.batches.length && !session.loras.length) return emptySession();
    const ids = new Set<string>();
    for (const b of value.batches) {
      if (!record(b) || typeof b.id !== "string" || ids.has(b.id) || typeof b.prompt !== "string" || typeof b.weight !== "number" || !Number.isFinite(b.weight) ||
        !numbers(b.seeds) || !b.seeds.length || !strings(b.loras) || !b.loras.length || new Set(b.loras).size !== b.loras.length ||
        b.loras.some((lora) => !session.loras.includes(lora)) || !strings(b.crossed) || !record(b.cells) ||
        !["pending", "running", "done", "error"].includes(String(b.status)) ||
        (b.rows !== undefined && (!strings(b.rows) || b.rows.length !== b.seeds.length)) ||
        (b.rowLabel !== undefined && typeof b.rowLabel !== "string") || (b.error !== undefined && typeof b.error !== "string") ||
        (b.preloadNote !== undefined && b.preloadNote !== null && typeof b.preloadNote !== "string") ||
        (b.grids !== undefined && (!Array.isArray(b.grids) || !b.grids.every(isImage)))) return emptySession();
      ids.add(b.id);
      const keys = new Set(b.loras.flatMap((lora) => (b.seeds as number[]).map((seed) => cellKey(lora, seed))));
      for (const [key, cell] of Object.entries(b.cells)) {
        if (!keys.has(key) || !record(cell) || !isImage(cell.image) || typeof cell.infotext !== "string" ||
          !(cell.seed === undefined || cell.seed === null || typeof cell.seed === "number" && Number.isFinite(cell.seed))) return emptySession();
      }
      if (b.crossed.some((key) => !Object.prototype.hasOwnProperty.call(b.cells, key))) return emptySession();
    }
    // Job ownership cannot survive a reload; completed cells still do.
    return { ...session, batches: session.batches.map((b) => b.status === "pending" || b.status === "running"
      ? { ...b, status: "error", error: "Reloaded before this batch finished" } : b) };
  } catch { return emptySession(); }
}
