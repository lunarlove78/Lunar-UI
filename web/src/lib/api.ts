/** Thin fetch layer. Errors arrive as `{detail}`; 404 means "not built yet". */

import type { BulkEdit, BulkEditResult, DatasetListing } from "./dataset";
import type { CropRect } from "./cropbox";
import type { LoraEntry } from "./fields";
import type { TagItem } from "./tagcomplete";
import type { FileChanges, FileConflict, FilePage, FileStamp } from "./tagfile";
import type {
  TaggerConfig,
  TaggerOptions,
  TaggerPreviewResult,
  TaggerScanResult,
} from "./tagger";
import type {
  ResizeConfig,
  ResizeOptions,
  ResizePlan,
  ResizePresetsResponse,
  ResizeSettings,
} from "./dsresize";

export type { TagItem };

/** One line of `config/my-tags.txt` the server could not read. */
export interface TagParseError {
  line: number;
  message: string;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** Marker: the route does not exist on this build of the server. */
export const MISSING: unique symbol = Symbol("missing route");
export type Missing = typeof MISSING;

/** Narrowing helper, so `.catch(() => MISSING)` does not widen to `symbol`. */
export function isMissing<T>(value: T | Missing): value is Missing {
  return value === MISSING;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError("server unreachable", 0);
  }
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (body && typeof body.detail === "string") detail = body.detail;
      // A script refusal names the axis it is about, so its detail is an
      // object rather than a line. The line inside it is the one to show.
      else if (body?.detail && typeof body.detail.error === "string") detail = body.detail.error;
    } catch {
      /* a non-JSON error body is still an error */
    }
    throw new ApiError(detail, response.status);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function get<T>(path: string): Promise<T> {
  return request<T>(path);
}

/** For what is asked on a timer: an answer that never comes must not end the asking. */
function getInTime<T>(path: string): Promise<T> {
  return request<T>(path, { signal: AbortSignal.timeout(30_000) });
}

export function post<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
}

/**
 * For the routes a parallel backend slice is still building. A 404 hides the
 * feature instead of showing an error, so the UI works before they land.
 */
export function put<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(path, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
}

export function del<T>(path: string): Promise<T> {
  return request<T>(path, { method: "DELETE" });
}

export async function optional<T>(run: () => Promise<T>): Promise<T | Missing> {
  try {
    return await run();
  } catch (error) {
    if (error instanceof ApiError && (error.status === 404 || error.status === 405)) {
      return MISSING;
    }
    throw error;
  }
}

// ---------------------------------------------------------------------------
// shapes
// ---------------------------------------------------------------------------

export interface NamedItem {
  id: string;
  label: string;
  kind?: string;
}

export interface ArchInfo {
  name: string;
  label: string;
  prediction: string;
  ztsnr: boolean;
  latent_channels: number;
  base_size: number;
  min_clip_skip: number;
  /** tokens per text-encoder chunk; absent on an older server, null: no chunking */
  chunk_tokens?: number | null;
  /** false when the text encoder is not CLIP, so clip skip means nothing */
  supports_clip_skip?: boolean;
}

export interface TokenCount {
  tokens: number;
  limit: number;
  /** `[start, end]` character offsets, one per chunk; absent on an older server */
  chunks?: [number, number][];
}

export interface ModelsResponse {
  checkpoints: string[];
  /** split diffusion models, under their bare names; see lib/modelref.ts */
  diffusion_models?: string[];
  /** standalone text encoders, for use with a split diffusion model */
  text_encoders?: string[];
  vae: string[];
  loras: string[];
  embeddings: string[];
  upscalers: NamedItem[];
  /**
   * base type per model ref ("sdxl", "sdxl-vpred", "anima"), for the marks in
   * the model picker; only the recognised ones are here. Absent on an older
   * server.
   */
  arch?: Record<string, string>;
  current: {
    name: string;
    hash?: string;
    kind?: string;
    text_encoder?: string;
    vae?: string;
    arch?: ArchInfo;
  } | null;
  /** the model kept in system RAM, if there is one */
  parked?: string | null;
}

export interface HealthResponse {
  status: string;
  version: string;
  uptime: number;
  /** This process's own token. Absent on an older server. */
  boot?: string;
}

export interface TrainingStatus {
  /** the trainer's page loaded with the server */
  available: boolean;
  /** its Python environment is on disk */
  installed: boolean;
  /** a training run is going */
  active: boolean;
  name: string | null;
  percent: number | null;
}

export interface SystemResponse {
  worker: { state: string; pid?: number };
  gpu: {
    available: boolean;
    name?: string;
    vram_total?: number;
    vram_used?: number;
    vram_free?: number;
    vram_percent?: number;
    worker_reserved?: number | null;
    worker_peak?: number | null;
    vram_cap?: number | null;
    warn_percent?: number;
  };
  vram_warning: { level: string; message: string; at?: number } | null;
  training?: TrainingStatus;
  version?: string;
}

export interface JobImage {
  path: string;
  relative: string;
  url: string;
  name: string;
}

export interface SaveImagesResponse {
  /** Newly copied, and the ones that were in the saved folder already. */
  saved: number;
  already: number;
  /** The saved folder, as a name worth showing. */
  folder: string;
}

export interface JobResult {
  images: JobImage[];
  infotexts: string[];
  seeds: number[];
  elapsed: number;
  /** Seconds each batch-count iteration took; absent from an older worker. */
  batch_times?: number[];
  /** For a plot: how many of the leading images are grids, not cells. */
  grid_count?: number;
  cell_positions?: { x: number; y: number; z: number }[];
  preload_note?: string | null;
}

export interface Job {
  id: string;
  kind: string;
  status: "queued" | "running" | "completed" | "error" | "interrupted" | "cancelled";
  error?: string | null;
  result?: JobResult | null;
}

export interface NetworkItem {
  name: string;
  stem: string;
  rel: string;
  size: number;
  mtime: number;
  preview: string | null;
  activation_text: string;
  /** Null when no sidecar asked for one; the UI's own default then applies. */
  preferred_weight: number | null;
  negative_text: string;
  description: string;
  /** The family a LoRA was trained for ("SDXL", "Pony"...); "" when unknown. */
  base_model?: string;
}

export interface SchemaItem {
  key: string;
  label: string;
  section: string;
  type: "bool" | "int" | "float" | "str" | "choice" | "path";
  choices?: string[];
  min?: number;
  max?: number;
  step?: number;
  help?: string;
  restart?: boolean;
}

export interface SchemaSection {
  id: string;
  label: string;
  items: SchemaItem[];
}

/** What `/api/image_info` reads back out of a dropped file. */
export interface ImageInfoResponse {
  ok: boolean;
  /** The raw A1111 infotext, or null when the image carries none. */
  infotext: string | null;
  params: Record<string, unknown> | null;
  width: number;
  height: number;
  format: string | null;
  /** Metadata we recognised but cannot apply, e.g. "ComfyUI workflow". */
  other: string[];
}

export interface ThemesResponse {
  colors: Record<string, string>;
  presets: Record<string, Record<string, string>>;
  builtins: Record<string, Record<string, string>>;
}

/** What a clear-cache pass did, or on a dry run would do. */
export interface ClearCacheResponse {
  images: number;
  temp_files: number;
  bytes: number;
  /** Files that would not delete: locked, read-only, or a link left alone. */
  skipped: number;
}

export interface TaggerPresetsResponse {
  presets: Record<string, unknown>;
  default: string | null;
}

/** A named piece of prompt text, saved for pasting back in. */
export interface LoraSet {
  name: string;
  loras: LoraEntry[];
}

export interface SavedPrompt {
  name: string;
  text: string;
}

/**
 * A wildcard: `__name__` in a prompt draws one of `words` per image. `seed`
 * absent or null draws from the image seed; a number draws the same words on
 * every image.
 */
export interface Wildcard {
  name: string;
  words: string[];
  seed?: number | null;
}

export interface GenPresetsResponse {
  presets: Record<string, Record<string, unknown>>;
  defaults: Record<string, string | null>;
}

// --- image browser ---

/** Which reader recognised a picture's metadata, or "none" for a bare image. */
export type BrowserSource =
  | "a1111"
  | "comfyui"
  | "novelai"
  | "invokeai"
  | "swarmui"
  | "fooocus"
  | "none";

/** One indexed folder, and how its last scan went. */
export interface BrowserRoot {
  id: number;
  path: string;
  enabled: boolean;
  count: number;
  state: "idle" | "queued" | "scanning" | "error";
  error: string | null;
  last_scan: number | null;
}

export interface BrowserStatus {
  total: number;
  scanning: boolean;
  /** The folder being walked right now, for the status line. */
  current: string | null;
  seen: number;
  parsed: number;
  queued: number;
  roots: BrowserRoot[];
}

/** A search hit: only what a tile needs, not the whole metadata read. */
export interface BrowserItem {
  id: number;
  name: string;
  relpath: string;
  root_id: number;
  width: number | null;
  height: number | null;
  mtime: number;
  source: BrowserSource;
  model: string | null;
}

export interface BrowserSearchResponse {
  total: number;
  items: BrowserItem[];
}

export interface BrowserFacet {
  value: string;
  count: number;
}

export interface BrowserFacetsResponse {
  sources: BrowserFacet[];
  models: BrowserFacet[];
}

/** Everything the detail pane shows for one picture. */
export interface BrowserImage {
  id: number;
  path: string;
  name: string;
  root_id: number;
  width: number;
  height: number;
  size: number;
  mtime: number;
  format: string;
  source: BrowserSource;
  prompt: string;
  negative: string;
  model: string | null;
  sampler: string | null;
  scheduler: string | null;
  steps: number | null;
  cfg: number | null;
  seed: number | null;
  /** The generation parameters as the reader understood them, ready to apply. */
  params: Record<string, unknown> | null;
  infotext: string | null;
  tags: string | null;
  raw: Record<string, string>;
}

export type BrowserSort = "newest" | "oldest" | "name";

export interface BrowserSearchQuery {
  q?: string;
  /** A root id, or null for every root. */
  root?: number | null;
  source?: string;
  model?: string;
  sort?: BrowserSort;
  offset?: number;
  limit?: number;
}

/** The bytes of a thumbnail and of the original, for `src` attributes. */
export function browserThumbUrl(id: number, version?: number): string {
  return version ? `/api/browser/thumb/${id}?v=${Math.round(version)}` : `/api/browser/thumb/${id}`;
}

export function browserFileUrl(id: number): string {
  return `/api/browser/file/${id}`;
}

function browserSearchPath(query: BrowserSearchQuery): string {
  const parts = new URLSearchParams();
  if (query.q) parts.set("q", query.q);
  if (query.root !== undefined && query.root !== null) parts.set("root", String(query.root));
  if (query.source) parts.set("source", query.source);
  if (query.model) parts.set("model", query.model);
  if (query.sort) parts.set("sort", query.sort);
  if (query.offset) parts.set("offset", String(query.offset));
  if (query.limit) parts.set("limit", String(query.limit));
  const search = parts.toString();
  return search ? `/browser/search?${search}` : "/browser/search";
}

export interface ImageOpsEntry {
  rel: string;
  name: string;
  width: number;
  height: number;
  size: number;
  mtime: number;
}
/** undo names the action an edit set can take back, or is null. */
export interface ImageOpsListing { dir: string; images: ImageOpsEntry[]; undo?: string | null }
interface ImageOpsRels { dir: string; rels: string[] }

/** Both image URLs carry the file version, including full images after a crop. */
function imageOpsUrl(kind: "thumb" | "file", dir: string, rel: string, mtime: number, size = 256): string {
  const query = new URLSearchParams({ dir, rel, v: String(mtime) });
  if (kind === "thumb") query.set("size", String(size));
  return `/api/imageops/${kind}?${query}`;
}

export const api = {
  imageOpsList: (body: { dir: string }) => post<ImageOpsListing>("/imageops/list", body),
  imageOpsBucketCrop: (body: { dir: string; rel: string; box: CropRect; width: number; height: number }) =>
    post<ImageOpsEntry>("/imageops/bucket-crop", body),
  imageOpsCaptions: (body: ImageOpsRels & { add: string[]; remove: string[] }) =>
    post<{ changed: number }>("/imageops/captions", body),
  imageOpsCrop: (body: { dir: string; rel: string; box: CropRect; duplicate?: boolean }) =>
    post<{ rel: string }>("/imageops/crop", body),
  imageOpsFlip: (body: ImageOpsRels & { duplicate?: boolean; vertical?: boolean }) =>
    post<{ rels: string[] }>("/imageops/flip", body),
  /** Clockwise. Anything but a quarter turn is cropped so no corner is empty. */
  imageOpsRotate: (body: ImageOpsRels & { degrees: number }) => post<{ rels: string[] }>("/imageops/rotate", body),
  imageOpsDuplicate: (body: ImageOpsRels) => post<{ rels: string[] }>("/imageops/duplicate", body),
  imageOpsDelete: (body: ImageOpsRels) => post<{ deleted: number; undo: string }>("/imageops/delete", body),
  imageOpsUndo: (body: { dir: string }) => post<{ action: string; rels: string[] }>("/imageops/undo", body),
  imageOpsThumb: (dir: string, rel: string, mtime: number, size = 256) => imageOpsUrl("thumb", dir, rel, mtime, size),
  imageOpsFile: (dir: string, rel: string, mtime: number) => imageOpsUrl("file", dir, rel, mtime),
  validationLoras: (folder: string) => get<{ folder: string; loras: { name: string; path: string; size: number; mtime: number }[] }>(`/validation/loras?folder=${encodeURIComponent(folder)}`),
  /** `boot` is new every server process: a restart changes it, a reconnect does not. */
  health: () => get<HealthResponse>("/health"),
  models: () => get<ModelsResponse>("/models"),
  refreshModels: () => post<ModelsResponse>("/models/refresh"),
  setCheckpoint: (name: string, textEncoder = "") =>
    post<{ ok: boolean }>("/checkpoint", { name, text_encoder: textEncoder }),
  setVae: (name: string) => post<{ ok: boolean }>("/vae", { name }),
  samplers: () => get<{ samplers: NamedItem[] }>("/samplers"),
  schedulers: () => get<{ schedulers: NamedItem[] }>("/schedulers"),
  upscalers: () => get<{ upscalers: NamedItem[] }>("/upscalers"),
  system: () => get<SystemResponse>("/system"),
  txt2img: (body: unknown) => post<{ ok: boolean; job_id: string; job: Job }>("/txt2img", body),
  img2img: (body: unknown) => post<{ ok: boolean; job_id: string; job: Job }>("/img2img", body),
  extras: (body: unknown) => post<{ ok: boolean; job_id: string; job: Job }>("/extras", body),
  /** A script run: one of the two bodies above, wrapped in its axes. */
  xyz: (body: unknown) =>
    post<{ ok: boolean; job_id: string; job: Job; cells: number }>("/xyz", body),
  job: (id: string) => get<Job>(`/jobs/${encodeURIComponent(id)}`),
  interrupt: () => post<{ ok: boolean }>("/interrupt"),
  /** End the sampling pass in hand and keep its picture as it stands. */
  skip: () => post<{ ok: boolean }>("/skip"),
  /** Drop one side's models. 409 while a job is running. */
  unload: (scope: "gen" | "tagger") => post<{ ok: boolean }>(`/unload?scope=${scope}`),
  stopUnload: () => post<{ path: string; reason?: string; elapsed?: number }>("/stop_unload"),
  settings: () => get<{ settings: Record<string, unknown>; overrides: Record<string, unknown> }>(
    "/settings",
  ),
  writeSettings: (values: Record<string, unknown>) =>
    post<{ ok: boolean; overrides: Record<string, unknown> }>("/settings", values),
  /** Drop the user overrides for `keys`, leaving the shipped defaults. */
  resetSettings: (keys: string[]) =>
    post<{ ok: boolean; overrides: Record<string, unknown>; restart: string[] }>(
      "/settings/reset",
      { keys },
    ),
  /** The palette: the colours in force, the user's presets, and the built-ins. */
  themes: () => get<ThemesResponse>("/themes"),
  writeThemeColors: (colors: Record<string, string>) =>
    put<{ ok: boolean; colors: Record<string, string> }>("/themes/colors", { colors }),
  writeThemePreset: (name: string, colors: Record<string, string>) =>
    put<{ ok: boolean; presets: Record<string, Record<string, string>> }>(
      `/themes/presets/${encodeURIComponent(name)}`,
      { colors },
    ),
  deleteThemePreset: (name: string) =>
    del<{ ok: boolean; presets: Record<string, Record<string, string>> }>(
      `/themes/presets/${encodeURIComponent(name)}`,
    ),
  /** Every saved generation preset, per tab, and each tab's default. */
  genPresets: () => get<GenPresetsResponse>("/gen-presets"),
  writeGenPreset: (tab: string, name: string, params: unknown) =>
    put<GenPresetsResponse>(
      `/gen-presets/${encodeURIComponent(tab)}/${encodeURIComponent(name)}`,
      { params },
    ),
  deleteGenPreset: (tab: string, name: string) =>
    del<GenPresetsResponse>(
      `/gen-presets/${encodeURIComponent(tab)}/${encodeURIComponent(name)}`,
    ),
  /**
   * The tab is the last segment on purpose: a preset may be named "default",
   * and /gen-presets/{tab}/default would then be two routes deep in one path.
   */
  writeGenPresetDefault: (tab: string, name: string | null) =>
    put<GenPresetsResponse>(`/gen-presets/default/${encodeURIComponent(tab)}`, { name }),
  /** The Prompts list under Generate. Missing on a server older than it. */
  savedPrompts: () => optional(() => get<{ prompts: SavedPrompt[] }>("/prompts")),
  writeSavedPrompt: (name: string, text: string) =>
    put<{ prompts: SavedPrompt[] }>(`/prompts/${encodeURIComponent(name)}`, { text }),
  deleteSavedPrompt: (name: string) =>
    del<{ prompts: SavedPrompt[] }>(`/prompts/${encodeURIComponent(name)}`),
  /** The Wildcards popup. The whole list goes back on every change. */
  wildcards: () => optional(() => get<{ wildcards: Wildcard[] }>("/wildcards")),
  writeWildcards: (wildcards: Wildcard[]) =>
    put<{ wildcards: Wildcard[] }>("/wildcards", { wildcards }),
  loraSets: () => optional(() => get<{ sets: LoraSet[] }>("/lora-sets")),
  writeLoraSet: (name: string, loras: LoraEntry[]) =>
    put<{ sets: LoraSet[] }>(`/lora-sets/${encodeURIComponent(name)}`, { loras }),
  deleteLoraSet: (name: string) =>
    del<{ sets: LoraSet[] }>(`/lora-sets/${encodeURIComponent(name)}`),
  parseInfotext: (text: string) =>
    post<{ ok: boolean; params: Record<string, unknown> }>("/infotext/parse", { text }),
  /** The file itself is the body: one image, nothing to wrap it in. */
  imageInfo: (file: Blob) =>
    request<ImageInfoResponse>("/image_info", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    }),
  /** The newest image in the outputs folder; `ok` is false when there is none. */
  lastOutput: () =>
    optional(() => get<Partial<ImageInfoResponse> & { ok: boolean; name?: string }>("/last-output")),

  // --- routes the backend slice may not have landed yet ---
  schema: () => optional(() => get<{ sections: SchemaSection[] }>("/settings/schema")),
  networks: (kind: "lora" | "embeddings" | "checkpoints") =>
    optional(() => get<{ items: NetworkItem[] }>(`/networks/${kind}`)),
  /** The user's own default LoRA weights, keyed by folded stem. */
  loraDefaults: () => optional(() => get<{ defaults: Record<string, number> }>("/lora-defaults")),
  /** Store one LoRA's default weight; a null weight removes it. */
  setLoraDefault: (name: string, weight: number | null) =>
    put<{ ok: boolean; defaults: Record<string, number> }>("/lora-defaults", { name, weight }),
  tokens: (text: string, chunk?: number) =>
    optional(() => post<TokenCount>("/tokens", chunk === undefined ? { text } : { text, chunk })),
  openFolder: (path?: string) => optional(() => post<unknown>("/open_folder", path ? { path } : {})),
  openSavedFolder: () => optional(() => post<unknown>("/open_folder", { target: "saved" })),
  /** Copy finished images into the saved folder, keeping their subfolder. */
  saveImages: (paths: string[]) => optional(() => post<SaveImagesResponse>("/save-image", { paths })),
  /**
   * Count, or with `dryRun` false actually delete, the scratch files and every
   * image in the output folder except the saved folder. Local only, and refused while generating.
   */
  clearCache: (dryRun: boolean) =>
    optional(() => post<ClearCacheResponse>("/clear-cache", { dry_run: dryRun })),
  /**
   * Stop the back end so the launcher starts a fresh one. `ok` is false when
   * nothing is watching for it to exit, and the caller reloads the page
   * instead.
   */
  restart: () => optional(() => post<{ ok: boolean; reason?: string; training?: boolean }>("/restart")),

  // --- tagger ---
  /** The mode list, the caption tables, the model states and a whole default config. */
  taggerOptions: () => get<TaggerOptions>("/tagger/options"),
  /** How many images are in a folder, and how many already carry a .txt. */
  taggerScan: (body: { input_dir: string }) =>
    post<TaggerScanResult>("/tagger/scan", body),
  /** Every image in a folder beside the text of its tag file. */
  taggerDataset: (body: { input_dir: string }) =>
    post<DatasetListing>("/tagger/dataset", body),
  /** Save one tag file as typed. */
  taggerDatasetText: (body: { input_dir: string; rel: string; text: string }) =>
    put<{ ok: boolean; rel: string; text: string }>("/tagger/dataset/text", body),
  /** One edit across many tag files. A dry run writes nothing. */
  taggerDatasetEdit: (body: {
    input_dir: string;
    edit: BulkEdit;
    rels: string[] | null;
    dry_run: boolean;
  }) => post<BulkEditResult>("/tagger/dataset/edit", body),
  /** Take one tag out of every tag file in the folder. The token undoes it, once. */
  taggerRemoveTag: (body: {
    input_dir: string;
    tag: string;
  }) => post<{ ok: boolean; changed: number; token: string }>("/tagger/dataset/remove-tag", body),
  taggerUndoRemove: (token: string) =>
    post<{ ok: boolean; restored: number; skipped: number }>("/tagger/dataset/remove-tag/undo", {
      token,
    }),
  /** One image, run through the whole pipeline; writes nothing to disk. */
  taggerPreview: (image: string, config: TaggerConfig) =>
    post<TaggerPreviewResult>("/tagger/preview", { image, config }),
  /** Queue the folder. The job speaks the same events every other job does. */
  taggerStart: (config: TaggerConfig) =>
    post<{ ok: boolean; job_id: string; job: Job }>("/tagger/start", { config }),
  // --- tagger: dataset resize ---
  resizeOptions: () => get<ResizeOptions>("/tagger/resize/options"),
  resizePlan: (config: ResizeConfig) =>
    post<ResizePlan & { ok: boolean }>("/tagger/resize/plan", { config }),
  resizeStart: (config: ResizeConfig) =>
    post<{ ok: boolean; job_id: string; job: Job }>("/tagger/resize/start", { config }),
  writeResizePreset: (name: string, settings: ResizeSettings) =>
    put<ResizePresetsResponse>(`/tagger/resize/presets/${encodeURIComponent(name)}`, settings),
  deleteResizePreset: (name: string) =>
    del<ResizePresetsResponse>(`/tagger/resize/presets/${encodeURIComponent(name)}`),
  writeResizePresetDefault: (name: string | null) =>
    put<ResizePresetsResponse>("/tagger/resize/presets-default", { name }),

  /** Every saved Tagger preset, and which one the tab starts from. */
  taggerPresets: () => get<TaggerPresetsResponse>("/tagger/presets"),
  writeTaggerPreset: (name: string, snapshot: unknown) =>
    put<TaggerPresetsResponse>(`/tagger/presets/${encodeURIComponent(name)}`, snapshot),
  deleteTaggerPreset: (name: string) =>
    del<TaggerPresetsResponse>(`/tagger/presets/${encodeURIComponent(name)}`),
  /**
   * Its own path rather than /tagger/presets/default, so a preset named
   * "default" cannot shadow it.
   */
  writeTaggerPresetDefault: (name: string | null) =>
    put<TaggerPresetsResponse>("/tagger/presets-default", { name }),

  // --- tag autocomplete ---
  tagFileRows: (file: string, query: string, offset: number, limit = 100, signal?: AbortSignal) =>
    request<FilePage>(`/tags/file/rows?${new URLSearchParams({ file, q: query, offset: String(offset), limit: String(limit) })}`, { signal }),
  tagFileCheck: (file: string, text: string, skipId?: number, signal?: AbortSignal) =>
    request<{ conflicts: FileConflict[] }>(`/tags/file/check?${new URLSearchParams({ file, text, ...(skipId === undefined ? {} : { skip_id: String(skipId) }) })}`, { signal }),
  saveTagFile: (file: string, changes: FileChanges, expect: FileStamp) =>
    post<FileStamp & { ok: boolean; total: number }>("/tags/file/save", { file, changes, expect }),
  /** Completions for a half-typed tag. `signal` aborts a stale keystroke. */
  tagSearch: (query: string, limit: number, signal?: AbortSignal) =>
    optional(() =>
      request<{ items: TagItem[] }>(
        `/tags/search?q=${encodeURIComponent(query)}&limit=${limit}`,
        { signal },
      ),
    ),
  /** Count one pick, so the next search can rank it above a bigger tag. */
  tagUsed: (name: string) => optional(() => post<{ ok: boolean; used: number }>("/tags/used", { name })),
  tagFiles: () => optional(() => get<{ files: string[] }>("/tags/files")),
  myTags: () => optional(() => get<{ text: string }>("/tags/user")),
  writeMyTags: (text: string) =>
    optional(() => put<{ ok: boolean; errors: TagParseError[] }>("/tags/user", { text })),
  addMyTag: (tag: string, replacement?: string) =>
    optional(() =>
      post<{ ok: boolean; line: string }>("/tags/user/add", { tag, replacement }),
    ),
  /** Every tag a prompt named, in one write. Reports how many were new. */
  addMyTags: (tags: string[]) =>
    optional(() => post<{ added: number }>("/tags/user/add-many", { tags })),
  removeMyTags: (tags: string[]) =>
    optional(() => post<{ removed: number }>("/tags/user/remove-many", { tags })),

  // --- image browser ---
  /** Every indexed folder. A 404 here means this build has no browser at all. */
  browserRoots: () => get<{ roots: BrowserRoot[] }>("/browser/roots"),
  /** Add a folder. A bad path comes back as a 400 whose detail is the reason. */
  browserAddRoot: (path: string) =>
    post<{ ok: boolean; root: BrowserRoot }>("/browser/roots", { path }),
  browserRemoveRoot: (id: number) => del<{ ok: boolean }>(`/browser/roots/${id}`),
  /** Null rescans every root; an id rescans that one. */
  browserRescan: (rootId: number | null) =>
    post<{ ok: boolean }>("/browser/rescan", { root_id: rootId }),
  browserStatus: () => getInTime<BrowserStatus>("/browser/status"),
  browserSearch: (query: BrowserSearchQuery) =>
    getInTime<BrowserSearchResponse>(browserSearchPath(query)),
  browserFacets: (root?: number | null) =>
    get<BrowserFacetsResponse>(
      root === undefined || root === null ? "/browser/facets" : `/browser/facets?root=${root}`,
    ),
  browserImage: (id: number) => get<BrowserImage>(`/browser/image/${id}`),
  /** Show one picture in the system file manager. */
  browserOpen: (id: number) => post<{ ok: boolean }>(`/browser/open/${id}`),
  browserCleanJpg: (id: number) => post<{ path: string | null }>(`/browser/image/${id}/clean-jpg`),
  /** Copy one picture into Lunar's templates folder, which the Browser then lists. */
  browserSaveTemplate: (id: number) => post<{ ok: boolean; name: string }>(`/browser/image/${id}/template`),
  /** Show one indexed folder in the host's file manager. */
  browserOpenRoot: (id: number) => post<{ ok: boolean }>(`/browser/roots/${id}/open`),
  /** Every tag the index has read, most used first. Absent on an older server. */
  browserTags: (root?: number | null) =>
    optional(() =>
      get<{ tags: BrowserFacet[] }>(
        root === undefined || root === null ? "/browser/tags" : `/browser/tags?root=${root}`,
      ),
    ),

  /**
   * Keep a picture that was never generated: it is written into outputs under
   * the house naming and then copied to the saved folder, so Save on the
   * Sketch tab means what Save means everywhere else.
   */
  saveUpload: (image: string, infotext?: string, kind?: string, jpeg?: boolean) =>
    optional(() =>
      post<SaveImagesResponse & { relative: string; name: string; url: string }>(
        "/save-upload",
        { image, infotext: infotext ?? "", kind: kind ?? "sketch", jpeg },
      ),
    ),
};
