import { batch, computed, signal, type Signal } from "@preact/signals";
import {
  api,
  isMissing,
  type ArchInfo,
  type Job,
  type JobImage,
  type NamedItem,
  type NetworkItem,
  type SchemaSection,
  type SystemResponse,
  type TrainingStatus,
} from "./api";
import {
  buildTxt2ImgBody,
  DEFAULT_FIELDS,
  seedOf,
  type Fields,
  type SeedKey,
  type SeedState,
} from "./fields";
import { isDiffusionRef, modelOptions, modelRefs } from "./modelref";
import {
  buildSnapshot,
  readPromptHeights,
  readSnapshot,
  type GenSnapshot,
  type Img2ImgSnapshot,
  type PromptHeights,
} from "./genpresets";
import {
  buildExtrasBody,
  DEFAULT_EXTRAS,
  type ExtrasParams,
} from "./extras";
import {
  buildImg2ImgBody,
  DEFAULT_IMG2IMG,
  type Img2ImgMode,
  type Img2ImgParams,
  type SizeMode,
} from "./img2img";
import {
  dropQueued,
  finishJob,
  jobTabOf,
  noteJob,
  NO_JOBS,
  startJob,
  type JobQueueState,
} from "./jobqueue";
import { exportMask, resetMask } from "./mask";
import {
  normalizeFolderSelection,
  normalizeSubTab,
  splitLoraTags,
  splitMissing,
  type FolderSelection,
  type NetworkKind,
  type SubTab,
} from "./networks";
import { DEFAULT_UPSCALE, type UpscaleParams } from "./upscale";
import {
  emptyOutputs,
  emptyOutput,
  applyResult,
  patchOutput,
  routeResult,
  savedLabel,
  selectedIndex,
  viewedInfotext,
  viewedSelectionPatch,
  type GenTab as GalleryTab,
  type OutputMap,
  type TabOutput,
} from "./outputs";
import { noteFinished, notePlanned } from "./genlog";
import { forget, load, mergeKnown, save } from "./persist";
import { DEFAULT_REFERENCE, withReference, type ReferenceBox, type ReferenceSettings } from "./reference";
import { fitSide, scaledSize } from "./resize";
import { noteRecentLoras } from "./recentloras";
import { doneVolume, playDone, shouldPlayDone } from "./sound";
import { applyColors, colorsFromSettings } from "./theme";
import {
  applyLoraWeights,
  buildXyzBody,
  freeLoras,
  overlapLoras,
  normalizeXyz,
  parseValues,
  axisById,
  validate as validateXyz,
  xyzFromInfotext,
  type AxisName,
  type AxisState,
  type XyzContext,
  type XyzOptions,
  type XyzState,
} from "./xyz";
import { buildValidationBody, DEFAULT_VALIDATION, seedsForRun, validationError, emptySession, fillBatch, loadSession, removeBatch, saveSession, sessionLoras, sessionResult, nextRunLoras, validationContext, type ValidationState, type Session, type Batch, type BatchDraft } from "./validation";

type GenTab = GalleryTab | "validation";

// ---------------------------------------------------------------------------
// keys older builds wrote and this one no longer does
//
// The form is not restored from the last session any more: a tab starts from
// its default preset, or from the stock defaults. The entries those builds
// left behind are dropped once, on startup, so a browser is not carrying a
// stale form around for ever.
// ---------------------------------------------------------------------------
for (const dead of ["fields", "upscale", "upscaleImg2img", "xyz"]) forget(dead);

// ---------------------------------------------------------------------------
// catalogues
// ---------------------------------------------------------------------------
export const checkpoints = signal<string[]>([]);
/**
 * Split diffusion models, under their bare names. They share the checkpoint
 * dropdown, where they are listed after the checkpoints with a
 * `diffusion_models/` id; see lib/modelref.ts for the one naming rule.
 */
export const diffusionModels = signal<string[]>([]);
/** Standalone text encoders, only meaningful for a split diffusion model. */
export const textEncoders = signal<string[]>([]);
export const vaes = signal<string[]>([]);
export const upscalers = signal<NamedItem[]>([]);
export const samplers = signal<NamedItem[]>([]);
export const schedulers = signal<NamedItem[]>([]);
export const currentModel = signal<{
  name: string;
  kind?: string;
  text_encoder?: string;
  arch?: ArchInfo;
} | null>(null);

/**
 * Base type per model ref, for the marks in the model picker: "sdxl",
 * "sdxl-vpred" or "anima". Only the models the server recognised are in here,
 * so a missing key means "unknown" and wears no mark.
 */
export const modelArch = signal<Record<string, string>>({});

/** Everything the checkpoint dropdown offers: checkpoints, then diffusion models. */
export const checkpointOptions = computed(() =>
  modelOptions(checkpoints.value, diffusionModels.value),
);

export const modelsLoading = signal(false);
/** A checkpoint load asked for from the top bar is in flight. */
export const checkpointLoading = signal(false);

export const schema = signal<SchemaSection[] | null>(null);
export const settingsValues = signal<Record<string, unknown>>({});
export const settingsOverrides = signal<Record<string, unknown>>({});

export const networks = signal<Record<NetworkKind, NetworkItem[] | null>>({
  lora: null,
  embeddings: null,
});

// ---------------------------------------------------------------------------
// live state
// ---------------------------------------------------------------------------
export const system = signal<SystemResponse | null>(null);
export const connected = signal(false);
export const workerState = signal<string>("unknown");

export const progress = signal({ step: 0, steps: 0, itS: 0, eta: 0 });
export const hiresPass = signal<{ width: number; height: number; upscaler: string } | null>(null);

export const notice = signal<{ tone: "info" | "warn" | "error"; text: string } | null>(null);
export const vramWarning = signal<string | null>(null);
/** What the trainer is doing. Null until the server has said. */
export const training = signal<TrainingStatus | null>(null);

/** Which prompt box an extra-network card should write into. */
export const promptFocus = signal<"prompt" | "negative_prompt">("prompt");

export type Tab =
  | "txt2img"
  | "img2img"
  | "inpaint"
  | "sketch"
  | "extras"
  | "pnginfo"
  | "tagger"
  | "utility"
  | "validation"
  | "browser"
  | "train"
  | "settings";

export const tab = signal<Tab>("txt2img");
/**
 * The sub-tab under the prompt row. Run through the normaliser rather than
 * set flat, so an id left behind by an older build -- "checkpoints", say --
 * lands on a tab that still exists instead of showing nothing.
 */
export const subTab = signal<SubTab>(normalizeSubTab("generation"));

export function setSubTab(value: unknown): void {
  subTab.value = normalizeSubTab(value);
}

/**
 * The folder picked in the Lora & TI column, kept the way the Script block's
 * open state is kept: the panel is unmounted by every trip to another tab, and
 * landing back at "All" each time would undo the narrowing you just did.
 */
export const networkFolder = signal<FolderSelection | null>(
  normalizeFolderSelection(load("networkFolder", null as unknown)),
);

export function setNetworkFolder(selection: FolderSelection | null): void {
  networkFolder.value = selection;
  save("networkFolder", selection);
}
export const lightbox = signal<number | null>(null);

// ---------------------------------------------------------------------------
// per-tab output
//
// txt2img, img2img and Inpaint each keep their own gallery, selection,
// infotexts, seeds, timing and live preview. A job is tagged with the tab that
// started it, so switching tabs mid-run never redirects where its results land
// and no tab ever shows another one's pictures.
// ---------------------------------------------------------------------------
const LAST_SEED_KEY: Record<GenTab, string> = {
  txt2img: "lastSeed",
  img2img: "lastSeedImg2img",
  inpaint: "lastSeedInpaint",
  // Extras never generates a seed; the key exists so the map is total.
  extras: "lastSeedExtras",
  validation: "lastSeedValidation",
};

function initialOutputs(): OutputMap & { validation: TabOutput } {
  const map = { ...emptyOutputs(), validation: emptyOutput() };
  map.txt2img.lastSeed = load(LAST_SEED_KEY.txt2img, null as number | null);
  map.img2img.lastSeed = load(LAST_SEED_KEY.img2img, null as number | null);
  map.inpaint.lastSeed = load(LAST_SEED_KEY.inpaint, null as number | null);
  return map;
}

export const outputs = signal(initialOutputs());
export const validationSession = signal<Session>(loadSession());
export const validationState = signal<ValidationState>({ ...DEFAULT_VALIDATION, y: { ...DEFAULT_VALIDATION.y },
  baseline: validationSession.value.batches.length ? validationSession.value.loras[0] === "None" : DEFAULT_VALIDATION.baseline,
  folder: validationSession.value.folder ?? "",
  folderLoras: validationSession.value.batches.length ? validationSession.value.loras.filter((lora) => /^(?:[a-z]:[\\/]|\/|\\\\)/i.test(lora)) : [], seeds: [] });
export const validationResults = computed(() => sessionResult(validationSession.value));
export const validationMode = signal<"batch" | "all">("batch");
export const validationDrafts = signal<BatchDraft[]>([]);
export const validationPostError = signal("");
const validationPosting = signal(false);
const earlyValidationJobs = new Map<string, Job>();
export const validationJobs = signal<Record<string, { batchId: string }>>({});
export const validationBusy = computed(() => validationPosting.value || Object.keys(validationJobs.value).length > 0);
export function setValidationSession(session: Session): void {
  validationSession.value = session;
  saveSession(session);
}
function patchValidationBatch(id: string, update: (batch: Batch) => Batch): void {
  const session = validationSession.value;
  setValidationSession({ ...session, batches: session.batches.map((b) => b.id === id ? update(b) : b) });
}
export function newValidationSession(): void {
  if (validationBusy.value) return;
  setValidationSession(emptySession());
}
export function setValidation(patch: Partial<ValidationState>): void {
  if (validationSession.value.batches.length) {
    const { baseline: _baseline, folder: _folder, folderLoras: _folderLoras, ...unlocked } = patch;
    patch = unlocked;
  }
  validationState.value = { ...validationState.value, ...patch };
}
/** Which tab the job currently in flight belongs to. */
export const jobTab = signal<GenTab>("txt2img");

// ---------------------------------------------------------------------------
// the queue
//
// The server takes up to `engine.queue_limit` jobs and runs them one at a
// time, so "busy" is not one flag any more. The job on the worker belongs to
// one tab: that tab shows Interrupt and owns the progress bar, the preview and
// the results. Every other tab keeps a live Generate, and what it posts waits
// its turn -- which is why the owner of each job is tracked by id rather than
// guessed from whichever tab happens to be in view.
// ---------------------------------------------------------------------------
/** How many jobs the server has taken and not finished, the running one included. */
export const queued = signal(0);

/** The jobs in flight, and the tab each was posted from. */
export const jobs = signal<JobQueueState>(NO_JOBS);

/**
 * A tab whose POST is still in flight and whose job will start the moment the
 * server takes it, so the button it was clicked on reads as Interrupt at once
 * rather than a beat later, when the worker's first event lands.
 */
const submitted = signal<GenTab | null>(null);

/** The queue is not drained: a job is running, or waiting to. */
export const running = computed(
  () => jobs.value.current !== null || queued.value > 0 || submitted.value !== null,
);

/** The one tab that shows Interrupt: the job on the worker is its own. */
export const runningTab = computed<GenTab | null>(() =>
  jobs.value.current !== null ? (validationJobs.value[jobs.value.current] ? "validation" : jobTab.value) : submitted.value,
);

/** How many jobs are waiting behind the one on the worker. */
export const waiting = computed(() =>
  Math.max(0, queued.value - (jobs.value.current !== null ? 1 : 0)),
);

/** Whether this tab's own job is the one in flight, so Generate is not live. */
function tabBusy(which: GenTab): boolean {
  return runningTab.value === which;
}

/** Remember which tab a job we have just posted belongs to. */
function noteSubmitted(id: string, which: GenTab): void {
  batch(() => {
    jobs.value = noteJob(jobs.value, id, which === "validation" ? "txt2img" : which);
    // The worker can pick a job up before its POST answers, in which case the
    // events came in with nothing to route them by: name the tab now.
    if (jobs.value.current === id) jobTab.value = which;
  });
}

/** The worker has picked a job up: its tab owns the readouts from here. */
export function noteRunning(id: string): void {
  batch(() => {
    jobs.value = startJob(jobs.value, id);
    const which = jobTabOf(jobs.value, id);
    if (validationJobs.value[id] || (!which && validationPosting.value)) jobTab.value = "validation";
    else if (which) jobTab.value = which;
    const validation = validationJobs.value[id];
    if (validation) patchValidationBatch(validation.batchId, (b) => ({ ...b, status: "running" }));
    submitted.value = null;
  });
}

/**
 * The waiting jobs were dropped. The one on the worker is not stopped by a
 * queue clear, so it keeps its place in the count and ends on its own.
 */
export function noteQueueCleared(): void {
  batch(() => {
    for (const [id, validation] of Object.entries(validationJobs.value)) {
      if (id === jobs.value.current) continue;
      patchValidationBatch(validation.batchId, (b) => ({ ...b, status: "error", error: "Cancelled from queue" }));
    }
    validationJobs.value = Object.fromEntries(Object.entries(validationJobs.value).filter(([id]) => id === jobs.value.current));
    jobs.value = dropQueued(jobs.value);
    submitted.value = null;
    queued.value = jobs.value.current === null ? 0 : 1;
    xyzCell.value = null;
  });
}

/** The output-owning tab in view; the others keep showing txt2img's. */
export const genTab = computed<GenTab>(() => {
  if (tab.value === "validation") return "validation";
  if (tab.value === "img2img") return "img2img";
  if (tab.value === "inpaint") return "inpaint";
  if (tab.value === "extras") return "extras";
  return "txt2img";
});
export const activeOutput = computed<TabOutput>(() => outputs.value[genTab.value]);
export const activeIndex = computed(() => selectedIndex(activeOutput.value));

export function patchTabOutput(target: GenTab, patch: Partial<TabOutput>): void {
  outputs.value = target === "validation"
    ? { ...outputs.value, validation: { ...outputs.value.validation, ...patch } }
    : { ...outputs.value, ...patchOutput(outputs.value, target, patch) };
}

/** The live preview belongs to the running job, not to the tab in view. */
export function setPreview(url: string | null): void {
  patchTabOutput(jobTab.value, { preview: url });
}

export function selectImage(index: number): void {
  patchTabOutput(genTab.value, { selected: index });
}

/**
 * Empty every tab's gallery, because the files behind it are gone.
 *
 * Clearing the cache deletes the images the galleries and the history strips
 * are pointing at, so keeping them on screen would leave three tabs of broken
 * pictures. The last seed is not a file and stays: Reuse seed still means
 * something after the pictures have gone.
 */
export function clearOutputViews(): void {
  setValidationSession(emptySession());
  const next = { ...outputs.value };
  for (const key of Object.keys(next) as GenTab[]) {
    next[key] = {
      ...next[key],
      images: [],
      infotexts: [],
      seeds: [],
      selected: 0,
      preview: null,
      history: [],
      view: "batch",
      historySelected: 0,
      followLive: true,
    };
  }
  outputs.value = next;
}

/** Step the source that is on show, be it the batch or the history strip. */
export function selectViewed(target: GenTab, index: number): void {
  patchTabOutput(target, viewedSelectionPatch(outputs.value[target], index));
}

// ---------------------------------------------------------------------------
// form state, one whole form per generation tab
//
// txt2img, img2img and Inpaint each own a full set of fields. Switching tabs
// is no longer a change of what happens to the same form: a prompt, a size or
// a seed set up for a composition means something different to a picture you
// are repainting, and a preset saved for one tab would be meaningless if
// another tab could overwrite half of it by being visited.
//
// Nothing here is restored from the last session. A tab starts from its
// default preset if it has one, and from the stock defaults otherwise.
// ---------------------------------------------------------------------------
/** Generation and Validation own forms; Extras has no prompt or seed. */
export type SeedTab = "txt2img" | "img2img" | "inpaint" | "validation";

export const GEN_TABS: readonly SeedTab[] = ["txt2img", "img2img", "inpaint", "validation"];

/** Whether this tab owns a form. */
function isGenTab(value: unknown): value is SeedTab {
  return GEN_TABS.includes(value as SeedTab);
}

/** Inpaint starts from the same numbers img2img does; only the tools differ. */
export const tabFields: Record<SeedTab, Signal<Fields>> = {
  txt2img: signal<Fields>({ ...DEFAULT_FIELDS }),
  img2img: signal<Fields>({ ...DEFAULT_FIELDS }),
  inpaint: signal<Fields>({ ...DEFAULT_FIELDS }),
  validation: signal<Fields>({ ...DEFAULT_FIELDS }),
};

/**
 * The generation tab last in view. Settings, PNG Info and Extras have no form
 * of their own, and the top bar is on screen there too: it keeps showing the
 * tab you came from rather than snapping back to txt2img behind your back.
 */
const lastGenTab = signal<SeedTab>("txt2img");
tab.subscribe((value) => {
  if (isGenTab(value)) lastGenTab.value = value;
});

/** Whose form the shared controls are editing. */
export const fieldsTab = computed<SeedTab>(() =>
  isGenTab(tab.value) ? tab.value : lastGenTab.value,
);

/** The form in view. Read-only: write through `setField` and friends. */
export const fields = computed<Fields>(() => tabFields[fieldsTab.value].value);

/**
 * Whether the model this tab names is a split diffusion model, which is the
 * only case where a text encoder has to be picked as well.
 */
export const needsTextEncoder = computed(() => isDiffusionRef(fields.value.checkpoint));

/**
 * The text encoder dropdown. A full checkpoint carries its own, so the blank
 * option is what it normally sits on and naming a file is an override. A split
 * diffusion model has nothing to fall back to, so the blank option is not
 * offered for one at all.
 */
export const textEncoderOptions = computed(() => {
  const listed = textEncoders.value.map((name) => ({ id: name, label: name }));
  if (needsTextEncoder.value) return listed;
  return [{ id: "", label: "Built-in" }, ...listed];
});

/**
 * The VAE dropdown. The server's list starts with two choices that are not
 * files at all, and next to a column of .safetensors names they read like
 * two more of them; said in full, and with the files under a heading of
 * their own, the baked-in choice is the one that looks different. The stored
 * values are the server's own names, untouched.
 */
export const vaeOptions = computed<{ id: string; label: string; group?: string }[]>(() =>
  vaes.value.map((name) => {
    if (name === "Automatic") return { id: name, label: "Baked in" };
    if (name === "None") return { id: name, label: "No VAE" };
    return { id: name, label: name, group: "VAE files" };
  }),
);

export function setField<K extends keyof Fields>(
  key: K,
  value: Fields[K],
  target: SeedTab = fieldsTab.peek(),
): void {
  if (target === "validation" && key === "loras" && validationSession.value.batches.length) return;
  const box = tabFields[target];
  box.value = { ...box.value, [key]: value };
}

export function setFields(
  patch: Partial<Fields>,
  target: SeedTab = fieldsTab.peek(),
): void {
  if (target === "validation" && validationSession.value.batches.length) {
    const { loras: _loras, ...unlocked } = patch;
    patch = unlocked;
  }
  const box = tabFields[target];
  box.value = { ...box.value, ...patch };
}

// ---------------------------------------------------------------------------
// prompt box heights
//
// The native resize handle is the control; this only remembers where it was
// left. Per tab and per box, in the browser so a reload does not put the boxes
// back to three rows, and in a preset so a way of working travels with it.
// ---------------------------------------------------------------------------
const PROMPT_HEIGHT_KEY = "prompt-heights";

/**
 * What the browser remembers for one tab. A hand-edited or stale entry must
 * never make a box unusable, so it is read exactly as a preset's is.
 */
function savedPromptHeights(which: SeedTab): PromptHeights {
  const saved = load<Record<string, unknown>>(PROMPT_HEIGHT_KEY, {});
  return readPromptHeights(saved[which]) ?? {};
}

export const tabPromptHeights: Record<SeedTab, Signal<PromptHeights>> = {
  txt2img: signal<PromptHeights>(savedPromptHeights("txt2img")),
  img2img: signal<PromptHeights>(savedPromptHeights("img2img")),
  inpaint: signal<PromptHeights>(savedPromptHeights("inpaint")),
  validation: signal<PromptHeights>(savedPromptHeights("validation")),
};

function savePromptHeights(): void {
  const out: Record<string, PromptHeights> = {};
  for (const which of GEN_TABS) out[which] = tabPromptHeights[which].value;
  save(PROMPT_HEIGHT_KEY, out);
}

/** The height the box in view was left at, or undefined for the stock rows. */
export function promptHeight(which: keyof PromptHeights): number | undefined {
  return tabPromptHeights[fieldsTab.value].value[which];
}

/**
 * Remember a height. A write that says what is already stored is dropped, so
 * the stored height, the inline style and the box's resize observer cannot
 * chase each other round.
 */
export function setPromptHeight(
  which: keyof PromptHeights,
  px: number,
  target: SeedTab = fieldsTab.peek(),
): void {
  const box = tabPromptHeights[target];
  if (box.value[which] === px) return;
  box.value = { ...box.value, [which]: px };
  savePromptHeights();
}

/** Put a preset's heights back. Nothing stored leaves the boxes as they are. */
function applyPromptHeights(target: SeedTab, heights: PromptHeights | undefined): void {
  if (!heights) return;
  const box = tabPromptHeights[target];
  box.value = { ...box.value, ...heights };
  savePromptHeights();
}

// ---------------------------------------------------------------------------
// the seed group
//
// No longer a box of its own: each tab's seed lives in that tab's fields, and
// these are the names the seed row has always called.
// ---------------------------------------------------------------------------
/** Which seed group the tab in view is editing. */
export const seedTab = fieldsTab;

export const activeSeed = computed<SeedState>(() => seedOf(fields.value));

export function setSeedField<K extends SeedKey>(
  key: K,
  value: Fields[K],
  target: SeedTab = fieldsTab.peek(),
): void {
  setField(key, value, target);
}

export function setSeedFields(
  patch: Partial<SeedState>,
  target: SeedTab = fieldsTab.peek(),
): void {
  setFields(patch, target);
}

/**
 * Write a parsed infotext into one tab's form and nowhere else. The target is
 * explicit because PNG Info imports into a tab that is not in view yet.
 */
export function applyFieldPatch(
  patch: Partial<Fields>,
  target: SeedTab = fieldsTab.peek(),
): void {
  // Inpaint's size is the picture's, or one set by hand for Only masked: an
  // import never moves it.
  if (target === "inpaint" && ("width" in patch || "height" in patch)) {
    const { width: _width, height: _height, ...rest } = patch;
    patch = rest;
  }
  if (!Object.keys(patch).length) return;
  // An imported prompt carries its LoRAs as tags. They belong in the bar,
  // where the weights are editable, rather than at the end of the prompt box.
  if (typeof patch.prompt === "string") {
    const split = splitLoraTags(patch.prompt);
    if (split.loras.length) {
      setFields({ ...patch, prompt: split.prompt, loras: split.loras }, target);
      return;
    }
  }
  setFields(patch, target);
}

// ---------------------------------------------------------------------------
// UI settings the form reads
// ---------------------------------------------------------------------------
/** Read a dotted key out of the nested settings tree. */
export function settingValue(key: string): unknown {
  let node: unknown = settingsValues.value;
  for (const part of key.split(".")) {
    if (!node || typeof node !== "object") return undefined;
    node = (node as Record<string, unknown>)[part];
  }
  return node;
}

/**
 * Rescale CFG is hidden unless asked for. While it is hidden the stored value
 * is kept but never sent: every job carries 0, its neutral value, so a number
 * left behind on a checkpoint that wanted it cannot reach a later job.
 */
export const showRescaleCfg = computed(() => settingValue("ui.show_rescale_cfg") === true);

// ---------------------------------------------------------------------------
// the script block
//
// Shared by both generation tabs: a plot is a thing you do TO a request, not
// a second form. Not restored from the last session -- it travels in a preset
// instead, so a plot you set up is kept on purpose rather than by accident.
// ---------------------------------------------------------------------------
export const xyz = signal<XyzState>(normalizeXyz(null));

/**
 * Whether the Script block is open, kept here rather than inside the
 * accordion. The panel is unmounted by every trip to another tab or sub-tab,
 * and a block you opened to set up a plot closing behind your back each time
 * is the kind of small betrayal that makes a form feel untrustworthy.
 */
export const scriptOpen = signal<boolean>(load("scriptOpen", false));

export function setScriptOpen(open: boolean): void {
  scriptOpen.value = open;
  save("scriptOpen", open);
}

function writeXyz(next: XyzState): void {
  xyz.value = next;
}

export function setXyzScript(script: XyzState["script"]): void {
  writeXyz({ ...xyz.value, script });
}

export function setXyzAxis(name: AxisName, patch: Partial<AxisState>): void {
  writeXyz({ ...xyz.value, [name]: { ...xyz.value[name], ...patch } });
}

export function setXyzOption<K extends keyof XyzOptions>(key: K, value: XyzOptions[K]): void {
  writeXyz({ ...xyz.value, options: { ...xyz.value.options, [key]: value } });
}

/**
 * The weight one of the bar's LoRAs takes inside the plot. `null` drops the
 * override again, and the cells go back to carrying the bar's own weight.
 */
export function setXyzLoraWeight(stem: string, weight: number | null): void {
  const held = { ...xyz.value.loraWeights };
  if (weight === null) delete held[stem];
  else held[stem] = weight;
  writeXyz({ ...xyz.value, loraWeights: held });
}

export function setXyzLoraAxisWeight(weight: number): void {
  if (!Number.isFinite(weight)) return;
  writeXyz({ ...xyz.value, loraAxisWeight: Math.min(5, Math.max(-5, weight)) });
}

/** Trade two axes whole, values and all. */
export function swapXyzAxes(a: AxisName, b: AxisName): void {
  writeXyz({ ...xyz.value, [a]: { ...xyz.value[b] }, [b]: { ...xyz.value[a] } });
}

/**
 * Restore the plot a grid was made with from its parsed infotext's `extra`
 * bag: the script turns on and the three axes are filled. Returns null when the
 * infotext is not a plot's (or the target cannot plot), else the warnings about
 * axes that could not be restored.
 */
export function applyXyzImport(extra: unknown, target: SeedTab = fieldsTab.peek()): string[] | null {
  if (target !== "txt2img" && target !== "img2img") return null;
  const found = xyzFromInfotext(extra, target);
  if (!found) return null;
  writeXyz({ ...xyz.value, script: "xyz", x: found.x, y: found.y, z: found.z, loraAxisWeight: found.loraAxisWeight });
  return found.warnings;
}

/**
 * Whether the tab in view can plot at all. The backend takes txt2img and
 * img2img plots only, and a plot over a hand-painted mask is not a thing the
 * script can vary, so Inpaint has no Script block and never runs one.
 */
export const xyzAvailable = computed(
  () => tab.value === "txt2img" || tab.value === "img2img",
);

/** What the axes are judged against: the tab in view and its live lists. */
export const xyzContext = computed<XyzContext>(() => ({
  mode: genTab.value === "img2img" ? "img2img" : "txt2img",
  prompt: fields.value.prompt,
  negative: fields.value.negative_prompt,
  loras: fields.value.loras.map((entry) => entry.stem),
  enums: {
    samplers: samplers.value,
    schedulers: schedulers.value,
    upscalers: upscalers.value,
    checkpoints: checkpoints.value.map((name) => ({ id: name, label: name })),
    // The same labels the top bar shows, so an axis value reads the way the
    // picker does; the grouping is the picker's business and is ignored here.
    vaes: vaeOptions.value,
    // A LoRA is named by its stem in a tag, so that is the label; the id is
    // the server's own name, which is what a duplicate stem is told apart by.
    loras: (networks.value.lora ?? []).map((item) => ({
      id: item.name,
      label: item.stem,
    })),
  },
}));

export const xyzValidation = computed(() => validateXyz(xyz.value, xyzContext.value));

/**
 * The bar's LoRAs that no axis names, which are the ones the plot can be given
 * a weight for. Read from the tab in view, which is the tab the Script block
 * belongs to.
 */
export const xyzFreeLoras = computed(() => freeLoras(fields.value.loras, xyz.value));

/** The bar's LoRAs the plot names too: in those cells the plot's weight wins. */
export const xyzOverlapLoras = computed(() => overlapLoras(fields.value.loras, xyz.value));

/** The next Generate would run a plot: the script is on and an axis varies. */
export const xyzRunning = computed(
  () => xyzAvailable.value && xyz.value.script === "xyz" && xyzValidation.value.active,
);

// --- the character reference script: txt2img only ---
export const reference = signal<ReferenceSettings>({ ...DEFAULT_REFERENCE });
/** The picture, as it will be sent. Held for this session and kept nowhere. */
export const referenceImage = signal<{ url: string; name: string } | null>(null);
export const referenceBox = signal<ReferenceBox | null>(null);

export const referenceOn = computed(
  () => tab.value === "txt2img" && xyz.value.script === "reference",
);

export function setReference(patch: Partial<ReferenceSettings>): void {
  reference.value = { ...reference.value, ...patch };
}

export function clearReference(): void {
  batch(() => {
    referenceImage.value = null;
    referenceBox.value = null;
  });
}

/** The longest side sent: the encoder works below this, and a job stays small. */
const REFERENCE_SIDE = 1408;

export async function loadReference(file: Blob & { name?: string }): Promise<void> {
  try {
    const bitmap = await createImageBitmap(file);
    const ratio = Math.min(1, REFERENCE_SIDE / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * ratio));
    canvas.height = Math.max(1, Math.round(bitmap.height * ratio));
    canvas.getContext("2d")!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    const url = canvas.toDataURL("image/png");
    batch(() => {
      referenceImage.value = { url, name: file.name || "image" };
      referenceBox.value = null;
    });
  } catch {
    say("error", "That picture could not be opened. Try a PNG, JPEG or WebP.");
  }
}

/** Why Generate is refusing, or null. */
export const xyzBlocker = computed(() => tab.value === "validation"
  ? validationRunError()
  : referenceOn.value && !referenceImage.value ? "Character reference needs a picture"
  : xyzAvailable.value && xyz.value.script === "xyz" ? xyzValidation.value.summary : null);

/** Which cell of the plot is being drawn, while one is running. */
export const xyzCell = signal<{ cell: number; cells: number } | null>(null);

// ---------------------------------------------------------------------------
// the two picture tabs
//
// The prompt and every generation parameter stay in `fields`, one set per tab.
// What lives here is what a picture tab adds: the source image, the denoising
// and inpaint knobs, and how the output size is decided.
//
// img2img and Inpaint keep all of it separately. They are different jobs done
// to different pictures -- a repaint of a whole frame and a patch over one
// corner -- and sharing the source meant loading an image for one silently
// replaced the other's.
// ---------------------------------------------------------------------------
/** The two tabs that work from a source picture. */
export type ImageTab = "img2img" | "inpaint";

export interface InitImage {
  /** A data URL, so it survives a reload of the page it came from. */
  url: string;
  width: number;
  height: number;
  name: string;
  /**
   * Where the file this picture came from lives, project-root-relative, when it
   * came from the gallery. It is what Open folder reveals on a picture tab that
   * has no output of its own yet.
   */
  relative?: string;
}

export const tabInitImage: Record<ImageTab, Signal<InitImage | null>> = {
  img2img: signal<InitImage | null>(null),
  inpaint: signal<InitImage | null>(null),
};

/** Inpaint's knobs start where img2img's do; the two drift apart from there. */
export const tabImg2ImgParams: Record<ImageTab, Signal<Img2ImgParams>> = {
  img2img: signal<Img2ImgParams>({ ...DEFAULT_IMG2IMG }),
  inpaint: signal<Img2ImgParams>({ ...DEFAULT_IMG2IMG }),
};

/**
 * "Resize to" uses that tab's width and height; "Resize by" multiplies the
 * source's own size. Per tab, like everything else here.
 */
export const tabSizeMode: Record<ImageTab, Signal<SizeMode>> = {
  img2img: signal<SizeMode>("to"),
  inpaint: signal<SizeMode>("to"),
};

export const tabScale: Record<ImageTab, Signal<number>> = {
  img2img: signal(1),
  inpaint: signal(1),
};

/**
 * Which picture tab the shared controls are addressing. The panel only renders
 * on one of the two, so anywhere else this reads as img2img rather than as
 * nothing at all.
 */
export const imageTab = computed<ImageTab>(() =>
  tab.value === "inpaint" ? "inpaint" : "img2img",
);

/* The tab in view's own state, read-only. Write through the setters below. */
export const initImage = computed<InitImage | null>(
  () => tabInitImage[imageTab.value].value,
);
export const img2imgParams = computed<Img2ImgParams>(
  () => tabImg2ImgParams[imageTab.value].value,
);
export const img2imgSizeMode = computed<SizeMode>(() => tabSizeMode[imageTab.value].value);
export const img2imgScale = computed(() => tabScale[imageTab.value].value);

/** What "Resize by" works out, or null while there is no source image. */
export const img2imgSize = computed(() => scaledSize(initImage.value, img2imgScale.value));

export function setImg2ImgParam<K extends keyof Img2ImgParams>(
  key: K,
  value: Img2ImgParams[K],
  target: ImageTab = imageTab.peek(),
): void {
  const box = tabImg2ImgParams[target];
  box.value = { ...box.value, [key]: value };
  // Back to the whole picture: the size is the picture's again.
  if (target === "inpaint" && key === "inpaint_full_res" && !value) {
    useInitImageSize("inpaint");
  }
}

/**
 * Inpaint repaints the picture at the picture's own size. Only "Only masked"
 * works at a size of its own, so only then are the size controls yours.
 */
export function inpaintSizeLocked(target: string): boolean {
  return target === "inpaint" && !tabImg2ImgParams.inpaint.value.inpaint_full_res;
}

export function setImg2ImgSizeMode(
  value: SizeMode,
  target: ImageTab = imageTab.peek(),
): void {
  tabSizeMode[target].value = value;
}

export function setImg2ImgScale(value: number, target: ImageTab = imageTab.peek()): void {
  tabScale[target].value = value;
}

export function probeSize(dataUrl: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const probe = new Image();
    probe.onload = () => resolve({ width: probe.naturalWidth, height: probe.naturalHeight });
    probe.onerror = () => reject(new Error("that image could not be read"));
    probe.src = dataUrl;
  });
}

/**
 * Take a picture as one tab's source. On Inpaint the mask goes with it: a mask
 * painted for one image means nothing over another, and silently keeping it
 * would repaint the wrong place. There is one mask and it belongs to the
 * Inpaint picture, so an img2img load never touches it.
 *
 * The tab's width and height follow the picture: a repaint that comes out at a
 * size the source never had is almost never what was wanted, so the numbers are
 * always overwritten, snapped to the multiple of eight the sliders allow.
 *
 * `keepSize` is Inpaint sending to itself: another pass over what this tab just
 * made, where the form is the one you set up a moment ago. Only the picture is
 * replaced, and the mask survives when the new picture is the same pixels wide
 * and tall -- it still marks the same place on it.
 */
export async function loadInitImage(
  dataUrl: string,
  name = "image",
  target: ImageTab = imageTab.peek(),
  relative?: string,
  /**
   * keepSize: the form's size stays and so does the mask, if the picture is
   * the same size. leaveSize: only the form's size stays; the mask goes.
   */
  options: { keepSize?: boolean; leaveSize?: boolean } = {},
): Promise<void> {
  const size = await probeSize(dataUrl);
  if (target === "inpaint") {
    const before = tabInitImage.inpaint.peek();
    const sameSize =
      !!before && before.width === size.width && before.height === size.height;
    if (!options.keepSize || !sameSize) resetMask();
  }
  tabInitImage[target].value = { url: dataUrl, name, relative, ...size };
  // Only masked on Inpaint works at a size set by hand, which a new picture
  // leaves alone; everywhere else the numbers follow the picture.
  const byHand = target === "inpaint" && !inpaintSizeLocked("inpaint");
  if (!options.keepSize && !options.leaveSize && !byHand) {
    setFields({ width: fitSide(size.width), height: fitSide(size.height) }, target);
  }
}

/** Put one tab's width and height back onto its source picture's own size. */
export function useInitImageSize(target: ImageTab = imageTab.peek()): boolean {
  const source = tabInitImage[target].value;
  if (!source) return false;
  setFields({ width: fitSide(source.width), height: fitSide(source.height) }, target);
  return true;
}

export function clearInitImage(target: ImageTab = imageTab.peek()): void {
  if (target === "inpaint") resetMask();
  tabInitImage[target].value = null;
}

/** Read a picked or dropped file into a data URL. */
export function fileToDataUrl(file: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(new Error("that file could not be read"));
    reader.readAsDataURL(file);
  });
}

/** Pull a gallery image off the server and hand it over as a data URL. */
export async function urlToDataUrl(url: string): Promise<string> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not read ${url}`);
  return fileToDataUrl(await response.blob());
}

// ---------------------------------------------------------------------------
// extras
//
// Nothing here is shared with the generation tabs: an upscale has no prompt,
// no seed and no sampler, so it keeps its own picture and its own knobs, and
// both survive a tab change.
// ---------------------------------------------------------------------------
// The tab starts from the default kept in its menu, when one was kept; the
// key is the one ui/extrasdefaults.tsx writes.
export const extrasParams = signal<ExtrasParams>(
  mergeKnown(DEFAULT_EXTRAS, load<ExtrasParams | null>("extrasDefault", null)),
);

// ---------------------------------------------------------------------------
// the upscale pass on the generation tabs
//
// Not shared between them: txt2img usually wants a second pass over a hires
// result and img2img over a repaint, and the two are rarely the same job. Kept
// the way the rest of the form is kept -- in a preset, not in the browser --
// and off by default, so nothing silently doubles the size of a job.
// ---------------------------------------------------------------------------
export const txt2imgUpscale = signal<UpscaleParams>({ ...DEFAULT_UPSCALE });
export const img2imgUpscale = signal<UpscaleParams>({ ...DEFAULT_UPSCALE });
export const inpaintUpscale = signal<UpscaleParams>({ ...DEFAULT_UPSCALE });

export const tabUpscale: Record<SeedTab, Signal<UpscaleParams>> = {
  txt2img: txt2imgUpscale,
  img2img: img2imgUpscale,
  inpaint: inpaintUpscale,
  validation: signal<UpscaleParams>({ ...DEFAULT_UPSCALE }),
};

/** The block the tab in view is editing; Extras has its own knobs instead. */
export const activeUpscale = computed<UpscaleParams>(
  () => tabUpscale[fieldsTab.value].value,
);

export function setUpscaleParam<K extends keyof UpscaleParams>(
  key: K,
  value: UpscaleParams[K],
  target: SeedTab = fieldsTab.peek(),
): void {
  const box = tabUpscale[target];
  box.value = { ...box.value, [key]: value };
}
export const extrasImage = signal<InitImage | null>(null);

export function setExtrasParam<K extends keyof ExtrasParams>(
  key: K,
  value: ExtrasParams[K],
): void {
  extrasParams.value = { ...extrasParams.value, [key]: value };
}

/** Take a picture as the Extras source. */
export async function loadExtrasImage(dataUrl: string, name = "image"): Promise<void> {
  extrasImage.value = { url: dataUrl, name, ...(await probeSize(dataUrl)) };
}

export function clearExtrasImage(): void {
  extrasImage.value = null;
}

// ---------------------------------------------------------------------------
// saved generation presets
//
// The form is no longer restored from the last session. What takes its place
// is deliberate: a named snapshot per tab, kept on the server so it survives a
// different browser, and one of them nominated as what that tab starts from.
// The shape of a snapshot lives in ./genpresets; this is only the plumbing.
// ---------------------------------------------------------------------------
export type PresetMap = Record<SeedTab, Record<string, unknown>>;

/** An empty bucket per generation tab, so every map here is total. */
function emptyPerTab<T>(value: () => T): Record<SeedTab, T> {
  return Object.fromEntries(GEN_TABS.map((which) => [which, value()])) as Record<SeedTab, T>;
}

export const genPresets = signal<PresetMap>(emptyPerTab(() => ({})));
export const genPresetDefaults = signal<Record<SeedTab, string | null>>(
  emptyPerTab(() => null),
);

/**
 * The preset each tab last loaded or saved, so the box reads as something
 * rather than blank. Session memory only: it is not what the tab starts from,
 * which is the default above.
 */
export const genPresetSelected = signal<Record<SeedTab, string>>(emptyPerTab(() => ""));

/** The picture half of a preset, read out of that tab's own state. */
function currentImg2ImgSnapshot(which: ImageTab): Img2ImgSnapshot {
  return {
    params: tabImg2ImgParams[which].value,
    mode: which === "inpaint" ? "inpaint" : "img2img",
    sizeMode: tabSizeMode[which].value,
    scale: tabScale[which].value,
  };
}

/** The picture tab a preset tab is, or null for txt2img. */
function asImageTab(target: SeedTab): ImageTab | null {
  return target === "img2img" || target === "inpaint" ? target : null;
}

/** Freeze one tab exactly as it stands. */
export function snapshotTab(target: SeedTab): GenSnapshot {
  const which = asImageTab(target);
  return buildSnapshot(target === "validation" ? "txt2img" : target, {
    fields: tabFields[target].value,
    upscale: tabUpscale[target].value,
    xyz: xyz.value,
    reference: target === "txt2img" ? reference.value : undefined,
    img2img: which ? currentImg2ImgSnapshot(which) : undefined,
    ui: { promptHeights: tabPromptHeights[target].value },
  });
}

/** Put a snapshot -- or whatever the server had under that name -- back. */
export function applyGenSnapshot(target: SeedTab, raw: unknown): void {
  const snap = readSnapshot(target === "validation" ? "txt2img" : target, raw);
  batch(() => {
    // A preset saved before a checkpoint was picked must not blank the model
    // the tab is already naming: no checkpoint means "leave it alone".
    const checkpoint = snap.fields.checkpoint || tabFields[target].value.checkpoint;
    // Same for the text encoder: a preset from before it existed says nothing
    // about it, and blanking it would break the next diffusion-model job.
    const textEncoder =
      snap.fields.text_encoder || tabFields[target].value.text_encoder;
    tabFields[target].value = { ...snap.fields, checkpoint, text_encoder: textEncoder };
    tabUpscale[target].value = snap.upscale;
    if (target !== "validation") xyz.value = snap.xyz;
    if (target === "txt2img" && snap.reference) reference.value = snap.reference;
    const which = asImageTab(target);
    if (which && snap.img2img) {
      // The stored `mode` is not applied: the tab a preset is loaded into is
      // what decides whether there is a mask, so an img2img preset saved
      // before Inpaint was its own tab still lands as plain img2img.
      tabImg2ImgParams[which].value = snap.img2img.params;
      tabSizeMode[which].value = snap.img2img.sizeMode;
      tabScale[which].value = snap.img2img.scale;
    }
    // A preset from before the boxes were resizable says nothing about them,
    // and must not snap them back to the stock rows.
    applyPromptHeights(target, snap.ui?.promptHeights);
  });
}

function absorbPresets(body: { presets?: unknown; defaults?: unknown }): void {
  const presets = (body.presets ?? {}) as Record<string, unknown>;
  const defaults = (body.defaults ?? {}) as Record<string, unknown>;
  const nextPresets: PresetMap = emptyPerTab(() => ({}));
  const nextDefaults: Record<SeedTab, string | null> = emptyPerTab(() => null);
  for (const which of GEN_TABS) {
    const bucket = presets[which];
    if (bucket && typeof bucket === "object") {
      nextPresets[which] = { ...(bucket as Record<string, unknown>) };
    }
    const named = defaults[which];
    nextDefaults[which] = typeof named === "string" && named in nextPresets[which] ? named : null;
  }
  batch(() => {
    genPresets.value = nextPresets;
    genPresetDefaults.value = nextDefaults;
  });
}

/** Names for one tab's box, in the order it lists them. */
export function presetNames(target: SeedTab): string[] {
  return Object.keys(genPresets.value[target]).sort((a, b) => a.localeCompare(b));
}

/**
 * Fetch the saved presets and, on the first load of the page, start each tab
 * from the one it nominates. This is what replaces restoring the form from
 * the browser: nothing comes back that you did not save on purpose.
 */
export async function loadGenPresets(applyDefaults = false): Promise<void> {
  try {
    absorbPresets(await api.genPresets());
  } catch (error) {
    reportError(error);
    return;
  }
  if (!applyDefaults) return;
  batch(() => {
    for (const which of GEN_TABS) {
      const name = genPresetDefaults.value[which];
      if (!name) continue;
      applyGenSnapshot(which, genPresets.value[which][name]);
      genPresetSelected.value = { ...genPresetSelected.value, [which]: name };
    }
  });
}

export async function saveGenPreset(target: SeedTab, name: string): Promise<boolean> {
  const clean = name.trim();
  if (!clean) return false;
  try {
    absorbPresets(await api.writeGenPreset(target, clean, snapshotTab(target)));
    genPresetSelected.value = { ...genPresetSelected.value, [target]: clean };
    say("info", `saved the preset "${clean}"`);
    return true;
  } catch (error) {
    reportError(error);
    return false;
  }
}

export async function deleteGenPreset(target: SeedTab, name: string): Promise<void> {
  if (!name) return;
  try {
    absorbPresets(await api.deleteGenPreset(target, name));
    genPresetSelected.value = { ...genPresetSelected.value, [target]: "" };
    say("info", `deleted the preset "${name}"`);
  } catch (error) {
    reportError(error);
  }
}

export async function setGenPresetDefault(
  target: SeedTab,
  name: string | null,
): Promise<void> {
  try {
    absorbPresets(await api.writeGenPresetDefault(target, name));
  } catch (error) {
    reportError(error);
  }
}

/** Load a preset into its tab, or go back to the stock defaults. */
export function selectGenPreset(target: SeedTab, name: string): void {
  genPresetSelected.value = { ...genPresetSelected.value, [target]: name };
  if (!name) return;
  const snap = genPresets.value[target][name];
  if (snap === undefined) return;
  applyGenSnapshot(target, snap);
}

export const currentInfotext = computed(() => viewedInfotext(activeOutput.value));
export const percent = computed(() => {
  const { step, steps } = progress.value;
  return steps > 0 ? Math.min(100, Math.round((100 * step) / steps)) : 0;
});

export function say(tone: "info" | "warn" | "error", text: string): void {
  notice.value = { tone, text };
  setTimeout(() => {
    if (notice.value?.text === text) notice.value = null;
  }, 6000);
}

export function reportError(error: unknown): void {
  say("error", error instanceof Error ? error.message : String(error));
}

// ---------------------------------------------------------------------------
// keeping an image
//
// The server copies it into the saved folder; the control that asked wears
// the answer for a moment. The key says which control, so the button that was
// pressed is the one that reports, and the other stays as it was.
// ---------------------------------------------------------------------------
export const saveFlash = signal<{ key: string; text: string } | null>(null);

let saveTimer: ReturnType<typeof setTimeout> | undefined;

/** Make one control wear a word for a moment, the way a finished save does. */
export function flashLabel(key: string, text: string): void {
  saveFlash.value = { key, text };
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    if (saveFlash.value?.key === key) saveFlash.value = null;
  }, 1500);
}

export async function saveImages(key: string, images: JobImage[]): Promise<void> {
  if (!images.length) return;
  try {
    const result = await api.saveImages(images.map((image) => image.relative));
    if (isMissing(result)) {
      say("warn", "this build cannot save images");
      return;
    }
    flashLabel(key, savedLabel(result.saved, result.already, images.length > 1));
  } catch (error) {
    reportError(error);
  }
}

// ---------------------------------------------------------------------------
// loaders
// ---------------------------------------------------------------------------
export async function loadModels(refresh = false): Promise<void> {
  modelsLoading.value = true;
  try {
    const data = await (refresh ? api.refreshModels() : api.models());
    batch(() => {
      checkpoints.value = data.checkpoints ?? [];
      diffusionModels.value = data.diffusion_models ?? [];
      textEncoders.value = data.text_encoders ?? [];
      vaes.value = data.vae ?? [];
      upscalers.value = data.upscalers ?? [];
      modelArch.value = data.arch ?? {};
      currentModel.value = data.current ?? null;
      // Every generation tab owns its own checkpoint now, so a tab you have
      // not visited yet must still come up naming a real model rather than
      // nothing at all.
      const fallback =
        data.current?.name || modelRefs(checkpoints.value, diffusionModels.value)[0];
      if (fallback) {
        for (const which of GEN_TABS) {
          if (!tabFields[which].value.checkpoint) setField("checkpoint", fallback, which);
        }
      }
      // A split diffusion model has to name a text encoder before it can run
      // at all, so one is filled in for it. A checkpoint carries its own and
      // its field stays empty -- "Built-in" -- until the user overrides
      // it on purpose. Filling it in for a checkpoint as well is what used to
      // reload the model before every single generation: the backend stored no
      // encoder for one, so the two never compared equal.
      const encoder = data.current?.text_encoder || data.text_encoders?.[0];
      if (encoder) {
        for (const which of GEN_TABS) {
          const form = tabFields[which].value;
          if (isDiffusionRef(form.checkpoint) && !form.text_encoder) {
            setField("text_encoder", encoder, which);
          }
        }
      }
    });
  } catch (error) {
    reportError(error);
  } finally {
    modelsLoading.value = false;
  }
}

/**
 * Picking a model only remembers it. Nothing is loaded here.
 *
 * A model is loaded by the worker when a job that needs it runs: every job
 * body carries its tab's `checkpoint`, and the pipeline loads that model
 * before it samples. Loading on the pick as well meant that opening the
 * dropdown and changing your mind cost a full load, that switching tab could
 * start one behind your back, and that queueing a job for another model
 * blocked until the load finished. The top bar keeps showing what is really
 * resident, so the two can differ until the job runs -- which is the honest
 * picture of what the worker is holding.
 *
 * `loadCheckpointNow` is still there for an explicit "load it" action.
 */
export function pickCheckpoint(name: string): void {
  if (!name) return;
  const form = fields.peek();
  const patch: Partial<Fields> = { checkpoint: name };
  if (isDiffusionRef(name)) {
    // A split model cannot run without a text encoder, so one that has none
    // named yet takes the first offered rather than a blank the job rejects.
    if (!form.text_encoder) patch.text_encoder = textEncoders.peek()[0] ?? "";
  } else if (isDiffusionRef(form.checkpoint)) {
    // Back to a full checkpoint, which carries its own: the encoder the split
    // model needed would otherwise stay on as an override nobody asked for.
    patch.text_encoder = "";
  }
  setFields(patch);
}

/** Load the tab's model right now, on purpose. Not called by picking one. */
export async function loadCheckpointNow(): Promise<void> {
  const name = fields.value.checkpoint;
  if (!name) return;
  if (running.value) {
    say("info", "loading after the current job");
    return;
  }

  checkpointLoading.value = true;
  try {
    await api.setCheckpoint(name, fields.value.text_encoder);
    await loadModels();
  } catch (error) {
    reportError(error);
  } finally {
    checkpointLoading.value = false;
  }
}

export async function loadEngineLists(): Promise<void> {
  try {
    const [s, k] = await Promise.all([api.samplers(), api.schedulers()]);
    batch(() => {
      samplers.value = s.samplers ?? [];
      schedulers.value = k.schedulers ?? [];
    });
  } catch (error) {
    reportError(error);
  }
}

export async function loadSchema(): Promise<void> {
  const result = await api.schema().catch(() => null);
  schema.value = !result || isMissing(result) ? null : (result.sections ?? []);
}

export async function loadSettings(): Promise<void> {
  try {
    const data = await api.settings();
    batch(() => {
      settingsValues.value = data.settings ?? {};
      settingsOverrides.value = data.overrides ?? {};
    });
    // Every save and every reset reloads settings, so this is also where a
    // colour change lands: it takes effect at once, with no reload. An install
    // that never saved a colour set still gets the tint its old ui.theme named.
    applyColors(colorsFromSettings(settingValue("ui.theme_colors"), settingValue("ui.theme")));
  } catch (error) {
    reportError(error);
  }
}

/**
 * Write one setting the way the Settings page writes a page of them, and
 * reload afterwards, so a control that lives outside that page -- the weight
 * box over the cards -- and the row on the page never show different numbers.
 */
export async function saveSetting(key: string, value: unknown): Promise<void> {
  try {
    await api.writeSettings({ [key]: value });
    await loadSettings();
  } catch (error) {
    reportError(error);
  }
}

export async function loadNetworks(kind: NetworkKind): Promise<void> {
  const result = await api.networks(kind).catch(() => null);
  networks.value = {
    ...networks.value,
    [kind]: !result || isMissing(result) ? null : (result.items ?? []),
  };
}

/** The user's own default LoRA weights, by folded stem; empty until read. */
export const loraDefaults = signal<Record<string, number>>({});

export async function loadLoraDefaults(): Promise<void> {
  const result = await api.loraDefaults().catch(() => null);
  if (result && !isMissing(result)) loraDefaults.value = result.defaults ?? {};
}

/** Store a LoRA's default weight, or with null take it back out. */
export async function setLoraDefault(name: string, weight: number | null): Promise<void> {
  try {
    const result = await api.setLoraDefault(name, weight);
    loraDefaults.value = result.defaults ?? {};
  } catch (error) {
    reportError(error);
  }
}

// ---------------------------------------------------------------------------
// job lifecycle
// ---------------------------------------------------------------------------
export function applyJob(job: Job): void {
  // A tiny run can finish before its POST returns the id needed to route it.
  if (validationPosting.value && !validationJobs.value[job.id] && !jobTabOf(jobs.value, job.id)) {
    earlyValidationJobs.set(job.id, job);
    return;
  }
  batch(() => {
    // The results land on the tab that asked for them, whichever tab is in
    // view by the time they arrive, and whatever has been queued behind it. A
    // job this page never posted -- one from another window, or from before a
    // reload -- has no owner on record and falls back to the tab in flight.
    const owner = jobTabOf(jobs.value, job.id);
    const validation = validationJobs.value[job.id];
    const target = validation ? "validation" : owner ?? jobTab.value;
    jobs.value = finishJob(jobs.value, job.id);
    if (target === "validation" && submitted.value === "validation") submitted.value = null;
    hiresPass.value = null;
    xyzCell.value = null;
    progress.value = { step: 0, steps: 0, itS: 0, eta: 0 };
    if (target === "validation") {
      patchTabOutput("validation", applyResult(outputs.value.validation, job.result));
      if (validation) patchValidationBatch(validation.batchId, (b) => {
        const filled = job.result ? fillBatch(b, job.result) : b;
        return { ...filled, status: job.status === "completed" ? "done" : "error",
          error: job.status === "completed" ? undefined : job.error || job.status };
      });
    } else outputs.value = { ...outputs.value, ...routeResult(outputs.value, target, job.result) };
    if (validation) {
      const held = { ...validationJobs.value };
      delete held[job.id];
      validationJobs.value = held;
    }
    noteFinished(job.id, job.result);
    const first = job.result?.seeds?.[0];
    if (first !== undefined) save(LAST_SEED_KEY[target], first);
    if (job.status === "error" && job.error) say("error", job.error);
    if (job.status === "interrupted" || job.status === "cancelled") say("info", job.status);
    // A run you walked away from: only for a job THIS page posted, and only when
    // it finished cleanly, so a second window does not chime for someone else.
    if (shouldPlayDone(owner !== null, job.status, settingValue("ui.done_sound"))) {
      playDone(doneVolume(settingValue("ui.done_sound_volume")));
    }
  });
}

export async function generate(): Promise<void> {
  if (tab.value === "validation") return generateValidation();
  // Ctrl+Enter is a global shortcut, so it can be pressed on a tab that has
  // no Generate button. On Extras it means Upscale; on PNG Info, nothing, and
  // on the Tagger nothing either -- a keystroke must not start a run that
  // writes files on disk, and Preview is one click away.
  if (tab.value === "extras") return runExtras();
  if (
    tab.value === "pnginfo" ||
    tab.value === "tagger" ||
    tab.value === "utility" ||
    tab.value === "browser"
  ) {
    return;
  }

  // img2img and Inpaint both post to /img2img; which one asked decides whose
  // picture, knobs and mask travel, and where the results land.
  const which: ImageTab | null =
    tab.value === "img2img" ? "img2img" : tab.value === "inpaint" ? "inpaint" : null;
  const source = which ? tabInitImage[which].value : null;
  if (which && !source) {
    say("warn", "load a source image first");
    return;
  }

  const target: SeedTab = which ?? "txt2img";
  // This tab's own job is on the worker, so its button is Interrupt rather
  // than Generate and Ctrl+Enter must not queue a second run behind it. Any
  // other tab may: the server takes them in order.
  if (tabBusy(target)) return;

  // Read the form of the tab that is generating, not of the tab in view: the
  // two are the same here, but saying so keeps the body honest.
  const typed = tabFields[target].value;

  // Ctrl+Enter reaches this whether or not the button was clickable, so the
  // refusal the button is already showing has to be enforced here too.
  const plot = xyzRunning.value;
  if (plot && xyzValidation.value.summary) {
    say("warn", xyzValidation.value.summary);
    return;
  }

  const picture = referenceOn.value ? referenceImage.value : null;
  if (referenceOn.value && !picture) {
    say("warn", "Character reference needs a picture");
    return;
  }

  // A plot may carry its own weight for the bar's LoRAs that no axis names.
  // Only the request is rewritten: the bar on screen, and a plain run, keep
  // the weights you set there.
  // A LoRA the catalogue does not have (an imported prompt can name one) is
  // left out of the request rather than failing the job; it stays in the bar.
  const { kept, missing } = splitMissing(typed.loras, networks.value.lora);
  const usable = missing.length ? { ...typed, loras: kept } : typed;
  const form = plot ? { ...usable, loras: applyLoraWeights(usable.loras, xyz.value) } : usable;

  try {
    batch(() => {
      // A drained queue runs this job at once, so its tab takes the readouts
      // now. A busy one runs it later, and the tab that owns the run in flight
      // keeps them until the worker says otherwise.
      if (!running.value) {
        submitted.value = target;
        jobTab.value = target;
        xyzCell.value = null;
        progress.value = { step: 0, steps: form.steps, itS: 0, eta: 0 };
      }
      // A new run follows its own preview again, whatever was being browsed
      // while the last one was in flight.
      patchTabOutput(target, { preview: null, followLive: true });
    });

    // The body is built first either way: a plot posts the very same request
    // the tab would have posted on its own, wrapped in its axes.
    let body: Record<string, unknown>;
    if (which && source) {
      const mode: Img2ImgMode = which === "inpaint" ? "inpaint" : "img2img";
      // The mask is rasterised here and nowhere else: painting stays cheap,
      // and the Inpaint tab with nothing painted sends no mask.
      const mask = mode === "inpaint" ? exportMask() : null;
      // A locked Inpaint size is the picture's, whatever the boxes were left on.
      const sized = inpaintSizeLocked(which)
        ? { ...form, width: fitSide(source.width), height: fitSide(source.height) }
        : form;
      body = buildImg2ImgBody(sized, tabImg2ImgParams[which].value, {
        mode,
        initImage: source.url,
        mask,
        seed: seedOf(form),
        size:
          tabSizeMode[which].value === "by" && !inpaintSizeLocked(which)
            ? scaledSize(source, tabScale[which].value)
            : null,
        showRescaleCfg: showRescaleCfg.value,
        upscale: tabUpscale[target].value,
      });
    } else {
      body = buildTxt2ImgBody(form, {
        showRescaleCfg: showRescaleCfg.value,
        upscale: txt2imgUpscale.value,
      });
      if (picture) body = withReference(body, reference.value, picture.url, referenceBox.value);
    }

    // A plot is txt2img and img2img only, so `which` is never "inpaint" here:
    // `xyzRunning` is false on that tab.
    const posted = plot
      ? await api.xyz(buildXyzBody(which ? "img2img" : "txt2img", body, xyz.value))
      : which
        ? await api.img2img(body)
        : await api.txt2img(body);
    noteSubmitted(posted.job_id, target);
    notePlanned(posted.job_id, target, form.batch_size, form.batch_count);
    noteRecentLoras(form.loras.map((entry) => entry.name));
    if (missing.length) {
      say("warn", `skipped missing LoRA: ${missing.map((entry) => entry.stem).join(", ")}`);
    }
  } catch (error) {
    batch(() => {
      // Only this tab's own optimism is undone: a run posted from another tab
      // is still going, and its readouts are not ours to clear.
      if (submitted.value === target) submitted.value = null;
      if (!running.value) xyzCell.value = null;
    });
    reportError(error);
  }
}

/** Build the next request from identities, including after a browser reload. */
function validationRunState(columns: string[], state = validationState.value): ValidationState {
  return { ...state, baseline: columns.includes("None"), folder: validationSession.value.folder ?? state.folder,
    folderLoras: columns.filter((lora) => /^(?:[a-z]:[\\/]|\/|\\\\)/i.test(lora)) };
}
function validationColumns(): string[] {
  return validationSession.value.batches.length ? nextRunLoras(validationSession.value)
    : sessionLoras(validationState.value, tabFields.validation.value.loras.map((entry) => entry.stem));
}
function validationCardLoras(columns: string[], state: ValidationState): string[] {
  return columns.filter((lora) => lora !== "None" && !state.folderLoras.includes(lora));
}
function validationRunError(): string | null {
  const columns = validationColumns();
  if (!columns.length) return "Restore a LoRA column or start a new session";
  const state = validationRunState(columns);
  const context = { ...xyzContext.value, prompt: tabFields.validation.value.prompt, negative: tabFields.validation.value.negative_prompt };
  const drafts = validationMode.value === "all" ? validationDrafts.value : null;
  if (drafts && !drafts.length) return "Add a batch first";
  for (const draft of drafts ?? [null]) {
    const run = draft ? { ...state, weight: draft.weight, seedCount: draft.seedCount, seeds: draft.seeds } : state;
    const error = validationError(run, validationCardLoras(columns, state), { ...context, prompt: draft?.prompt ?? context.prompt }, validationSession.value.batches.length > 0);
    if (error) return error;
  }
  return null;
}

export async function generateValidation(): Promise<void> {
  if (tabBusy("validation") || validationBusy.value) return;
  const error = validationRunError();
  if (error) { say("warn", error); return; }
  const typed = { ...tabFields.validation.value };
  const requestOptions = { showRescaleCfg: showRescaleCfg.value, upscale: { ...tabUpscale.validation.value } };
  const columns = validationColumns();
  const state = validationRunState(columns);
  const drafts = validationMode.value === "all" ? validationDrafts.value : [{ id: "", prompt: typed.prompt,
    weight: state.weight, seedCount: state.seedCount, keepSeeds: state.keepSeeds, seeds: state.seeds }];
  const context = { ...xyzContext.value, prompt: typed.prompt, negative: typed.negative_prompt };
  const runs = drafts.map((draft) => {
    const snapshot = { ...state, weight: draft.weight, seedCount: draft.seedCount, keepSeeds: draft.keepSeeds,
      seeds: [...draft.seeds], folderLoras: [...state.folderLoras], y: { ...state.y } };
    const seeds = state.y.type === "seed" ? seedsForRun(snapshot) : snapshot.seeds;
    snapshot.seeds = seeds;
    const y = parseValues(snapshot.y.type, snapshot.y.values, validationContext(context));
    const rows = state.y.type === "seed" ? seeds.map(String) : y.ok && y.values.length ? y.values.map(String) : [""];
    const block: Batch = { id: crypto.randomUUID(), prompt: draft.prompt, weight: draft.weight,
      seeds: state.y.type === "seed" ? seeds : rows.map((_, i) => i), rows,
      rowLabel: axisById(state.y.type)?.label ?? state.y.type, status: "pending", loras: [...columns], cells: {}, crossed: [] };
    return { snapshot, block };
  });
  const session = validationSession.value;
  setValidationSession({ ...session, folder: state.folder,
    loras: session.batches.length ? session.loras : columns, batches: [...session.batches, ...runs.map((run) => run.block)] });
  if (validationMode.value === "all") validationDrafts.value = drafts.map((draft, i) => ({ ...draft, seeds: runs[i].snapshot.seeds }));
  else setValidation({ seeds: runs[0].snapshot.seeds });
  validationPosting.value = true;
  patchTabOutput("validation", { preview: null, followLive: true });
  // Sequential POSTs preserve the server queue order, while each id owns its block.
  try {
    for (let i = 0; i < runs.length; i += 1) {
      const { snapshot, block } = runs[i];
      if (!running.value) {
        submitted.value = "validation";
        jobTab.value = "validation";
        xyzCell.value = null;
        progress.value = { step: 0, steps: typed.steps, itS: 0, eta: 0 };
      }
      try {
        const request = buildTxt2ImgBody({ ...typed, prompt: block.prompt, loras: [], batch_size: 1, batch_count: 1 }, requestOptions);
        const posted = await api.xyz(buildValidationBody(request, snapshot, validationCardLoras(columns, snapshot), snapshot.seeds));
        validationJobs.value = { ...validationJobs.value, [posted.job_id]: { batchId: block.id } };
        noteSubmitted(posted.job_id, "validation");
        if (jobs.value.current === posted.job_id || posted.job.status === "running") patchValidationBatch(block.id, (b) => ({ ...b, status: "running" }));
        const early = earlyValidationJobs.get(posted.job_id);
        earlyValidationJobs.delete(posted.job_id);
        if (early) applyJob(early);
        else if (posted.job.status !== "queued" && posted.job.status !== "running") applyJob(posted.job);
      } catch (error) {
        if (submitted.value === "validation") submitted.value = null;
        const message = error instanceof Error ? error.message : "Could not queue batch";
        setValidationSession(runs.slice(i).reduce((session, run) => removeBatch(session, run.block.id), validationSession.value));
        validationPostError.value = message;
        reportError(error);
        break;
      }
      // Keep a refusal visible throughout retries, clearing only once the run posts.
      if (i === runs.length - 1) validationPostError.value = "";
    }
  } finally {
    validationPosting.value = false;
    for (const job of earlyValidationJobs.values()) applyJob(job);
    earlyValidationJobs.clear();
  }
}

/**
 * Start an Extras upscale. Separate from `generate` on purpose: it shares the
 * queue, the progress events and the gallery, but none of the form, and
 * folding it into the same function would mean a third branch that reads
 * nothing out of `fields`.
 */
export async function runExtras(): Promise<void> {
  if (tabBusy("extras")) return;
  const source = extrasImage.value;
  if (!source) {
    say("warn", "load an image first");
    return;
  }

  try {
    batch(() => {
      if (!running.value) {
        submitted.value = "extras";
        jobTab.value = "extras";
        // An upscale is one or two passes, not a sampler loop: the bar moves
        // once per upscaler rather than once per step.
        progress.value = {
          step: 0,
          steps:
            extrasParams.value.upscaler_2 !== "None" &&
            extrasParams.value.extras_upscaler_2_visibility > 0
              ? 2
              : 1,
          itS: 0,
          eta: 0,
        };
      }
      patchTabOutput("extras", { preview: null, followLive: true });
    });
    const posted = await api.extras(buildExtrasBody(extrasParams.value, source.url));
    noteSubmitted(posted.job_id, "extras");
  } catch (error) {
    if (submitted.value === "extras") submitted.value = null;
    reportError(error);
  }
}

export async function interrupt(): Promise<void> {
  try {
    await api.interrupt();
  } catch (error) {
    reportError(error);
  }
}

/** Stop sampling this batch and save it as it stands; later batches still run. */
export async function skip(): Promise<void> {
  try {
    await api.skip();
    say("info", "skipping: saving the batch as it stands");
  } catch (error) {
    reportError(error);
  }
}
