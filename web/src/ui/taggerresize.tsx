/**
 * The Tagger's Resize tab: bring the dataset's images to training sizes.
 *
 * The left column is the size window and the file format, with their own
 * presets; the right one is what a run would do, and the run. Check reads only
 * image headers on the server. Start overwrites the originals, so it asks
 * first and says so.
 */

import { signal } from "@preact/signals";
import { useEffect, useRef, useState } from "preact/hooks";
import { api } from "../lib/api";
import { checkTrainFolder, trainFolder, trainFolderRevision } from "../lib/trainfolder";
import { ResizeImages } from "./resizeimages";
import {
  exportFileName,
  exportText,
  mergeSettings,
  parseImport,
  planChanges,
  planNotes,
  planSummary,
  resizeBlocked,
  resizeConfirmation,
  resizeResultLine,
  settingsOf,
  type ResizeConfig,
  type ResizeOptions,
  type ResizePlan,
  type ResizeResult,
  type ResizeSettings,
} from "../lib/dsresize";
import { load, save } from "../lib/persist";
import { reportError, say } from "../lib/store";
import { clearTaggerRun } from "../lib/tagger";
import { Check, Field, NumberBox, Select } from "./controls";
import { RunProgress } from "./tagger";

const FORM_KEY = "resizeForm";
const SUB_KEY = "taggerSub";

export type TaggerSub = "tag" | "resize" | "imageedit";

/** Which Tagger tool is in view. Remembered across reloads. */
const rememberedSub = load<string>(SUB_KEY, "imageedit");
export const taggerSub = signal<TaggerSub>(rememberedSub === "resize" || rememberedSub === "tag" ? rememberedSub : "imageedit");

export function setTaggerSub(next: TaggerSub): void {
  taggerSub.value = next;
  save(SUB_KEY, next);
}

/* Module level, like the Tagger's own form: a trip to another tab and back
   costs nothing, and the last plan is still on screen. */
const options = signal<ResizeOptions | null>(null);
const form = signal<ResizeSettings | null>(null);
const loadError = signal("");

const presets = signal<Record<string, unknown>>({});
const presetDefault = signal<string | null>(null);
const presetChosen = signal("");

const plan = signal<ResizePlan | null>(null);
/** The form the plan on screen was made from, to tell when it has gone stale. */
const planned = signal("");
const planBusy = signal(false);

const runJob = signal<string | null>(null);
const runResult = signal<ResizeResult | null>(null);

function setForm(next: ResizeSettings): void {
  form.value = next;
  save(FORM_KEY, next);
}

function patch(part: Partial<ResizeSettings>): void {
  const current = form.value;
  if (current) setForm({ ...current, ...part });
}

/** What Check and Start send: the form, on the folder the box has accepted. */
function requested(): ResizeConfig | null {
  const current = form.value;
  const folder = trainFolder.value;
  return current && folder ? { ...current, input_dir: folder.input_dir } : null;
}

/**
 * Fetch the catalogue once and seat the form in it: the server's defaults,
 * then what this browser had saved. A preset marked as the default wins over
 * the saved form.
 */
async function loadOptions(): Promise<void> {
  if (options.value) return;
  try {
    const data = await api.resizeOptions();
    const saved = load(FORM_KEY, null as unknown);
    let settings = mergeSettings(data.defaults, saved);
    const start = data.default ? data.presets[data.default] : null;
    if (data.default && start) {
      settings = mergeSettings(data.defaults, start);
      presetChosen.value = data.default;
    }
    presets.value = data.presets;
    presetDefault.value = data.default;
    options.value = data;
    form.value = settings;
    loadError.value = "";
  } catch (error) {
    loadError.value = error instanceof Error ? error.message : String(error);
  }
}

// ---------------------------------------------------------------------------
// presets
// ---------------------------------------------------------------------------
function applySettings(settings: ResizeSettings): void {
  setForm(settings);
}

function applyPreset(name: string): void {
  const list = options.value;
  presetChosen.value = name;
  if (!list || !name) return;
  const snapshot = presets.value[name];
  if (snapshot) applySettings(mergeSettings(list.defaults, snapshot));
}

function resetForm(): void {
  const list = options.value;
  if (!list) return;
  presetChosen.value = "";
  applySettings({ ...list.defaults });
}

function take(out: { presets: Record<string, unknown>; default: string | null }): void {
  presets.value = out.presets;
  presetDefault.value = out.default;
}

async function savePreset(name: string): Promise<boolean> {
  const list = options.value;
  const current = form.value;
  const clean = name.trim();
  if (!list || !current || !clean) return false;
  try {
    take(await api.writeResizePreset(clean, settingsOf(list.defaults, current)));
    presetChosen.value = clean;
    say("info", `preset ${clean} saved`);
    return true;
  } catch (error) {
    reportError(error);
    return false;
  }
}

async function removePreset(name: string): Promise<void> {
  try {
    take(await api.deleteResizePreset(name));
    if (presetChosen.value === name) presetChosen.value = "";
  } catch (error) {
    reportError(error);
  }
}

async function setPresetDefault(name: string | null): Promise<void> {
  try {
    take(await api.writeResizePresetDefault(name));
  } catch (error) {
    reportError(error);
  }
}

/** Hand the form on screen to the browser as a file. */
function exportForm(): void {
  const list = options.value;
  const current = form.value;
  if (!list || !current) return;
  const name = presetChosen.value || "preset";
  const blob = new Blob([exportText(name, settingsOf(list.defaults, current))], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = exportFileName(name);
  link.click();
  URL.revokeObjectURL(url);
}

/** Load an exported file into the form. Saving it as a preset is a separate press. */
async function importFile(file: File): Promise<void> {
  const list = options.value;
  if (!list) return;
  try {
    const read = parseImport(await file.text(), list.defaults);
    if (!read) {
      say("error", `${file.name} is not a resize preset`);
      return;
    }
    presetChosen.value = "";
    applySettings(read.settings);
    say("info", `loaded ${read.name || file.name}, not saved yet`);
  } catch (error) {
    reportError(error);
  }
}

// ---------------------------------------------------------------------------
// the folder
// ---------------------------------------------------------------------------
async function fetchPlan(): Promise<ResizePlan | null> {
  const current = requested();
  if (!current || planBusy.value) return null;
  planBusy.value = true;
  try {
    const found = await api.resizePlan(current);
    plan.value = found;
    planned.value = JSON.stringify(current);
    return found;
  } catch (error) {
    plan.value = null;
    reportError(error);
    return null;
  } finally {
    planBusy.value = false;
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function watchJob(jobId: string): Promise<void> {
  for (;;) {
    await sleep(1200);
    let job;
    try {
      job = await api.job(jobId);
    } catch (error) {
      runJob.value = null;
      reportError(error);
      return;
    }
    if (job.status === "queued" || job.status === "running") continue;
    runJob.value = null;
    // It described the images as they were.
    plan.value = null;
    void checkTrainFolder();
    if (job.status === "error") {
      say("error", job.error || "the resize failed");
      return;
    }
    const result = job.result as unknown as ResizeResult | null;
    if (result) {
      runResult.value = result;
      say("info", resizeResultLine(result));
    }
    return;
  }
}

/**
 * Start the run, once. The folder is read again first, so the confirm box
 * states what is there now rather than when Check was last pressed.
 */
async function start(): Promise<void> {
  const current = requested();
  if (!current || runJob.value) return;
  const found = await fetchPlan();
  if (!found) return;
  if (!planChanges(found)) {
    say("info", "every image already fits, nothing to resize");
    return;
  }
  if (!window.confirm(resizeConfirmation(found, current))) return;
  runResult.value = null;
  clearTaggerRun();
  try {
    const { job_id } = await api.resizeStart(current);
    runJob.value = job_id;
    void watchJob(job_id);
  } catch (error) {
    runJob.value = null;
    reportError(error);
  }
}

async function cancel(): Promise<void> {
  try {
    await api.interrupt();
    say("info", "stopping after the current image");
  } catch (error) {
    reportError(error);
  }
}

// ---------------------------------------------------------------------------
// left column
// ---------------------------------------------------------------------------
function ResizePresetBar() {
  const [asking, setAsking] = useState<"save" | "delete" | null>(null);
  const [name, setName] = useState("");
  const box = useRef<HTMLInputElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  const saved = presets.value;
  const names = Object.keys(saved).sort((a, b) => a.localeCompare(b));
  const fallback = presetDefault.value;
  const selected = presetChosen.value && presetChosen.value in saved ? presetChosen.value : "";

  useEffect(() => {
    if (asking === "save") {
      box.current?.focus();
      box.current?.select();
    }
  }, [asking]);

  const stop = () => setAsking(null);
  const commit = async () => {
    if (!name.trim()) return;
    if (await savePreset(name)) setAsking(null);
  };

  if (asking === "save") {
    const clean = name.trim();
    return (
      <div class="presets tagpresets resizepresets" role="group" aria-label="Resize presets">
        <input
          ref={box}
          class="preset-name"
          aria-label="Preset name"
          placeholder="Name this preset"
          value={name}
          onInput={(event) => setName((event.currentTarget as HTMLInputElement).value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              void commit();
            } else if (event.key === "Escape") {
              event.preventDefault();
              stop();
            }
          }}
        />
        <button type="button" disabled={!clean} onClick={() => void commit()}>
          {clean && clean in saved ? "Overwrite" : "Save"}
        </button>
        <button type="button" onClick={stop}>
          Cancel
        </button>
      </div>
    );
  }

  if (asking === "delete" && selected) {
    return (
      <div class="presets tagpresets resizepresets" role="group" aria-label="Resize presets">
        <span class="preset-ask">Delete {selected}?</span>
        <button
          type="button"
          onClick={() => {
            setAsking(null);
            void removePreset(selected);
          }}
        >
          Delete
        </button>
        <button type="button" onClick={stop}>
          Cancel
        </button>
      </div>
    );
  }

  const isDefault = !!selected && selected === fallback;

  return (
    <div class="presets tagpresets resizepresets" role="group" aria-label="Resize presets">
      <select
        class="preset-pick"
        aria-label="Preset"
        title="Load a preset into this form"
        value={selected}
        onChange={(event) => applyPreset((event.currentTarget as HTMLSelectElement).value)}
      >
        <option value="">No preset</option>
        {names.map((which) => (
          <option key={which} value={which}>
            {which === fallback ? `${which} (default)` : which}
          </option>
        ))}
      </select>

      <button
        type="button"
        onClick={() => {
          setName(selected);
          setAsking("save");
        }}
      >
        Save
      </button>
      <button
        type="button"
        disabled={!selected}
        aria-pressed={isDefault}
        title={isDefault ? "This form starts from this preset" : "Start this form from this preset"}
        onClick={() => void setPresetDefault(isDefault ? null : selected)}
      >
        {isDefault ? "Clear default" : "Set default"}
      </button>
      <button type="button" disabled={!selected} onClick={() => setAsking("delete")}>
        Delete
      </button>
      <button
        type="button"
        title="Download the settings on screen as a file"
        onClick={exportForm}
      >
        Export
      </button>
      <button
        type="button"
        title="Load settings from an exported file"
        onClick={() => picker.current?.click()}
      >
        Import
      </button>
      <button
        type="button"
        title="Put every setting back to the stock defaults"
        onClick={resetForm}
      >
        Reset
      </button>
      <input
        ref={picker}
        type="file"
        accept="application/json,.json"
        hidden
        onChange={(event) => {
          const input = event.currentTarget as HTMLInputElement;
          const file = input.files?.[0];
          input.value = "";
          if (file) void importFile(file);
        }}
      />
    </div>
  );
}

export function ResizePanel() {
  useEffect(() => {
    void loadOptions();
  }, []);

  const list = options.value;
  const current = form.value;

  if (!list || !current) {
    return (
      <div class="panel">
        <p class="empty">
          {loadError.value ? `Resize unavailable: ${loadError.value}` : "Reading the resize options."}
        </p>
      </div>
    );
  }

  const quality = current.format !== "png";

  return (
    <div>
      <ResizePresetBar />
      <div class="panel">
        <div class="panelhead">
          <strong>Size</strong>
          <span class="hint">An aim, not a rule: nothing is stretched to reach it.</span>
        </div>

        <div class="grid2">
          <Field label="Smallest side" hint={current.fill_max ? "Not used while every image goes to the largest side." : "Images under this are upscaled to it."}>
            <NumberBox
              label="Smallest side"
              value={current.min_side}
              min={64}
              max={8192}
              step={64}
              disabled={current.fill_max}
              onChange={(value) => patch({ min_side: Math.round(value) })}
            />
          </Field>
          <Field label="Largest side" hint={current.fill_max ? "Every image is scaled to this." : "Images over this are downscaled to it."}>
            <NumberBox
              label="Largest side"
              value={current.max_side}
              min={64}
              max={8192}
              step={64}
              onChange={(value) => patch({ max_side: Math.round(value) })}
            />
          </Field>
        </div>

        <div class="taginline resizefill">
          <Check
            label="Upscale to largest side"
            checked={current.fill_max}
            onChange={(value) => patch({ fill_max: value })}
          />
        </div>

        <div class="grid2">
          <Field label="Bucket step" hint="Both sides become a multiple of this. 1 turns it off.">
            <NumberBox
              label="Bucket step"
              value={current.bucket}
              min={1}
              max={1024}
              step={8}
              onChange={(value) => patch({ bucket: Math.round(value) })}
            />
          </Field>
          <Field label="Upscale model" hint="Only used on images that have to grow.">
            <Select
              label="Upscale model"
              value={current.upscaler}
              options={list.upscalers.map((id) => ({ id, label: id }))}
              onChange={(value) => patch({ upscaler: value })}
            />
          </Field>
        </div>
      </div>

      <div class="panel">
        <div class="panelhead">
          <strong>File</strong>
          <span class="hint">Each image replaces the original.</span>
        </div>

        <div class="grid2">
            <Field label="Format" hint={current.format === "keep" ? "" : "The old file is removed."}>
              <Select
                label="Format"
                value={current.format}
                options={list.formats.map((id) => ({ id, label: id === "keep" ? "Same as the original" : id }))}
                onChange={(value) => patch({ format: value })}
              />
            </Field>
            <Field label="Quality" hint="For jpg and webp.">
              <NumberBox
                label="Quality"
                value={current.quality}
                min={50}
                max={100}
                step={1}
                disabled={!quality}
                onChange={(value) => patch({ quality: Math.round(value) })}
              />
            </Field>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// right column
// ---------------------------------------------------------------------------
export function ResizeOutput() {
  const current = form.value;
  if (!current) return null;
  const dir = trainFolder.value?.input_dir ?? "";
  return <div><ResizeRunOutput /><ResizeImages dir={dir} plan={plan.value} revision={trainFolderRevision.value} /></div>;
}

function ResizeRunOutput() {
  const list = options.value;
  const current = form.value;
  if (!list || !current) return null;

  const found = plan.value;
  const asked = requested();
  const stale = !!found && planned.value !== JSON.stringify(asked);
  const running = runJob.value !== null;
  const result = runResult.value;
  const blocked = asked ? resizeBlocked(current) : "Set the train folder first";

  return (
    <div class="panel">
      <div class="panelhead">
        <strong>Resize the dataset</strong>
        <span class="hint">Overwrites your original images. Keep a backup.</span>
      </div>

      <div class="row tagrun dataload">
        <button
          type="button"
          class="btn"
          disabled={planBusy.value || running || !!blocked}
          title={blocked || "Read the image sizes and show what a run would do. Writes nothing."}
          onClick={() => void fetchPlan()}
        >
          {planBusy.value ? "Checking" : "Check"}
        </button>
        <button
          type="button"
          class="btn"
          disabled={planBusy.value || running || !!blocked}
          title={blocked || "Overwrite the images with their resized versions, after confirming"}
          onClick={() => void start()}
        >
          Start
        </button>
        {running ? (
          <button
            type="button"
            class="btn"
            title="Stop after the image being worked on"
            onClick={() => void cancel()}
          >
            Cancel
          </button>
        ) : null}
      </div>

      {blocked && asked ? (
        <div class="hint tagnote" data-bad="true">
          {blocked}
        </div>
      ) : null}

      {found ? (
        <div class="tagscan">
          <div>{planSummary(found)}</div>
          {planNotes(found, current).map((note) => (
            <div key={note} class="hint tagnote">
              {note}
            </div>
          ))}
          {stale ? <div class="hint tagnote">Settings changed since this check.</div> : null}
          {found.sizes.length ? (
            <div class="tagscores mono resizesizes" role="table" aria-label="Output sizes">
              {found.sizes.map((size) => (
                <div class="tagscore" role="row" key={`${size.width}x${size.height}`}>
                  <span class="name" role="cell">
                    {size.width} x {size.height}
                  </span>
                  <span class="num" role="cell">
                    {size.count}
                  </span>
                </div>
              ))}
              {found.more_sizes ? (
                <div class="tagscore">
                  <span class="num">and {found.more_sizes} more sizes</span>
                </div>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}

      {running ? <RunProgress /> : null}

      {result ? (
        <div class="tagscan">
          <div>{resizeResultLine(result)}</div>
          {result.errors.length ? (
            <ul class="tagerrors mono">
              {result.errors.slice(0, 5).map((item) => (
                <li key={item.file}>
                  {item.file}: {item.error}
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
