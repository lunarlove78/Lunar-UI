/**
 * Tagger as a tab: read tags out of pictures and write them next to the files.
 *
 * Two columns, the same as PNG Info. The left one is the whole of the setup --
 * which model, its thresholds, and the rules the tag list is put through --
 * bulk edits, the run that writes them, and one picture to try the settings
 * on first. The right one is the dataset: the folder as a grid with tag files,
 * and every tag in it (see taggerdata.tsx).
 *
 * Nothing here loads a model. Preview and Start are the only two controls that
 * reach the worker, and Start asks first, because it is the one that writes
 * files on a disk the rest of Lunar never touches.
 */

import { signal } from "@preact/signals";
import { useEffect, useRef, useState } from "preact/hooks";
import { api } from "../lib/api";
import { load, save } from "../lib/persist";
import {
  fileToDataUrl,
  progress,
  reportError,
  say,
  setField,
  tab,
} from "../lib/store";
import {
  applyTaggerSnapshot,
  blockedReasons,
  buildTaggerSnapshot,
  clearTaggerRun,
  downloadNote,
  draftsFromConfig,
  EMPTY_DRAFTS,
  formatScore,
  FURRY_CALIBRATIONS,
  FURRY_CATEGORIES,
  FURRY_IMPLICATIONS,
  furryFilterNote,
  furryModelOptions,
  keptCount,
  keptLabel,
  lengthLabel,
  mergeConfig,
  mergeDrafts,
  modeBlockedReason,
  modeHasCaption,
  modeHasTags,
  requestConfig,
  resultLine,
  scanSummary,
  sortedTags,
  startConfirmation,
  TAGGERINE_CATEGORIES,
  taggerLog,
  toggleExcluded,
  taggerStep,
  type TaggerBatchResult,
  type TaggerConfig,
  type TaggerDrafts,
  type TaggerOptions,
  type TaggerPreviewResult,
  type TaggedCount,
} from "../lib/tagger";
import { Accordion, Check, Field, NumberBox, Select, Slider } from "./controls";
import type { DatasetListing } from "../lib/dataset";
import { ImageWell } from "./imagewell";
import { SendButton } from "./sendmenu";
import { AllTagsBlock, BulkEditBlock, DatasetBlock, reloadDataset } from "./taggerdata";

const CONFIG_KEY = "taggerConfig";
const DRAFTS_KEY = "taggerDrafts";

/* Module level, so a trip to another tab and back costs nothing: the options
   are fetched once, and the form, the picture and the last scan are all still
   where you left them. */
const options = signal<TaggerOptions | null>(null);
const config = signal<TaggerConfig | null>(null);
const drafts = signal<TaggerDrafts>(EMPTY_DRAFTS);
const loadError = signal<string>("");

const image = signal<{ url: string; name: string } | null>(null);
const preview = signal<TaggerPreviewResult | null>(null);
const previewBusy = signal(false);

const scan = signal<TaggedCount | null>(null);
const runJob = signal<string | null>(null);
const runResult = signal<TaggerBatchResult | null>(null);

/* Open state of the long sections. Not persisted: they start shut, which
   is the point of them, and a section left open in another session is not a
   setting anybody meant to keep. */
const captionOpen = signal(false);
const rulesOpen = signal(false);
const furryOpen = signal(false);

/* The saved presets, as the server holds them, and which one the tab starts
   from. `presetChosen` is only what the box shows: the form itself is the
   truth, and it stops being the preset the moment a field is touched. */
const presets = signal<Record<string, unknown>>({});
const presetDefault = signal<string | null>(null);
const presetChosen = signal<string>("");

// ---------------------------------------------------------------------------
// the form
// ---------------------------------------------------------------------------
function setConfig(next: TaggerConfig): void {
  config.value = next;
  save(CONFIG_KEY, next);
}

function patch(part: Partial<TaggerConfig>): void {
  const current = config.value;
  if (!current) return;
  setConfig({ ...current, ...part });
}

type Section = "furry" | "anime" | "taggerine" | "caption" | "combine" | "operators";

function patchSection<K extends Section>(key: K, part: Partial<TaggerConfig[K]>): void {
  const current = config.value;
  if (!current) return;
  setConfig({ ...current, [key]: { ...current[key], ...part } });
}

function setDrafts(part: Partial<TaggerDrafts>): void {
  const next = { ...drafts.value, ...part };
  drafts.value = next;
  save(DRAFTS_KEY, next);
}

/**
 * Fetch the catalogue once and seat the form in it: the server's own defaults
 * first, then whatever this browser had saved, held to the shape the server
 * just described so a stale entry can never produce a 422. A preset marked as
 * the default wins over the saved form.
 */
async function loadOptions(): Promise<void> {
  if (options.value) return;
  try {
    const data = await api.taggerOptions();
    const merged = mergeConfig(data.defaults, load(CONFIG_KEY, null as unknown));
    const savedDrafts = load(DRAFTS_KEY, null as unknown);
    options.value = data;

    let nextConfig = merged;
    let nextDrafts = savedDrafts ? mergeDrafts(savedDrafts) : draftsFromConfig(merged);
    try {
      const saved = await api.taggerPresets();
      presets.value = saved.presets;
      presetDefault.value = saved.default;
      const start = saved.default ? saved.presets[saved.default] : null;
      if (saved.default && start) {
        const applied = applyTaggerSnapshot(data.defaults, start);
        nextConfig = applied.config;
        nextDrafts = applied.drafts;
        presetChosen.value = saved.default;
      }
    } catch (error) {
      // A preset set that cannot be read is not a reason to lose the tab.
      reportError(error);
    }

    config.value = nextConfig;
    drafts.value = nextDrafts;
    loadError.value = "";
  } catch (error) {
    loadError.value = error instanceof Error ? error.message : String(error);
  }
}

// ---------------------------------------------------------------------------
// presets
// ---------------------------------------------------------------------------
function applyPreset(name: string): void {
  const list = options.value;
  const current = config.value;
  presetChosen.value = name;
  if (!list || !current || !name) return;
  const snapshot = presets.value[name];
  if (!snapshot) return;
  const applied = applyTaggerSnapshot(list.defaults, snapshot);
  setConfig(applied.config);
  setDrafts(applied.drafts);
}

/** Back to the server's own defaults. */
function resetForm(): void {
  const list = options.value;
  const current = config.value;
  if (!list || !current) return;
  const next = { ...list.defaults };
  presetChosen.value = "";
  setConfig(next);
  setDrafts(draftsFromConfig(next));
}

async function savePreset(name: string): Promise<boolean> {
  const current = config.value;
  const clean = name.trim();
  if (!current || !clean) return false;
  try {
    const out = await api.writeTaggerPreset(
      clean,
      buildTaggerSnapshot(current, drafts.value),
    );
    presets.value = out.presets;
    presetDefault.value = out.default;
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
    const out = await api.deleteTaggerPreset(name);
    presets.value = out.presets;
    presetDefault.value = out.default;
    if (presetChosen.value === name) presetChosen.value = "";
  } catch (error) {
    reportError(error);
  }
}

async function setPresetDefault(name: string | null): Promise<void> {
  try {
    const out = await api.writeTaggerPresetDefault(name);
    presets.value = out.presets;
    presetDefault.value = out.default;
  } catch (error) {
    reportError(error);
  }
}

// ---------------------------------------------------------------------------
// the picture
// ---------------------------------------------------------------------------
/** Take an image over to the Tagger and read it there. */
export async function sendToTagger(dataUrl: string, name?: string): Promise<void> {
  image.value = { url: dataUrl, name: name ?? "that image" };
  preview.value = null;
  tab.value = "tagger";
}

async function takeFile(file: File): Promise<void> {
  try {
    image.value = { url: await fileToDataUrl(file), name: file.name };
    preview.value = null;
  } catch (error) {
    reportError(error);
  }
}

async function runPreview(): Promise<void> {
  const source = image.value;
  const current = config.value;
  if (!source || !current || previewBusy.value) return;
  previewBusy.value = true;
  try {
    preview.value = await api.taggerPreview(source.url, requestConfig(current, drafts.value));
  } catch (error) {
    reportError(error);
  } finally {
    previewBusy.value = false;
  }
}

// ---------------------------------------------------------------------------
// the folder
// ---------------------------------------------------------------------------
/** The run block's counts are the loaded dataset's: one read of the folder, not two. */
function noteDataset(found: DatasetListing | null): void {
  scan.value = found
    ? { count: found.count, with_txt: found.with_txt, input_dir: found.input_dir }
    : null;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Follow the queued job to its end. The bar comes off the shared `progress`
 * signal the worker already feeds; this is only here for the counts, which
 * arrive on the job itself rather than on an event.
 */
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
    if (job.status === "error") {
      say("error", job.error || "the batch failed");
      return;
    }
    const result = job.result as unknown as TaggerBatchResult | null;
    if (result) {
      runResult.value = result;
      say("info", resultLine(result));
    }
    void reloadDataset();
    return;
  }
}

/**
 * Start the batch, once. The confirmation is not ceremony: this is the one
 * control in Lunar that writes files into a folder the user named, and it
 * states the count, the destination and what happens to the .txt files that
 * are there already before it does.
 */
async function start(): Promise<void> {
  const current = config.value;
  const found = scan.value;
  if (!current || !found || runJob.value) return;
  if (!window.confirm(startConfirmation(found, current.existing_txt))) return;
  runResult.value = null;
  clearTaggerRun();
  try {
    const { job_id } = await api.taggerStart({
      ...requestConfig(current, drafts.value),
      input_dir: found.input_dir,
    });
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
// left column: the setup
// ---------------------------------------------------------------------------
function ModeBlock({ options: list, config: form }: { options: TaggerOptions; config: TaggerConfig }) {
  const reasons = blockedReasons(list);
  const pending = downloadNote(list, form.mode, form.furry.model_file);
  const blocked = modeBlockedReason(list, form.mode);
  // Re-counted from the last preview's scores, so a threshold shows its
  // effect while it is dragged. Only Taggerine sends them.
  const candidates = preview.value?.candidates;
  const kept = candidates
    ? `${keptLabel(keptCount(candidates, form.taggerine))} kept on the preview image`
    : null;

  return (
    <div class="panel">
      <Field label="Mode">
        <select
          aria-label="Mode"
          title="Which models this run loads"
          value={form.mode}
          onChange={(event) => patch({ mode: (event.currentTarget as HTMLSelectElement).value })}
        >
          {list.modes.map((mode) => {
            const why = modeBlockedReason(list, mode);
            return (
              <option key={mode} value={mode} disabled={!!why} title={why ?? mode}>
                {mode}
                {why ? " (unavailable)" : ""}
              </option>
            );
          })}
        </select>
      </Field>

      {reasons.map((reason) => (
        <div key={reason} class="hint tagnote">
          {reason}
        </div>
      ))}
      {pending ? <div class="hint tagnote">{pending}</div> : null}
      {blocked ? <div class="hint tagnote" data-bad="true">{blocked}</div> : null}

      {form.mode.startsWith("furry") ? (
        <>
          <div class="grid2">
            <Field label="Furry model">
              <Select
                label="Furry model"
                value={form.furry.model_file}
                options={furryModelOptions(list)}
                onChange={(value) => patchSection("furry", { model_file: value })}
              />
            </Field>
            <Field label="Calibration">
              <Select
                label="Calibration"
                value={form.furry.calibration}
                options={FURRY_CALIBRATIONS}
                onChange={(value) => patchSection("furry", { calibration: value })}
              />
            </Field>
          </div>
          {form.furry.calibration === "threshold" ? (
            <Slider
              label="Furry threshold"
              value={form.furry.threshold}
              min={0}
              max={1}
              step={0.01}
              onChange={(value) => patchSection("furry", { threshold: value })}
            />
          ) : (
            <div class="grid2">
              {form.furry.calibration === "confidence" ? (
                <Slider
                  label="Confidence"
                  value={form.furry.confidence}
                  min={0}
                  max={1}
                  step={0.01}
                  hint="0 keeps speculative tags, 1 only the surest"
                  onChange={(value) => patchSection("furry", { confidence: value })}
                />
              ) : (
                <Slider
                  label={form.furry.calibration === "f" ? "Beta" : "False positive weight"}
                  value={form.furry.beta}
                  min={0.25}
                  max={4}
                  step={0.05}
                  hint={
                    form.furry.calibration === "f"
                      ? "1 is even; lower favours precision, fewer tags"
                      : "how much a wrong tag costs against a missed one"
                  }
                  onChange={(value) => patchSection("furry", { beta: value })}
                />
              )}
              <Slider
                label="Precision floor"
                value={form.furry.precision_floor}
                min={0}
                max={1}
                step={0.01}
                hint="raise it to drop rarer, less accurate tags"
                onChange={(value) => patchSection("furry", { precision_floor: value })}
              />
            </div>
          )}
          <div class="field">
            <Check
              label="Include the rating tag"
              checked={form.furry.include_rating}
              onChange={(value) => patchSection("furry", { include_rating: value })}
            />
          </div>
        </>
      ) : null}

      {form.mode.startsWith("anime") ? (
        <>
          <div class="grid2">
            <Slider
              label="General threshold"
              value={form.anime.general_threshold}
              min={0}
              max={1}
              step={0.01}
              onChange={(value) => patchSection("anime", { general_threshold: value })}
            />
            <Slider
              label="Character threshold"
              value={form.anime.character_threshold}
              min={0}
              max={1}
              step={0.01}
              onChange={(value) => patchSection("anime", { character_threshold: value })}
            />
          </div>
          <div class="field">
            <Check
              label="Include the rating tag"
              checked={form.anime.include_rating}
              onChange={(value) => patchSection("anime", { include_rating: value })}
            />
          </div>
        </>
      ) : null}

      {form.mode.startsWith("taggerine") ? (
        <>
          <div class="grid2">
            <Slider
              label="Taggerine threshold"
              value={form.taggerine.threshold}
              min={0}
              max={1}
              step={0.001}
              logit
              hint={kept ?? "spaced for the ends, where the scores bunch up"}
              onChange={(value) => patchSection("taggerine", { threshold: value })}
            />
            <Slider
              label="Image size"
              value={form.taggerine.max_size}
              min={512}
              max={2048}
              step={64}
              hint="long edge in pixels; higher costs more VRAM"
              onChange={(value) => patchSection("taggerine", { max_size: value })}
            />
          </div>
          <div class="field">
            <span class="label">Include</span>
            <div class="taginline">
              {TAGGERINE_CATEGORIES.map((category) => (
                <Check
                  key={category.id}
                  label={category.label}
                  checked={!form.taggerine.exclude_categories.includes(category.id)}
                  onChange={(value) =>
                    patchSection("taggerine", {
                      exclude_categories: toggleExcluded(
                        form.taggerine.exclude_categories,
                        category.id,
                        value,
                      ),
                    })
                  }
                />
              ))}
            </div>
          </div>
          {/* the model is seldom sure of an artist, so they are kept lower */}
          {!form.taggerine.exclude_categories.includes("artist") ? (
            <div class="grid2">
              <Slider
                label="Artist threshold"
                value={form.taggerine.artist_threshold ?? 0.15}
                min={0}
                max={1}
                step={0.001}
                logit
                hint="artists rarely score high; lower finds more, and more wrong ones"
                onChange={(value) => patchSection("taggerine", { artist_threshold: value })}
              />
            </div>
          ) : null}
        </>
      ) : null}

      {!modeHasTags(form.mode) ? (
        <div class="hint tagnote">
          This mode writes a caption only, so the thresholds and the tag rules do not apply.
        </div>
      ) : null}
    </div>
  );
}

function FurryBlock({ options: list, config: form }: { options: TaggerOptions; config: TaggerConfig }) {
  const furry = form.furry;
  const text = (key: "exclude_tags" | "exclusive_groups" | "prefix") =>
    (event: Event) => patchSection("furry", { [key]: (event.currentTarget as HTMLInputElement).value });

  return (
    <Accordion
      name="Furry filters and format"
      note={furryFilterNote(furry)}
      open={furryOpen.value}
      onToggle={(open) => (furryOpen.value = open)}
    >
      <div class="grid2">
        <Field label="Implications">
          <Select
            label="Implications"
            value={furry.implications}
            options={(list.furry?.implications ?? FURRY_IMPLICATIONS).map((mode) => ({
              id: mode,
              label: mode,
            }))}
            onChange={(value) => patchSection("furry", { implications: value })}
          />
        </Field>
        <Field label="Prefix">
          <input
            type="text"
            aria-label="Prefix"
            title="Written first, separated by commas; a tag here is not repeated after it"
            spellcheck={false}
            value={furry.prefix}
            onInput={text("prefix")}
          />
        </Field>
      </div>
      <div class="field">
        <span class="label">Include</span>
        <div class="taginline">
          {FURRY_CATEGORIES.map((category) => (
            <Check
              key={category.id}
              label={category.label}
              checked={!furry.exclude_categories.includes(category.id)}
              onChange={(value) =>
                patchSection("furry", {
                  exclude_categories: toggleExcluded(furry.exclude_categories, category.id, value),
                })
              }
            />
          ))}
        </div>
      </div>
      <Field label="Exclude tags" hint="Separate with commas.">
        <textarea
          aria-label="Exclude tags"
          rows={2}
          spellcheck={false}
          value={furry.exclude_tags}
          onInput={text("exclude_tags")}
        />
      </Field>
      <Field
        label="Exclusive groups"
        hint="One group per line, tags separated by spaces. Only the best scoring tag of a group is kept."
      >
        <textarea
          aria-label="Exclusive groups"
          rows={2}
          spellcheck={false}
          value={furry.exclusive_groups}
          onInput={text("exclusive_groups")}
        />
      </Field>
      <div class="field">
        <Check
          label="Spaces instead of underscores"
          checked={furry.spaces}
          onChange={(value) => patchSection("furry", { spaces: value })}
        />
      </div>
    </Accordion>
  );
}

function CaptionBlock({ options: list, config: form }: { options: TaggerOptions; config: TaggerConfig }) {
  const chosen = form.caption.extra_options;
  const named = chosen.includes(list.caption.name_option);

  const toggleExtra = (text: string, on: boolean) => {
    const next = on ? [...chosen, text] : chosen.filter((item) => item !== text);
    patchSection("caption", { extra_options: next });
  };

  return (
    <Accordion
      name="Caption settings"
      open={captionOpen.value}
      onToggle={(open) => (captionOpen.value = open)}
    >
      <div class="grid2">
        <Field label="Caption type">
          <Select
            label="Caption type"
            value={form.caption.caption_type}
            options={list.caption.types.map((id) => ({ id, label: id }))}
            onChange={(value) => patchSection("caption", { caption_type: value })}
          />
        </Field>
        <Field label="Length">
          <Select
            label="Length"
            value={form.caption.caption_length}
            options={list.caption.lengths.map((id) => ({ id, label: lengthLabel(id) }))}
            onChange={(value) => patchSection("caption", { caption_length: value })}
          />
        </Field>
      </div>

      <Field label="Extra instructions" hint="Each one is added to the prompt as written.">
        <div class="taglong">
          {list.caption.extra_options.map((text) => (
            <Check
              key={text}
              label={text}
              checked={chosen.includes(text)}
              onChange={(on) => toggleExtra(text, on)}
            />
          ))}
        </div>
      </Field>

      {named ? (
        <Field label="Name" hint="Fills the {name} in the instruction above.">
          <input
            type="text"
            aria-label="Name"
            value={form.caption.name_input}
            onInput={(event) =>
              patchSection("caption", {
                name_input: (event.currentTarget as HTMLInputElement).value,
              })
            }
          />
        </Field>
      ) : null}

      <Field label="Custom prompt">
        <textarea
          aria-label="Custom prompt"
          rows={2}
          value={form.caption.system_prompt}
          onInput={(event) =>
            patchSection("caption", {
              system_prompt: (event.currentTarget as HTMLTextAreaElement).value,
            })
          }
        />
      </Field>

      <div class="grid2">
        <Slider
          label="Temperature"
          value={form.caption.temperature}
          min={0}
          max={2}
          step={0.05}
          disabled={form.caption.greedy}
          onChange={(value) => patchSection("caption", { temperature: value })}
        />
        <Slider
          label="Top p"
          value={form.caption.top_p}
          min={0}
          max={1}
          step={0.01}
          disabled={form.caption.greedy}
          onChange={(value) => patchSection("caption", { top_p: value })}
        />
      </div>

      <Slider
        label="Max new tokens"
        value={form.caption.max_new_tokens}
        min={16}
        max={2048}
        step={16}
        onChange={(value) => patchSection("caption", { max_new_tokens: Math.round(value) })}
      />

      <div class="field">
        <Check
          label="Greedy (ignores temperature and top p)"
          checked={form.caption.greedy}
          onChange={(value) => patchSection("caption", { greedy: value })}
        />
      </div>
    </Accordion>
  );
}

function RulesBlock({ options: list, config: form }: { options: TaggerOptions; config: TaggerConfig }) {
  const ops = form.operators;
  const both = modeHasCaption(form.mode) && modeHasTags(form.mode);

  return (
    <Accordion
      name="Tag rules"
      open={rulesOpen.value}
      onToggle={(open) => (rulesOpen.value = open)}
    >
      <div class="field taginline">
        <Check
          label="Underscores to spaces"
          checked={ops.underscores_to_spaces}
          onChange={(value) => patchSection("operators", { underscores_to_spaces: value })}
        />
        <Check
          label="Lowercase"
          checked={ops.lowercase}
          onChange={(value) => patchSection("operators", { lowercase: value })}
        />
        <Check
          label="Remove duplicates"
          checked={ops.dedupe}
          onChange={(value) => patchSection("operators", { dedupe: value })}
        />
      </div>

      <Field
        label="Find and replace"
        hint="Separate with commas, as find => replace. Leave the right half empty to drop the tag."
      >
        <textarea
          aria-label="Find and replace"
          rows={2}
          spellcheck={false}
          value={drafts.value.replace}
          onInput={(event) =>
            setDrafts({ replace: (event.currentTarget as HTMLTextAreaElement).value })
          }
        />
      </Field>

      <Field label="Remove tags" hint="Separate with commas.">
        <textarea
          aria-label="Remove tags"
          rows={2}
          spellcheck={false}
          value={drafts.value.remove}
          onInput={(event) =>
            setDrafts({ remove: (event.currentTarget as HTMLTextAreaElement).value })
          }
        />
      </Field>

      <div class="field taginline">
        <Check
          label="Regex"
          checked={ops.remove_regex}
          onChange={(value) => patchSection("operators", { remove_regex: value })}
        />
        <Check
          label="Case sensitive"
          checked={ops.remove_case_sensitive}
          onChange={(value) => patchSection("operators", { remove_case_sensitive: value })}
        />
      </div>
      <div class="hint tagnote">Both flags apply to the two boxes above.</div>

      <div class="grid2">
        <Field label="Sort">
          <Select
            label="Sort"
            value={ops.sort}
            options={list.sort_modes.map((id) => ({
              id,
              label: id === "confidence" ? "confidence (as the model ranked them)" : id,
            }))}
            onChange={(value) => patchSection("operators", { sort: value })}
          />
        </Field>
        <Field label="Max tags" hint="0 means no ceiling.">
          <NumberBox
            label="Max tags"
            value={ops.max_tags ?? 0}
            min={0}
            max={999}
            step={1}
            onChange={(value) =>
              patchSection("operators", { max_tags: value > 0 ? Math.floor(value) : null })
            }
          />
        </Field>
      </div>

      <Field label="Add to the front" hint="Separate with commas. Added after sorting.">
        <textarea
          aria-label="Add to the front"
          rows={2}
          spellcheck={false}
          value={drafts.value.prepend}
          onInput={(event) =>
            setDrafts({ prepend: (event.currentTarget as HTMLTextAreaElement).value })
          }
        />
      </Field>

      <Field label="Add to the end" hint="Separate with commas.">
        <textarea
          aria-label="Add to the end"
          rows={2}
          spellcheck={false}
          value={drafts.value.append}
          onInput={(event) =>
            setDrafts({ append: (event.currentTarget as HTMLTextAreaElement).value })
          }
        />
      </Field>

      {both ? (
        <div class="grid2">
          <Field label="Order">
            <Select
              label="Order"
              value={form.combine.order}
              options={list.combine_orders.map((id) => ({
                id,
                label: id === "tags_first" ? "tags, then caption" : "caption, then tags",
              }))}
              onChange={(value) => patchSection("combine", { order: value })}
            />
          </Field>
          <Field label="Separator" hint="\n is a line break.">
            <input
              type="text"
              aria-label="Separator"
              value={form.combine.separator.replace(/\n/g, "\\n")}
              onInput={(event) =>
                patchSection("combine", {
                  separator: (event.currentTarget as HTMLInputElement).value.replace(/\\n/g, "\n"),
                })
              }
            />
          </Field>
        </div>
      ) : null}
    </Accordion>
  );
}

/**
 * The preset row above the form. It is the tab strip's cluster, moved to the
 * top of the column the presets are about: the same quiet select and text
 * buttons, on one line, adding no height of its own.
 */
function TaggerPresetBar() {
  const [asking, setAsking] = useState<"save" | "delete" | null>(null);
  const [name, setName] = useState("");
  const box = useRef<HTMLInputElement>(null);

  const saved = presets.value;
  const names = Object.keys(saved).sort((a, b) => a.localeCompare(b));
  const fallback = presetDefault.value;
  // A preset deleted in another window is no longer a thing the box can show.
  const selected = presetChosen.value && presetChosen.value in saved ? presetChosen.value : "";

  useEffect(() => {
    if (asking === "save") {
      box.current?.focus();
      box.current?.select();
    }
  }, [asking]);

  const cancel = () => setAsking(null);

  const commit = async () => {
    if (!name.trim()) return;
    if (await savePreset(name)) setAsking(null);
  };

  if (asking === "save") {
    const clean = name.trim();
    return (
      <div class="presets tagpresets" role="group" aria-label="Presets">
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
              cancel();
            }
          }}
        />
        <button type="button" disabled={!clean} onClick={() => void commit()}>
          {clean && clean in saved ? "Overwrite" : "Save"}
        </button>
        <button type="button" onClick={cancel}>
          Cancel
        </button>
      </div>
    );
  }

  if (asking === "delete" && selected) {
    return (
      <div class="presets tagpresets" role="group" aria-label="Presets">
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
        <button type="button" onClick={cancel}>
          Cancel
        </button>
      </div>
    );
  }

  const isDefault = !!selected && selected === fallback;

  return (
    <div class="presets tagpresets" role="group" aria-label="Presets">
      <select
        class="preset-pick"
        aria-label="Preset"
        title="Load a preset into this tab"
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
        title={
          isDefault ? "This tab starts from this preset" : "Start this tab from this preset"
        }
        onClick={() => void setPresetDefault(isDefault ? null : selected)}
      >
        {isDefault ? "Clear default" : "Set default"}
      </button>
      <button type="button" disabled={!selected} onClick={() => setAsking("delete")}>
        Delete
      </button>
      <button
        type="button"
        title="Put every setting back to the stock defaults, folders left alone"
        onClick={resetForm}
      >
        Reset
      </button>
    </div>
  );
}

export function TaggerPanel() {
  useEffect(() => {
    void loadOptions();
  }, []);

  const list = options.value;
  const form = config.value;

  if (!list || !form) {
    return (
      <div class="panel">
        <p class="empty">
          {loadError.value ? `Tagger unavailable: ${loadError.value}` : "Reading the tagger options."}
        </p>
      </div>
    );
  }

  return (
    <div>
      <TaggerPresetBar />
      <ModeBlock options={list} config={form} />
      {form.mode.startsWith("furry") ? <FurryBlock options={list} config={form} /> : null}
      {modeHasCaption(form.mode) ? <CaptionBlock options={list} config={form} /> : null}
      {modeHasTags(form.mode) ? <RulesBlock options={list} config={form} /> : null}
      <BulkEditBlock />
      <BatchBlock options={list} config={form} />
      <PreviewBlock config={form} />
    </div>
  );
}

// ---------------------------------------------------------------------------
// one picture, then the run over the folder
// ---------------------------------------------------------------------------
const PREVIEW_ID = "tagger-preview";

function PreviewBlock({ config: form }: { config: TaggerConfig }) {
  const source = image.value;
  const result = preview.value;
  const blocked = modeBlockedReason(options.value, form.mode);

  const send = (target: "txt2img" | "img2img") => {
    if (!result) return;
    setField("prompt", result.text, target);
    tab.value = target;
    say("info", `prompt replaced on ${target}`);
  };

  const copy = () => {
    if (!result) return;
    navigator.clipboard
      .writeText(result.text)
      .then(() => say("info", "copied"))
      .catch(reportError);
  };

  return (
    <div class="panel" id={PREVIEW_ID}>
      <div class="panelhead">
        <strong>Preview</strong>
        <span class="hint">One image, nothing written to disk.</span>
      </div>

      {source ? (
        <div class="srcbox srcstill tagstill">
          <img src={source.url} alt={source.name} />
          <button
            type="button"
            class="btn srcclear"
            title="Read a different image"
            onClick={() => {
              image.value = null;
              preview.value = null;
            }}
          >
            Remove
          </button>
          <span class="srcmeta mono" title={source.name}>
            {source.name}
          </span>
        </div>
      ) : (
        <ImageWell
          label="Drop an image, click to pick one, or paste with Ctrl+V"
          onFile={(file) => void takeFile(file)}
        />
      )}

      <div class="row tagrun">
        <button
          type="button"
          class="btn"
          disabled={!source || previewBusy.value || !!blocked}
          title={
            blocked
              ? blocked
              : source
                ? "Tag this one image with the settings above"
                : "Load an image first"
          }
          onClick={() => void runPreview()}
        >
          {previewBusy.value ? "Tagging" : "Preview"}
        </button>
      </div>

      {result ? (
        <>
          <Field label="Output .txt">
            <textarea
              class="mono"
              aria-label="Output .txt"
              readOnly
              rows={4}
              value={result.text}
            />
          </Field>

          {result.tags.length ? (
            <Field label={`Tags (${result.tags.length})`}>
              <div class="tagscores mono">
                {sortedTags(result.tags).map((item) => (
                  <div key={`${item.tag}:${item.category}`} class="tagscore">
                    <span class="name" title={item.category}>
                      {item.tag}
                    </span>
                    <span class="num">{formatScore(item.score)}</span>
                  </div>
                ))}
              </div>
            </Field>
          ) : null}

          <div class="outbar">
            <button type="button" class="btn" title="Copy the .txt text" onClick={copy}>
              Copy
            </button>
            {/* The two buttons beside this one send the TEXT to a prompt; this
                one sends the picture, which is a different thing to do with the
                same read. Only the one image the preview is of: a folder batch
                has no single picture for it to mean. */}
            {source ? (
              <SendButton
                payload={{
                  image: async () => ({ dataUrl: source.url, name: source.name }),
                  source: "tagger",
                }}
                title="Send this image to another tab"
              />
            ) : null}
            <button
              type="button"
              class="btn"
              title="Replace the txt2img prompt with this text and go there"
              onClick={() => send("txt2img")}
            >
              &rarr; txt2img
            </button>
            <button
              type="button"
              class="btn"
              title="Replace the img2img prompt with this text and go there"
              onClick={() => send("img2img")}
            >
              &rarr; img2img
            </button>
          </div>
        </>
      ) : (
        <p class="empty">Drop an image above and press Preview to see what the settings produce.</p>
      )}
    </div>
  );
}

export function RunProgress() {
  const step = taggerStep.value;
  const bar = progress.value;
  const pct = bar.steps ? Math.min(100, (bar.step / bar.steps) * 100) : 0;
  const log = taggerLog.value;

  return (
    <div class="progress tagprogress">
      <div class="nums">
        <span>
          <b>
            {bar.step}/{bar.steps || "?"}
          </b>{" "}
          images
        </span>
        {step ? (
          <span>
            <b>{step.written}</b> written
          </span>
        ) : null}
        {step ? (
          <span>
            <b>{step.skipped}</b> skipped
          </span>
        ) : null}
        {step && step.failed ? (
          <span>
            <b>{step.failed}</b> failed
          </span>
        ) : null}
      </div>
      <div class="strip">
        <i style={{ width: `${pct}%` }} />
      </div>
      {step ? (
        <div class="hint tagnote" title={step.file}>
          {step.file}
        </div>
      ) : null}
      {log ? <div class="hint tagnote">{log}</div> : null}
    </div>
  );
}

function BatchBlock({ options: list, config: form }: { options: TaggerOptions; config: TaggerConfig }) {
  const found = scan.value;
  const running = runJob.value !== null;
  const result = runResult.value;
  const blocked = modeBlockedReason(list, form.mode);

  return (
    <div class="panel">
      <div class="panelhead">
        <strong>Tag the dataset</strong>
        <span class="hint">Runs the model. Writes one .txt per image.</span>
      </div>

      <div class="grid2">
        <Field label="Existing .txt">
          <Select
            label="Existing .txt"
            value={form.existing_txt}
            options={list.existing_txt.map((id) => ({
              id,
              label:
                id === "skip"
                  ? "skip the image"
                  : id === "overwrite"
                    ? "overwrite the file"
                    : "merge into the file",
            }))}
            onChange={(value) => patch({ existing_txt: value })}
          />
        </Field>
        {form.existing_txt === "merge" ? (
          <Field label="New tags go">
            <Select
              label="New tags go"
              value={form.merge_position}
              options={[
                { id: "append", label: "After the old" },
                { id: "prepend", label: "Before the old" },
              ]}
              onChange={(value) => patch({ merge_position: value })}
            />
          </Field>
        ) : null}
      </div>

      <div class="row tagrun">
        <button
          type="button"
          class="btn"
          disabled={running || !found || found.count === 0 || !!blocked}
          title={
            blocked
              ? blocked
              : found
                ? "Write a .txt for every image found, after confirming"
                : "Set the train folder first"
          }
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

      {found ? (
        <div class="tagscan">
          <div>{scanSummary(found, form.existing_txt)}</div>
          <div class="hint tagnote">
            Writing beside each image, inside {found.input_dir}
          </div>
        </div>
      ) : null}

      {running ? <RunProgress /> : null}

      {result ? (
        <div class="tagscan">
          <div>{resultLine(result)}</div>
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

export function TaggerOutput() {
  const list = options.value;
  const form = config.value;
  if (!list || !form) return null;

  return (
    <div>
      <DatasetBlock
        onLoaded={noteDataset}
        onTest={(dataUrl, name) => {
          image.value = { url: dataUrl, name };
          preview.value = null;
          // It sits at the foot of the other column, usually off screen.
          requestAnimationFrame(() =>
            document.getElementById(PREVIEW_ID)?.scrollIntoView({ block: "nearest" }),
          );
        }}
      />
      <AllTagsBlock />
    </div>
  );
}
