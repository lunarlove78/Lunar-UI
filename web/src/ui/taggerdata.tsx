/**
 * The Tagger's dataset: the folder, its pictures, and the tag files beside them.
 *
 * The folder is read into a grid of thumbnails. Picking one puts the picture
 * next to its .txt, which can be edited and saved by hand. Bulk edit runs one
 * change (remove, replace, prepend, append) over every tag file the grid is
 * showing, so the filter above the grid is also how an edit is aimed.
 *
 * None of this needs a model, and all of it works in place on the folder in
 * the box the Tagger's tabs share. A bulk edit reports what it would change and asks before it does it.
 * All tags removes on one click instead, and keeps one step of undo.
 */

import { computed, signal } from "@preact/signals";
import { useEffect } from "preact/hooks";
import { api } from "../lib/api";
import { captionDelta, commaTags, editCaption, selectRels } from "../lib/datasetedit";
import {
  baseName,
  buildEdit,
  countTags,
  datasetFileUrl,
  datasetThumbUrl,
  dedupeTags,
  editConfirmation,
  editIsEmpty,
  editSummary,
  EMPTY_BULK,
  filterItems,
  listTags,
  splitTags,
  withText,
  type BulkDrafts,
  type BulkEditResult,
  type DatasetItem,
  type DatasetListing,
  type DatasetShow,
  type TagSort,
} from "../lib/dataset";
import { trainFolder, trainFolderRevision } from "../lib/trainfolder";
import { fileToDataUrl, reportError, say } from "../lib/store";
import { Check, Field, Select } from "./controls";
import { Cross } from "./icons";
import { SendButton } from "./sendmenu";

/** How many tiles the grid draws at a time. The rest wait behind a button. */
const PAGE = 240;

/** The same for the All tags list. */
const TAG_PAGE = 400;

const listing = signal<DatasetListing | null>(null);
const busy = signal(false);

const query = signal("");
const show = signal<DatasetShow>("all");
const limit = signal(PAGE);

const selected = signal<string | null>(null);
const chosen = signal<Set<string>>(new Set());
const anchor = signal<string | null>(null);
const addTags = signal("");
const removeTags = signal("");
const draft = signal("");
const saving = signal(false);

const bulk = signal<BulkDrafts>(EMPTY_BULK);
const bulkResult = signal<BulkEditResult | null>(null);
const bulkBusy = signal(false);

const tagQuery = signal("");
const tagSort = signal<TagSort>("most");
const tagLimit = signal(TAG_PAGE);
const allTags = computed(() => countTags(listing.value?.items ?? []));
/** The last removal, for as long as it can be put back. */
const lastRemoved = signal<{ tag: string; changed: number; token: string } | null>(null);

/** Told whenever the listing changes, so the run block's counts follow it. */
let loadedHook: ((next: DatasetListing | null) => void) | null = null;

function setListing(next: DatasetListing | null): void {
  listing.value = next;
  loadedHook?.(next);
}

function itemFor(rel: string | null): DatasetItem | null {
  if (!rel) return null;
  return listing.value?.items.find((item) => item.rel === rel) ?? null;
}

function isDirty(): boolean {
  const item = itemFor(selected.value);
  return !!item && draft.value !== (item.text ?? "");
}

function pick(rel: string | null, next = new Set(rel ? [rel] : [])): void {
  if (busy.value || saving.value || bulkBusy.value) return;
  if (rel !== selected.value && isDirty() && !window.confirm("Discard the unsaved edit to this tag file?")) return;
  chosen.value = next;
  if (rel !== selected.value) {
    selected.value = rel;
    draft.value = itemFor(rel)?.text ?? "";
  }
}

let reading = 0;

/** Read the folder. *keepDraft* is for a read nobody asked to lose an edit to. */
export async function loadDataset(input_dir: string, keepDraft = false): Promise<void> {
  const id = ++reading;
  busy.value = true;
  try {
    const next = await api.taggerDataset({ input_dir });
    if (id !== reading) return;
    const same = listing.value?.input_dir === next.input_dir;
    const unsaved = same && keepDraft && isDirty() ? draft.value : null;
    bulkResult.value = null;
    if (!same) {
      limit.value = PAGE;
      tagLimit.value = TAG_PAGE;
      lastRemoved.value = null;
    }
    setListing(next);
    chosen.value = new Set(next.items.filter((item) => same && chosen.value.has(item.rel)).map((item) => item.rel));
    const kept = next.items.find((item) => same && item.rel === selected.value);
    if (!same) anchor.value = null;
    selected.value = kept ? kept.rel : null;
    draft.value = kept ? unsaved ?? kept.text ?? "" : "";
  } catch (error) {
    if (id === reading) reportError(error);
  } finally {
    if (id === reading) busy.value = false;
  }
}

function closeDataset(): void {
  reading++;
  busy.value = false;
  setListing(null);
  selected.value = null;
  chosen.value = new Set();
  anchor.value = null;
  draft.value = "";
  bulkResult.value = null;
}

/** Read the same folder again, after something else wrote to it. */
export async function reloadDataset(): Promise<void> {
  if (listing.value) await loadDataset(listing.value.input_dir);
}

async function saveDraft(applySelected = false): Promise<void> {
  const found = listing.value;
  const rel = selected.value;
  if (!found || !rel || busy.value || saving.value || bulkBusy.value) return;
  const delta = captionDelta(itemFor(rel)?.text ?? "", draft.value);
  const others = [...chosen.value].filter((entry) => entry !== rel);
  saving.value = true;
  let written = false;
  try {
    const out = await api.taggerDatasetText({
      input_dir: found.input_dir,
      rel,
      text: draft.value,
    });
    written = true;
    const items = withText(found.items, out.rel, out.text);
    setListing({
      ...found,
      items,
      with_txt: items.filter((item) => item.text !== null).length,
    });
    if (applySelected && others.length && (delta.add.length || delta.remove.length)) {
      await writeSelected(found, others, delta.add, delta.remove);
    }
    bulkResult.value = null;
    await reloadDataset();
    say("info", applySelected ? `Changes applied to ${others.length + 1} selected` : `${baseName(rel)} saved`);
  } catch (error) {
    reportError(error);
    if (written) await reloadDataset();
  } finally {
    saving.value = false;
  }
}

async function writeSelected(found: DatasetListing, rels: string[], add: string[], remove: string[]): Promise<void> {
  await api.imageOpsCaptions({ dir: found.input_dir, rels, add, remove });
}

async function selectedTags(add: string[], remove: string[]): Promise<void> {
  const found = listing.value;
  if (!found || busy.value || saving.value || bulkBusy.value || !chosen.value.size) return;
  if (isDirty() && !window.confirm("Discard the unsaved edit to this tag file?")) return;
  saving.value = true;
  try {
    await writeSelected(found, [...chosen.value], add, remove);
    await reloadDataset();
    say("info", `Tags applied to ${chosen.value.size} selected`);
  } catch (error) {
    reportError(error);
    await reloadDataset();
  } finally {
    saving.value = false;
  }
}

function setBulk(part: Partial<BulkDrafts>): void {
  bulk.value = { ...bulk.value, ...part };
  bulkResult.value = null;
}

/** The images an edit is aimed at: null for the whole folder. */
function scopeRels(visible: readonly DatasetItem[]): string[] | null {
  const filtered = query.value.trim() !== "" || show.value !== "all";
  return filtered ? visible.map((item) => item.rel) : null;
}

async function runBulk(visible: readonly DatasetItem[], write: boolean, dedupeAll = false): Promise<void> {
  const found = listing.value;
  if (!found || busy.value || saving.value || bulkBusy.value) return;
  const edit = buildEdit(dedupeAll ? { ...EMPTY_BULK, dedupe: true } : bulk.value);
  if (editIsEmpty(edit)) return;
  if (write && isDirty() && !window.confirm("Discard the unsaved edit to this tag file?")) return;
  const body = {
    input_dir: found.input_dir,
    edit,
    rels: dedupeAll ? null : scopeRels(visible),
  };
  bulkBusy.value = true;
  try {
    const dry = await api.taggerDatasetEdit({ ...body, dry_run: true });
    bulkResult.value = dry;
    if (!write || dry.changed === 0) return;
    if (!window.confirm(editConfirmation(dry, found.input_dir))) return;
    const done = await api.taggerDatasetEdit({ ...body, dry_run: false });
    bulkBusy.value = false;
    await loadDataset(found.input_dir);
    bulkResult.value = done;
    say("info", editSummary(done));
  } catch (error) {
    reportError(error);
  } finally {
    bulkBusy.value = false;
  }
}

// ---------------------------------------------------------------------------
// the folder and its grid
// ---------------------------------------------------------------------------
export function DatasetBlock({
  onLoaded,
  onTest,
}: {
  onLoaded: (next: DatasetListing | null) => void;
  /** Hand one picture to the Preview block, to try the settings on it. */
  onTest: (dataUrl: string, name: string) => void;
}) {
  loadedHook = onLoaded;
  const found = listing.value;
  const visible = found ? filterItems(found.items, query.value, show.value) : [];
  const drawn = visible.slice(0, limit.value);
  const dir = trainFolder.value?.input_dir ?? null;
  useEffect(() => {
    if (dir === null) closeDataset();
    else void loadDataset(dir, true);
  }, [dir, trainFolderRevision.value]);

  return (
    <div class="panel" onKeyDown={(event) => {
      if (event.key === "Escape" && !busy.value && !saving.value && !bulkBusy.value) {
        event.preventDefault(); event.stopPropagation();
        chosen.value = new Set(selected.value ? [selected.value] : []);
      }
    }}>
      <div class="panelhead">
        <strong>Dataset</strong>
        <span class="hint">
          {found
            ? `${found.count} images, ${found.with_txt} with a .txt`
            : dir ? "Reading the images." : "Your images show here once the train folder above is set."}
        </span>
      </div>

      {found ? (
        <>
          <div class="databar">
            <input
              type="search"
              aria-label="Filter the dataset"
              placeholder="Filter by tag or file name"
              spellcheck={false}
              value={query.value}
              onInput={(event) => {
                query.value = (event.currentTarget as HTMLInputElement).value;
                limit.value = PAGE;
                bulkResult.value = null;
              }}
            />
            <Select
              label="Show"
              value={show.value}
              options={[
                { id: "all", label: "All images" },
                { id: "tagged", label: "With a .txt" },
                { id: "untagged", label: "No .txt" },
              ]}
              onChange={(value) => {
                show.value = value as DatasetShow;
                limit.value = PAGE;
                bulkResult.value = null;
              }}
            />
            <span class="count mono">
              {visible.length === found.items.length
                ? found.items.length
                : `${visible.length} / ${found.items.length}`}
            </span>
          </div>

          {found.truncated ? (
            <div class="hint tagnote">
              Showing the first {found.items.length} of {found.count} images.
            </div>
          ) : null}

          {visible.length ? (
            <div class="datagrid dsedit-grid" tabIndex={0} role="group" aria-label="Dataset selection"
              onKeyDown={(event) => {
                if (busy.value || saving.value || bulkBusy.value) return;
                if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a") {
                  event.preventDefault();
                  const next = new Set(visible.map((item) => item.rel));
                  if (!next.has(selected.value ?? "") && visible[0]) pick(visible[0].rel, next);
                  else chosen.value = next;
                } else if (event.key === "Escape") {
                  event.preventDefault(); event.stopPropagation();
                  chosen.value = new Set(selected.value ? [selected.value] : []);
                }
              }}>
              {drawn.map((item) => (
                <button
                  key={item.rel}
                  type="button"
                  class="datatile"
                  disabled={busy.value || saving.value || bulkBusy.value}
                  aria-current={item.rel === selected.value}
                  aria-pressed={chosen.value.has(item.rel)}
                  data-untagged={item.text === null}
                  title={item.text === null ? `${item.rel} (no .txt)` : item.rel}
                  onClick={(event) => {
                    const next = selectRels(visible.map((entry) => entry.rel), chosen.value, item.rel, anchor.value,
                      event.ctrlKey || event.metaKey, event.shiftKey);
                    const view = next.has(item.rel) ? item.rel : next.has(selected.value ?? "") ? selected.value : [...next][0] ?? selected.value;
                    pick(view, next);
                    if (!event.shiftKey && chosen.value === next) anchor.value = item.rel;
                  }}
                >
                  <img
                    loading="lazy"
                    decoding="async"
                    src={datasetThumbUrl(found.input_dir, item.rel, item.mtime)}
                    alt={item.rel}
                  />
                  {item.text === null ? <span class="none">no .txt</span> : null}
                </button>
              ))}
              {visible.length > drawn.length ? (
                <button
                  type="button"
                  class="btn datamore"
                  onClick={() => {
                    limit.value += PAGE;
                  }}
                >
                  Show {Math.min(PAGE, visible.length - drawn.length)} more
                </button>
              ) : null}
            </div>
          ) : (
            <p class="empty">
              {found.items.length ? "Nothing matches that filter." : "No images in that folder."}
            </p>
          )}

          <div class="dsedit-count mono" aria-live="polite">{chosen.value.size} selected</div>
          <Editor found={found} visible={visible} onTest={onTest} />
        </>
      ) : null}
    </div>
  );
}

// ---------------------------------------------------------------------------
// one picture and its tag file
// ---------------------------------------------------------------------------
function Editor({
  found,
  visible,
  onTest,
}: {
  found: DatasetListing;
  visible: readonly DatasetItem[];
  onTest: (dataUrl: string, name: string) => void;
}) {
  const item = itemFor(selected.value);
  if (!item) {
    return found.items.length ? (
      <p class="empty">Pick an image to see and edit its tag file.</p>
    ) : null;
  }

  const url = datasetFileUrl(found.input_dir, item.rel, item.mtime);
  const dirty = draft.value !== (item.text ?? "");
  const count = chosen.value.size;
  const delta = captionDelta(item.text ?? "", draft.value);
  const add = commaTags(addTags.value), remove = commaTags(removeTags.value);
  const wouldChange = (adds: string[], removes: string[]) => found.items.some((entry) => {
    if (!chosen.value.has(entry.rel)) return false;
    const before = splitTags(entry.text), after = splitTags(editCaption(entry.text ?? "", adds, removes));
    return JSON.stringify(before) !== JSON.stringify(after);
  });
  const repeats = dedupeTags(splitTags(draft.value)).removed;
  const locked = busy.value || saving.value || bulkBusy.value;
  const at = visible.findIndex((entry) => entry.rel === item.rel);
  const step = (by: number) => {
    const next = visible[at + by];
    if (next) pick(next.rel);
  };
  const asDataUrl = async () => {
    const response = await fetch(url);
    if (!response.ok) throw new Error("that image could not be read");
    return fileToDataUrl(await response.blob());
  };

  return (
    <div class="dataedit">
      <a class="shot" href={url} target="_blank" rel="noreferrer" title="Open the full image">
        <img src={url} alt={item.rel} />
      </a>
      <div class="side">
        <div class="name mono" title={item.rel}>
          {item.rel}
        </div>
        <textarea
          class="mono"
          aria-label="Tag file"
          disabled={locked}
          spellcheck={false}
          placeholder={item.text === null ? "No .txt yet. Type tags and save to create it." : ""}
          value={draft.value}
          onInput={(event) => {
            draft.value = (event.currentTarget as HTMLTextAreaElement).value;
          }}
        />
        {count > 1 ? <div class="dsedit-bulk">
          <button type="button" class="btn" disabled={locked || !chosen.value.has(item.rel) || !(delta.add.length || delta.remove.length)}
            onClick={() => void saveDraft(true)}>Apply changes to {count} selected</button>
          <div class="dsedit-tagrow">
            <input aria-label="Add tags" placeholder="Add tags" value={addTags.value}
              onInput={(event) => { addTags.value = event.currentTarget.value; }} />
            <button type="button" class="btn" disabled={locked || !add.length || !wouldChange(add, [])}
              onClick={() => void selectedTags(add, [])}>Add tags to {count}</button>
          </div>
          <div class="dsedit-tagrow">
            <input aria-label="Remove tags" placeholder="Remove tags" value={removeTags.value}
              onInput={(event) => { removeTags.value = event.currentTarget.value; }} />
            <button type="button" class="btn" disabled={locked || !remove.length || !wouldChange([], remove)}
              onClick={() => void selectedTags([], remove)}>Remove tags from {count}</button>
          </div>
        </div> : null}
        <div class="outbar">
          <button
            type="button"
            class="btn"
            disabled={!dirty || locked}
            title="Write this text to the tag file"
            onClick={() => void saveDraft()}
          >
            {saving.value ? "Saving" : "Save"}
          </button>
          <button
            type="button"
            class="btn"
            disabled={!dirty || locked}
            title="Put back what the file says"
            onClick={() => {
              draft.value = item.text ?? "";
            }}
          >
            Revert
          </button>
          <button
            type="button"
            class="btn"
            disabled={repeats === 0 || locked}
            title={
              repeats === 0
                ? "No repeated tags here"
                : "Drop repeated tags, keeping the first of each. Save to keep it."
            }
            onClick={() => {
              const out = dedupeTags(splitTags(draft.value));
              if (!out.removed) return;
              draft.value = out.tags.join(", ");
              say("info", out.removed === 1 ? "1 duplicate removed" : `${out.removed} duplicates removed`);
            }}
          >
            Remove duplicates
          </button>
          <button
            type="button"
            class="btn"
            disabled={at <= 0 || locked}
            title="Previous image"
            onClick={() => step(-1)}
          >
            Prev
          </button>
          <button
            type="button"
            class="btn"
            disabled={at === -1 || at >= visible.length - 1 || locked}
            title="Next image"
            onClick={() => step(1)}
          >
            Next
          </button>
          <button
            type="button"
            class="btn"
            title="Put this image in the Preview block to try the tagger settings on it"
            onClick={() => {
              asDataUrl()
                .then((dataUrl) => onTest(dataUrl, baseName(item.rel)))
                .catch(reportError);
            }}
          >
            Try tagger
          </button>
          <SendButton
            payload={{
              image: async () => ({ dataUrl: await asDataUrl(), name: baseName(item.rel) }),
              source: "tagger",
            }}
            title="Send this image to another tab"
          />
          <span class="count mono">{splitTags(draft.value).length} tags</span>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// every tag in the folder
// ---------------------------------------------------------------------------
/** Run one write over the whole folder, then read the folder again. */
async function rewriteAll(work: (found: DatasetListing) => Promise<string>): Promise<void> {
  const found = listing.value;
  if (!found || busy.value || saving.value || bulkBusy.value) return;
  if (isDirty() && !window.confirm("Discard the unsaved edit to this tag file?")) return;
  bulkBusy.value = true;
  try {
    const note = await work(found);
    await loadDataset(found.input_dir);
    say("info", note);
  } catch (error) {
    reportError(error);
  } finally {
    bulkBusy.value = false;
  }
}

const filesText = (count: number) => (count === 1 ? "1 file" : `${count} files`);

const removeEverywhere = (tag: string) =>
  rewriteAll(async (found) => {
    const { changed, token } = await api.taggerRemoveTag({
      input_dir: found.input_dir,
      tag,
    });
    if (!changed) return `${tag} is no longer in any tag file`;
    lastRemoved.value = { tag, changed, token };
    return `${tag} removed from ${filesText(changed)}`;
  });

const undoRemove = () =>
  rewriteAll(async () => {
    const last = lastRemoved.value;
    if (!last) return "Nothing to undo";
    lastRemoved.value = null;
    const { restored, skipped } = await api.taggerUndoRemove(last.token);
    const note = `${last.tag} put back in ${filesText(restored)}`;
    return skipped ? `${note}. ${filesText(skipped)} changed since and left alone.` : note;
  });

export function AllTagsBlock() {
  const found = listing.value;
  if (!found) return null;

  const tags = allTags.value;
  const matching = listTags(tags, tagQuery.value, tagSort.value);
  const drawn = matching.slice(0, tagLimit.value);
  const locked = busy.value || saving.value || bulkBusy.value;
  const last = lastRemoved.value;

  return (
    <div class="panel">
      <div class="panelhead">
        <strong>All tags</strong>
        <span class="hint">Click a tag to remove it from the whole dataset.</span>
      </div>

      <div class="databar">
        <input
          type="search"
          aria-label="Search tags"
          placeholder="Search tags"
          spellcheck={false}
          value={tagQuery.value}
          onInput={(event) => {
            tagQuery.value = (event.currentTarget as HTMLInputElement).value;
            tagLimit.value = TAG_PAGE;
          }}
        />
        <Select
          label="Sort tags"
          value={tagSort.value}
          options={[
            { id: "most", label: "Most used" },
            { id: "least", label: "Least used" },
            { id: "az", label: "A to Z" },
            { id: "za", label: "Z to A" },
          ]}
          onChange={(value) => {
            tagSort.value = value as TagSort;
            tagLimit.value = TAG_PAGE;
          }}
        />
        <span class="count mono" title="Different tags in the dataset">
          {matching.length === tags.length ? tags.length : `${matching.length} / ${tags.length}`}
        </span>
      </div>

      {last ? (
        <button
          type="button"
          class="btn tagundo"
          disabled={locked}
          title="Put the last removed tag back. Files changed since are left alone."
          onClick={() => void undoRemove()}
        >
          Undo remove: {last.tag} ({filesText(last.changed)})
        </button>
      ) : null}

      {drawn.length ? (
        <div class="alltags mono">
          {drawn.map((item) => (
            <button
              key={item.key}
              type="button"
              class="alltag"
              disabled={locked}
              title={`Remove ${item.tag} from the whole dataset`}
              aria-label={`Remove ${item.tag}, used ${item.count} times`}
              onClick={(event) => {
                // The list closes up after a removal, so the second half of a
                // double click would land on the next tag.
                if (event.detail < 2) void removeEverywhere(item.tag);
              }}
            >
              <span class="name">{item.tag}</span>
              <span class="num">{item.count}</span>
              <Cross size={11} />
            </button>
          ))}
          {matching.length > drawn.length ? (
            <button
              type="button"
              class="btn datamore"
              onClick={() => {
                tagLimit.value += TAG_PAGE;
              }}
            >
              Show {Math.min(TAG_PAGE, matching.length - drawn.length)} more
            </button>
          ) : null}
        </div>
      ) : (
        <p class="empty">{tags.length ? "No tag matches that search." : "No tags in this dataset yet."}</p>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// one change, many files
// ---------------------------------------------------------------------------
export function BulkEditBlock() {
  const found = listing.value;
  if (!found) return null;

  const form = bulk.value;
  const visible = filterItems(found.items, query.value, show.value);
  const inScope = visible.filter((item) => item.text !== null).length;
  const empty = editIsEmpty(buildEdit(form));
  const result = bulkResult.value;
  const text = (key: "remove" | "replace" | "prepend" | "append", label: string, hint: string) => (
    <Field label={label}>
      <input
        type="text"
        aria-label={label}
        spellcheck={false}
        placeholder={hint}
        value={form[key]}
        onInput={(event) => setBulk({ [key]: (event.currentTarget as HTMLInputElement).value })}
      />
    </Field>
  );

  return (
    <div class="panel">
      <div class="panelhead">
        <strong>Bulk edit</strong>
        <span class="hint">
          {inScope === 1 ? "The 1 tag file" : `The ${inScope} tag files`} in the grid above.
        </span>
      </div>

      <div class="grid2">
        {text("remove", "Remove", "hat, scarf")}
        {text("replace", "Replace", "hat => cap, 1girl => woman")}
      </div>
      <div class="grid2">
        {text("prepend", "Prepend", "trigger word")}
        {text("append", "Append", "high quality")}
      </div>

      <div class="taginline bulkopts">
        <Check
          label="Match inside tags"
          checked={form.inside}
          onChange={(value) => setBulk({ inside: value })}
        />
        <Check
          label="Case sensitive"
          checked={form.caseSensitive}
          onChange={(value) => setBulk({ caseSensitive: value })}
        />
        <Check
          label="Remove duplicates"
          checked={form.dedupe}
          onChange={(value) => setBulk({ dedupe: value })}
        />
      </div>

      <div class="row tagrun">
        <button
          type="button"
          class="btn"
          disabled={empty || busy.value || saving.value || bulkBusy.value || inScope === 0}
          title="Count what would change. Writes nothing."
          onClick={() => void runBulk(visible, false)}
        >
          Check
        </button>
        <button
          type="button"
          class="btn"
          disabled={empty || busy.value || saving.value || bulkBusy.value || inScope === 0}
          title="Rewrite the tag files, after confirming"
          onClick={() => void runBulk(visible, true)}
        >
          {bulkBusy.value ? "Working" : "Apply"}
        </button>
        <button
          type="button"
          class="btn"
          disabled={busy.value || saving.value || bulkBusy.value || !found.items.some((item) => item.text !== null)}
          title="Count duplicates across the dataset, then confirm before writing"
          onClick={() => void runBulk(visible, true, true)}
        >
          Remove duplicates in all files
        </button>
      </div>

      {result ? (
        <div class="tagscan">
          <div>{editSummary(result)}</div>
          {result.samples.length ? (
            <ul class="bulksamples mono">
              {result.samples.map((sample) => (
                <li key={sample.rel}>
                  <span class="file">{sample.rel}</span>
                  <span class="was">{sample.before}</span>
                  <span class="now">{sample.after}</span>
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
