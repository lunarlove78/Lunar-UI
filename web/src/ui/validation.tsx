/** The run form stays narrow; the saved grid and its spatial cells own the rest. */
import { signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { api, ApiError, isMissing, type JobImage } from "../lib/api";
import { folderPickerAvailable, pickFolder } from "../lib/pickfolder";
import { batchDrafts, deleteSavedBatches, loadSavedBatches, saveBatches, type SavedBatchSet } from "../lib/savedbatches";
import { bytes } from "../lib/format";
import { diffMap, imagePixels, mapUrl, spreadMap, TURBO_RAMP, type Pixels } from "../lib/heatmap";
import { cellKey, keptCells, loraLabel, loraParts, middleTrim, neighbour, randomSeeds, removeBatch, selectCells, toggleCell, toggleColumn, zoomScroll, type BatchDraft, type ValidationCell, type ValidationResult } from "../lib/validation";
import { axesFor, axisById, joinValues, splitValues } from "../lib/xyz";
import { snapshotLayout, renderSnapshot, SEED_WIDTH, HEADER_HEIGHT, BATCH_HEIGHT } from "../lib/validationsnapshot";
import {
  fields, newValidationSession, loadNetworks, networks, outputs, percent, progress, runningTab,
  saveFlash, saveImages, saveSetting, setField, setValidation, settingValue, flashLabel, reportError,
  urlToDataUrl, validationResults, validationState, validationSession, setValidationSession, validationMode, validationDrafts, validationBusy, validationPostError, xyzCell, xyzContext,
} from "../lib/store";
import { Check, Field, IconButton, NumberBox, Select, Segmented } from "./controls";
import { Cross, Folder } from "./icons";
import { PromptActions, SaveNamePopover } from "./savedprompts";
import { useDismiss } from "./dismiss";
import { Compare } from "./compare";
import { FullView } from "./fullview";
import { SendButton } from "./sendmenu";
import type { SendPayload } from "../lib/send";

type ScannedLora = { name: string; path: string; size: number; mtime: number };
const scanned = signal<ScannedLora[]>([]);
let folderEdited = false;

/** Match the Script editor's growing comma-list box and numeric grammar. */
function AxisText({ label, kind, value, onChange }: { label: string; kind: string; value: string; onChange: (value: string) => void }) {
  const box = useRef<HTMLTextAreaElement>(null);
  const fit = () => {
    if (!box.current) return;
    box.current.style.height = "auto";
    box.current.style.height = `${box.current.scrollHeight + 2}px`;
  };
  useEffect(fit, [value]);
  return <textarea ref={box} class="axistext" rows={1} aria-label={`${label} values`} value={value}
    placeholder={kind === "int" ? "10, 20, 30-50 (+5)" : kind === "float" ? "1-3 [5]" : kind === "enum" ? "one, another" : "search, first, second"}
    onKeyDown={(event) => { if (event.key === "Enter" && !event.ctrlKey && !event.metaKey) event.preventDefault(); }}
    onInput={(event) => { onChange(event.currentTarget.value); fit(); }} />;
}

/** A list axis has the same comma grammar, plus catalogue selection and fill. */
function YAxis() {
  const state = validationState.value;
  const definition = axisById(state.y.type);
  const catalogue = definition?.source ? xyzContext.value.enums[definition.source] ?? [] : [];
  const [filter, setFilter] = useState("");
  const chosen = splitValues(state.y.values);
  const offered = catalogue.filter((item) => item.label.toLowerCase().includes(filter.toLowerCase()));
  const write = (values: string[]) => setValidation({ y: { ...state.y, values: joinValues(values) } });
  return <>
    <Field label="Y axis">
      <Select label="Y axis" value={state.y.type} options={axesFor("txt2img").map((axis) => ({ id: axis.id, label: axis.label }))}
        onChange={(type) => setValidation({ y: { type, values: "" } })} />
    </Field>
    {state.y.type === "seed" ? <>
      <div class="grid2">
        <Field label="Random seeds"><NumberBox label="Random seeds" value={state.seedCount} min={1} max={64} step={1}
          onChange={(seedCount) => setValidation({ seedCount, seeds: [] })} /></Field>
        <div class="validation-tools">
          <button type="button" class="btn" onClick={() => setValidation({ seeds: randomSeeds(state.seedCount) })}>Reroll</button>
          <Check label="Keep seeds" checked={state.keepSeeds} onChange={(keepSeeds) => setValidation({ keepSeeds })} />
        </div>
      </div>
      {state.seeds.length ? <p class="hint validation-seeds">{joinValues(state.seeds.map(String))}{!state.keepSeeds ? ". New seeds on Generate." : ""}</p> : null}
    </> : definition?.kind === "enum" && catalogue.length ? <details class="validation-enum">
      <summary>{chosen.length ? joinValues(chosen) : `Pick ${definition.label} values`}</summary>
      <div class="validation-tools"><input type="search" aria-label="Filter Y axis values" placeholder="Filter" value={filter} onInput={(event) => setFilter(event.currentTarget.value)} />
        <button type="button" class="btn" onClick={() => write([...new Set([...chosen, ...offered.map((item) => item.label)])])}>All</button>
        <button type="button" class="btn" onClick={() => write([])}>None</button></div>
      <div class="validation-list">{offered.map((item) => <Check key={item.id} label={item.label} checked={chosen.includes(item.label)}
        onChange={(on) => write(on ? [...chosen, item.label] : chosen.filter((value) => value !== item.label))} />)}</div>
    </details> : definition?.kind !== "none" ? <Field label={`${definition?.label ?? "Y axis"} values`}>
      <AxisText label={definition?.label ?? "Y axis"} kind={definition?.kind ?? "text"} value={state.y.values}
        onChange={(values) => setValidation({ y: { ...state.y, values } })} />
    </Field> : null}
  </>;
}

/** Drafts are independent of finished blocks and share the tab's negative prompt. */
function BatchSetMenu({ toggle, onClose }: { toggle: HTMLElement | null; onClose: () => void }) {
  const [sets, setSets] = useState<SavedBatchSet[]>([]);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const box = useRef<HTMLDivElement>(null);
  useDismiss(box, toggle, onClose);
  useEffect(() => {
    let active = true;
    void loadSavedBatches().then((answer) => { if (active) setSets(answer.sets); })
      .catch((cause) => { if (active) setError(String(cause)); })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, []);
  const remove = async (name: string) => {
    setBusy(true); setError("");
    try { setSets((await deleteSavedBatches(name)).sets); }
    catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setBusy(false); }
  };
  return <div class="pmenu batch-set-menu" role="dialog" aria-label="Load batches" ref={box}>
    <div class="pmhead"><span>Saved batches</span></div>
    <ul class="pmlist">{sets.map((item) => <li key={item.name}>
      <button type="button" class="pmname prompt-pick" disabled={busy} title={`${item.rows.length} batches, ${item.saved_at}`}
        onClick={() => { validationDrafts.value = batchDrafts(item.rows); onClose(); }}>{item.name}</button>
      <IconButton label={`Delete ${item.name}`} disabled={busy} onClick={() => void remove(item.name)}><Cross size={13} /></IconButton>
    </li>)}</ul>
    {busy ? <p class="pmempty">Loading...</p> : !sets.length ? <p class="pmempty">No saved batches.</p> : null}
    {error ? <p class="axisbad" role="alert">{error}</p> : null}
  </div>;
}

function BatchSetButtons() {
  const [open, setOpen] = useState<"load" | "save" | null>(null);
  const wrapper = useRef<HTMLSpanElement>(null);
  const close = () => setOpen(null);
  return <span class="subpopwrap batch-set-buttons" ref={wrapper}>
    <button type="button" class="btn" disabled={!validationDrafts.value.length} onClick={() => setOpen(open === "save" ? null : "save")}>Save batches</button>
    <button type="button" class="btn" onClick={() => setOpen(open === "load" ? null : "load")}>Load batches</button>
    {open === "save" ? <SaveNamePopover title="Save batches" toggle={wrapper.current} onClose={close}
      onSave={async (name) => { await saveBatches(name, validationDrafts.value); }} /> : null}
    {open === "load" ? <BatchSetMenu toggle={wrapper.current} onClose={close} /> : null}
  </span>;
}

function BatchEditor() {
  const drafts = validationDrafts.value;
  const state = validationState.value;
  const add = (source?: BatchDraft) => {
    const row = source ? { ...source, id: crypto.randomUUID(), seeds: [...source.seeds] } : {
      id: crypto.randomUUID(), prompt: fields.value.prompt, weight: state.weight,
      seedCount: state.seedCount, keepSeeds: state.keepSeeds, seeds: [...state.seeds],
    };
    validationDrafts.value = [...validationDrafts.value, row];
  };
  useEffect(() => { if (!validationDrafts.value.length) add(); }, []);
  const update = (id: string, patch: Partial<BatchDraft>) => {
    validationDrafts.value = validationDrafts.value.map((row) => row.id === id ? { ...row, ...patch } : row);
  };
  return <fieldset class="validation-drafts" disabled={validationBusy.value}>
    {drafts.map((row, i) => <div class="validation-draft" key={row.id}>
      <div class="batch-prompt-row">
        <Field label={`Batch ${i + 1} prompt`}><textarea rows={2} aria-label={`Batch ${i + 1} prompt`} value={row.prompt}
          onInput={(event) => update(row.id, { prompt: event.currentTarget.value })} /></Field>
        <PromptActions text={row.prompt} onPick={(prompt) => update(row.id, { prompt })} />
      </div>
      <div class="grid2">
        <Field label="LoRA weight"><NumberBox label={`Batch ${i + 1} LoRA weight`} value={row.weight} min={-5} max={5} step={0.05} onChange={(weight) => update(row.id, { weight })} /></Field>
        <Field label="Random seeds"><NumberBox label={`Batch ${i + 1} random seeds`} value={row.seedCount} min={1} max={64} step={1} onChange={(seedCount) => update(row.id, { seedCount, seeds: [] })} /></Field>
      </div>
      <div class="validation-tools">
        <Check label="Keep seeds" checked={row.keepSeeds} onChange={(keepSeeds) => update(row.id, { keepSeeds })} />
        <button type="button" class="btn" onClick={() => add(row)}>Duplicate</button>
        <button type="button" class="btn" onClick={() => { validationDrafts.value = validationDrafts.value.filter((draft) => draft.id !== row.id); }}>Remove</button>
      </div>
      {row.seeds.length ? <p class="hint validation-seeds">{joinValues(row.seeds.map(String))}</p> : null}
    </div>)}
    <div class="validation-tools">
      <button type="button" class="btn" onClick={() => add()}>Add batch</button>
      <BatchSetButtons />
    </div>
  </fieldset>;
}

export function ValidationPanel() {
  const state = validationState.value;
  const locked = validationSession.value.batches.length > 0;
  const defaults = settingValue("validation.lora_folder");
  const [filter, setFilter] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [canBrowse, setCanBrowse] = useState(false);
  const [browsing, setBrowsing] = useState(false);
  const scanId = useRef(0);
  useEffect(() => {
    let active = true;
    void folderPickerAvailable().then((available) => { if (active) setCanBrowse(available); });
    return () => { active = false; };
  }, []);
  useEffect(() => {
    if (!folderEdited && typeof defaults === "string") setValidation({ folder: defaults });
  }, [defaults]);
  useEffect(() => { if (networks.value.lora === null) void loadNetworks("lora"); }, []);
  const changeFolder = (folder: string) => {
    folderEdited = true; scanId.current += 1; setBusy(false); setError(""); scanned.value = [];
    setValidation({ folder, folderLoras: [] });
  };
  const browse = async () => {
    if (browsing) return;
    setBrowsing(true); setError("");
    try {
      const folder = await pickFolder(validationState.value.folder);
      if (folder !== null && !validationSession.value.batches.length) changeFolder(folder);
    } catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setBrowsing(false); }
  };
  const scan = async () => {
    const id = ++scanId.current;
    const folder = state.folder;
    setBusy(true); setError("");
    try {
      const result = await api.validationLoras(folder);
      if (id !== scanId.current || validationSession.value.batches.length) return;
      folderEdited = true;
      scanned.value = result.loras;
      setValidation({ folder: result.folder, folderLoras: validationState.value.folderLoras.filter((path) => result.loras.some((item) => item.path === path)) });
    } catch (error) {
      if (id === scanId.current) setError(error instanceof ApiError && error.status === 403 ? "Folder scan only works on this PC" : error instanceof Error ? error.message : "Could not scan folder");
    } finally { if (id === scanId.current) setBusy(false); }
  };
  const shown = scanned.value.filter((item) => item.name.toLowerCase().includes(filter.toLowerCase()));
  return <section class="panel validation-run" aria-label="Validation run" data-locked={locked}>
    <Segmented<"batch" | "all"> label="Run mode" value={validationMode.value} options={[{ value: "all", label: "All in one" }, { value: "batch", label: "Per batch" }]}
      onChange={(mode) => { validationMode.value = mode; }} />
    {validationMode.value === "all" ? <BatchEditor /> : null}
    {validationPostError.value ? <p class="validation-run-error" role="alert" title={validationPostError.value}>{validationPostError.value}</p> : null}
    {locked ? <div class="validation-tools"><span class="hint">LoRA selection is locked for this session.</span>
      <button type="button" class="btn" disabled={validationBusy.value} onClick={() => {
        if (window.confirm("Clear all validation batches and crossed marks?")) newValidationSession();
      }}>New session</button></div> : null}
    <div class="grid2">
      <Field label="LoRA weight"><NumberBox label="LoRA weight" value={state.weight} min={-5} max={5} step={0.05} onChange={(weight) => setValidation({ weight })} /></Field>
      <Field label="Preload"><Select label="Preload" value={state.preload} options={[{ id: "off", label: "Off" }, { id: "ram", label: "RAM" }, { id: "vram", label: "VRAM" }]}
        onChange={(value) => setValidation({ preload: value as typeof state.preload })} /></Field>
    </div>
    <fieldset class="validation-pickers" disabled={locked}>
    <Check label="Baseline (no LoRA)" checked={state.baseline} onChange={(baseline) => setValidation({ baseline })} />
    {locked ? <p class="hint validation-seeds">{validationSession.value.loras.map(loraLabel).join(", ")}</p> : null}
    <Field label={`LoRAs from cards (${fields.value.loras.length})`}>
      {fields.value.loras.length ? <div class="validation-list">{fields.value.loras.map((item) => <Check key={item.name} label={item.stem} checked={true}
        onChange={() => setField("loras", fields.value.loras.filter((lora) => lora.name !== item.name))} />)}</div> : <p class="hint">Pick LoRAs from the LoRA cards above.</p>}
    </Field>
    <Field label="LoRA folder">
      <div class="folder-row">
        <input aria-label="LoRA folder" value={state.folder} disabled={browsing}
          onInput={(event) => changeFolder(event.currentTarget.value)} />
        {canBrowse ? <IconButton label="Browse" disabled={browsing || locked} onClick={() => void browse()}><Folder /></IconButton> : null}
      </div>
    </Field>
    <div class="validation-tools">
      <button type="button" class="btn" disabled={busy || !state.folder.trim()} onClick={() => void scan()}>{busy ? "Scanning..." : "Scan"}</button>
      <button type="button" class="btn" disabled={saving} onClick={() => {
        setSaving(true); void saveSetting("validation.lora_folder", state.folder).finally(() => setSaving(false));
      }}>Set as default</button>
      <span class="hint">{state.folderLoras.length} selected</span>
    </div>
    {error ? <p class="axisbad" role="alert">{error}</p> : null}
    {scanned.value.length ? <>
      <div class="validation-tools">
        <input type="search" aria-label="Filter folder LoRAs" placeholder="Filter names" value={filter} onInput={(event) => setFilter(event.currentTarget.value)} />
        <button type="button" class="btn" onClick={() => setValidation({ folderLoras: [...new Set([...state.folderLoras, ...shown.map((item) => item.path)])] })}>All</button>
        <button type="button" class="btn" onClick={() => setValidation({ folderLoras: [] })}>None</button>
      </div>
      <div class="validation-list validation-files">{shown.map((item) => <div key={item.path} class="validation-file">
        <Check label={item.name} checked={state.folderLoras.includes(item.path)} onChange={(on) => setValidation({ folderLoras: on ? [...state.folderLoras, item.path] : state.folderLoras.filter((path) => path !== item.path) })} />
        <span class="hint" title={new Date(item.mtime * 1000).toLocaleString()}>{bytes(item.size)} · {new Date(item.mtime * 1000).toLocaleDateString()}</span>
      </div>)}</div>
      {!shown.length ? <p class="hint">No matching LoRAs.</p> : null}
    </> : null}
    </fieldset>
    <YAxis />
  </section>;
}

function sendPayload(cell: ValidationCell): SendPayload {
  return {
    source: "other", infotext: cell.infotext || undefined,
    image: async () => ({ dataUrl: await urlToDataUrl(cell.image.url), name: cell.image.name, relative: cell.image.relative }),
    params: cell.infotext ? async () => { const read = await api.parseInfotext(cell.infotext); return read.ok ? read.params : undefined; } : undefined,
  };
}

function ValidationViewer({ result, index, onIndex, onClose }: { result: ValidationResult; index: number; onIndex: (index: number) => void; onClose: () => void }) {
  const cell = result.cells[index];
  const batch = validationSession.value.batches.find((batch) => batch.id === cell.batchId);
  const lora = validationSession.value.loras[cell.position.x] ?? result.columns[cell.position.x];
  const file = fields.value.loras.find((item) => item.stem === lora)?.name
    ?? networks.value.lora?.find((item) => item.stem === lora)?.name ?? lora;
  const filename = lora === "None" ? "Baseline" : file.replace(/\\/g, "/").split("/").pop();
  const held = useRef({ index, result, onIndex, onClose });
  held.current = { index, result, onIndex, onClose };
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    document.querySelector<HTMLButtonElement>(".lightbox .lbclose")?.focus();
    const key = (event: KeyboardEvent) => {
      const current = held.current;
      if (event.key.startsWith("Arrow")) {
        event.preventDefault(); event.stopImmediatePropagation();
        current.onIndex(neighbour(current.result.cells, current.index, event.key));
      } else if (event.key === "Escape") {
        event.preventDefault(); event.stopImmediatePropagation(); current.onClose();
      }
    };
    window.addEventListener("keydown", key, true);
    return () => { window.removeEventListener("keydown", key, true); previous?.focus(); };
  }, []);
  return <FullView src={cell.image.url} name={cell.image.name} resetKey={cell.image.url} onClose={onClose}
    caption={`${filename} · ${batch?.rowLabel ?? result.rowLabel}: ${result.rows[cell.position.y]} · ${cell.image.name}`}
    bar={<div class="imgedit-tools"><button type="button" class="btn" onClick={() => void saveImages("validation:one", [cell.image])}>Save</button><SendButton payload={sendPayload(cell)} /></div>} />;
}

type HeatMode = "off" | "spread" | "cell";
function useHeatMaps(result: ValidationResult | null, mode: HeatMode) {
  const [maps, setMaps] = useState<Record<string, string>>({});
  const [status, setStatus] = useState("");
  // The session is rebuilt on every cross-out or status change; only a change
  // to the images or where they sit is worth recomputing every map for.
  const latest = useRef(result);
  latest.current = result;
  const signature = result ? JSON.stringify([result.rows.length,
    result.cells.map((cell) => [cell.image.url, cell.position.x, cell.position.y, cell.position.z])]) : "";
  useEffect(() => {
    let cancelled = false;
    const result = latest.current;
    setMaps({}); setStatus("");
    if (!result || mode === "off" || !result.cells.length) return;
    setStatus("Computing heat map...");
    void (async () => {
      try {
        // Bound the working set as well as each image for large validation grids.
        const first = await imagePixels(result.cells[0].image.url);
        const ratio = Math.min(1, Math.sqrt(12_000_000 / (result.cells.length * first.width * first.height)));
        const size = { width: Math.max(1, Math.round(first.width * ratio)), height: Math.max(1, Math.round(first.height * ratio)) };
        const pixels: Pixels[] = [];
        for (const cell of result.cells) {
          if (cancelled) return;
          pixels.push(await imagePixels(cell.image.url, size));
        }
        const ramp = TURBO_RAMP;
        const urls: Record<string, string> = {};
        if (mode === "spread") {
          const rows = result.rows.map((_, y) => result.cells.flatMap((cell, i) => cell.position.y === y ? [pixels[i]] : [])).filter((row) => row.length);
          urls.spread = mapUrl(spreadMap(rows), ramp);
        } else {
          for (let i = 0; i < result.cells.length; i += 1) {
            const cell = result.cells[i];
            const baseline = result.cells.findIndex((candidate) => candidate.position.x === 0 && candidate.position.y === cell.position.y && candidate.position.z === cell.position.z);
            if (baseline >= 0) urls[cell.image.url] = mapUrl(diffMap(pixels[i], pixels[baseline]), ramp);
          }
        }
        if (!cancelled) { setMaps(urls); setStatus(""); }
      } catch (error) { if (!cancelled) setStatus(error instanceof Error ? error.message : "Could not compute heat map"); }
    })();
    return () => { cancelled = true; };
  }, [signature, mode]);
  return { maps, status };
}

const cellId = (cell: Pick<ValidationCell, "batchId" | "key">): string => `${cell.batchId}:${cell.key}`;

/** Measure two wrapped lines before trimming so the epoch never falls below a clamp. */
function LoraHeading({ lora, width }: { lora: string; width: number }) {
  const box = useRef<HTMLSpanElement>(null);
  const label = loraLabel(lora);
  const [text, setText] = useState(label);
  useLayoutEffect(() => {
    let cancelled = false;
    const measure = () => {
      const el = box.current;
      if (!el || cancelled) return;
      const style = getComputedStyle(el), context = document.createElement("canvas").getContext("2d");
      if (!context) return;
      const available = el.clientWidth;
      const fits = (text: string) => {
        const epoch = loraParts(text).epoch;
        let lines = 1, used = 0;
        for (let i = 0; i < text.length; i += 1) {
          context.font = `${epoch && i >= text.length - epoch.length ? "700" : style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
          const advance = context.measureText(text[i]).width + (parseFloat(style.letterSpacing) || 0);
          if (used + advance > available) { lines += 1; used = 0; }
          if (lines > 2) return false;
          used += advance;
        }
        return true;
      };
      let max = label.length;
      const minimum = Math.min(label.length, (loraParts(lora).epoch?.length ?? 1) + 2);
      while (max > minimum && !fits(middleTrim(label, max))) max -= 1;
      setText(middleTrim(label, max));
    };
    measure();
    void document.fonts.ready.then(measure);
    return () => { cancelled = true; };
  }, [lora, width]);
  const parts = loraParts(text);
  return <span ref={box}>{parts.name}{parts.epoch ? <strong>{parts.epoch}</strong> : null}</span>;
}

export function ValidationResults() {
  const session = validationSession.value;
  const result = validationResults.value;
  const [selectedKeys, setSelectedKeys] = useState<string[]>([]);
  const anchor = useRef("");
  const [viewedKey, setViewedKey] = useState<string | null>(null);
  const [grid, setGrid] = useState<JobImage | null>(null);
  const [comparing, setComparing] = useState(false);
  const [heat, setHeat] = useState<HeatMode>("off");
  const [overlay, setOverlay] = useState(0.7);
  const viewport = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(1);
  const [sizes, setSizes] = useState<Record<string, { width: number; height: number }>>({});
  const [snapshotBusy, setSnapshotBusy] = useState(false);
  const snapshotRunning = useRef(false);
  const selected = result?.cells.flatMap((cell, i) => selectedKeys.includes(cellId(cell)) ? [i] : []) ?? [];
  const chosen = result ? selected.map((i) => result.cells[i]) : [];
  const heatResult = useMemo(() => result && heat === "spread" && selectedKeys.length
    ? { ...result, cells: result.cells.filter((cell) => selectedKeys.includes(cellId(cell))) } : result, [result, heat, selectedKeys]);
  const { maps, status } = useHeatMaps(heatResult, heat === "cell" && !result?.baseline ? "off" : heat);
  const mine = runningTab.value === "validation";
  const cellProgress = xyzCell.value;
  const live = outputs.value.validation.preview;
  const fullWidth = Math.max(1, ...session.batches.map((batch) => sizes[batch.id]?.width ?? fields.value.width));
  const cellWidth = fullWidth * zoom;
  const zoomState = useRef({ zoom });
  zoomState.current = { zoom };
  const pendingScroll = useRef<{ left: number; top: number } | null>(null);
  const pan = useRef<{ x: number; y: number; left: number; top: number } | null>(null);
  const [panning, setPanning] = useState(false);

  const zoomTo = (value: number, x?: number, y?: number) => {
    const el = viewport.current;
    if (!el) return;
    const current = zoomState.current;
    const next = Math.max(0.05, Math.min(1, value));
    if (next === current.zoom) return;
    const px = x ?? el.clientWidth / 2, py = y ?? el.clientHeight / 2;
    const headers = [...el.querySelectorAll<HTMLElement>(".validation-batch-head")].filter((head) => head.offsetTop <= el.scrollTop + py).length;
    const fixedY = HEADER_HEIGHT + headers * BATCH_HEIGHT;
    const ratio = next / current.zoom;
    pendingScroll.current = { left: zoomScroll(el.scrollLeft, px, SEED_WIDTH, ratio),
      top: zoomScroll(el.scrollTop, py, fixedY, ratio) };
    zoomState.current = { ...current, zoom: next };
    setZoom(next);
  };
  const zoomAction = useRef(zoomTo);
  zoomAction.current = zoomTo;
  useLayoutEffect(() => {
    const el = viewport.current, scroll = pendingScroll.current;
    if (el && scroll) { el.scrollLeft = scroll.left; el.scrollTop = scroll.top; pendingScroll.current = null; }
  }, [zoom]);
  // Fit four columns once on showing a session. Later resizes never change zoom.
  useLayoutEffect(() => {
    const el = viewport.current;
    if (!el) return;
    setZoom(Math.max(0.05, Math.min(1, (el.clientWidth - SEED_WIDTH) / (4 * fullWidth))));
    el.scrollLeft = 0; el.scrollTop = 0;
  }, [!!result]);
  useEffect(() => {
    const el = viewport.current;
    if (!el) return;
    const wheel = (event: WheelEvent) => {
      if (event.ctrlKey) {
        event.preventDefault();
        const rect = el.getBoundingClientRect();
        zoomAction.current(zoomState.current.zoom * Math.exp(-event.deltaY * 0.002), event.clientX - rect.left - el.clientLeft, event.clientY - rect.top - el.clientTop);
      } else if (event.shiftKey) {
        event.preventDefault(); el.scrollLeft += event.deltaY || event.deltaX;
      }
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, [!!result]);
  useEffect(() => {
    if (session.batches.length) return;
    setSelectedKeys([]); anchor.current = ""; setViewedKey(null); setGrid(null); setComparing(false); setZoom(1); setSizes({});
  }, [session.batches.length === 0]);
  useEffect(() => {
    const keys = new Set(result?.cells.map(cellId));
    setSelectedKeys((held) => held.every((key) => keys.has(key)) ? held : held.filter((key) => keys.has(key)));
    if (!keys.has(anchor.current)) anchor.current = "";
    if (viewedKey && !keys.has(viewedKey)) setViewedKey(null);
  }, [result]);
  useEffect(() => {
    if (!grid) return;
    const key = (event: KeyboardEvent) => { if (event.key === "Escape") { event.preventDefault(); setGrid(null); } };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [grid]);
  const order = result ? result.cells.map((_, i) => i) : [];
  const indices = new Map(result?.cells.map((cell, i) => [cellId(cell), i]));
  const viewed = viewedKey ? indices.get(viewedKey) : undefined;
  const flash = saveFlash.value;
  const label = (key: string, own: string) => flash?.key === key ? flash.text : own;
  const saveSnapshot = async () => {
    if (snapshotRunning.current || !result?.cells.length) return;
    snapshotRunning.current = true; setSnapshotBusy(true);
    try {
      const layout = snapshotLayout(session, sizes, { width: fields.value.width, height: fields.value.height });
      const dataUrl = await renderSnapshot(layout);
      const saved = await api.saveUpload(dataUrl, `Validation snapshot: ${session.loras.length} LoRAs, ${session.batches.length} batches`, "validation", true);
      if (isMissing(saved)) throw new Error("This build cannot save validation snapshots");
      flashLabel("validation:snapshot", "Saved");
    } catch (error) { reportError(error); }
    finally { snapshotRunning.current = false; setSnapshotBusy(false); }
  };
  const baseline = result?.cells.find((cell) => cell.position.x === 0) ?? result?.cells[0];
  return <section class="validation-results" aria-label="Validation results" style={{ "--validation-overlay": overlay }}>
    {mine ? <div class="validation-progress" role="status">
      <span>{cellProgress ? `Cell ${cellProgress.cell} / ${cellProgress.cells}, ` : ""}step {progress.value.step} / {progress.value.steps}, {progress.value.itS.toFixed(2)} it/s</span>
      <div role="progressbar" aria-label="Validation progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(percent.value)}><span style={{ width: `${percent.value}%` }} /></div>
    </div> : null}
    {mine && live ? <img class="validation-live" src={live} alt="Validation live preview" /> : null}
    {result ? <>
      <div class="validation-tools">
        <button type="button" class="btn" disabled={!chosen.length} onClick={() => void saveImages("validation:selected", chosen.map((cell) => cell.image))}>{label("validation:selected", "Save selected")}</button>
        <button type="button" class="btn" disabled={!result.cells.length} onClick={() => void saveImages("validation:all", [...result.grids, ...result.cells.map((cell) => cell.image)])}>{label("validation:all", "Save all")}</button>
        <button type="button" class="btn" disabled={!result.cells.length || snapshotBusy} onClick={() => void saveSnapshot()}>{snapshotBusy ? "Saving..." : label("validation:snapshot", "Save snapshot")}</button>
        {chosen.length === 1 ? <SendButton payload={sendPayload(chosen[0])} /> : <button type="button" class="btn" title="Select one cell to send" disabled>Send</button>}
        <button type="button" class="btn" disabled={chosen.length !== 2} onClick={() => setComparing(true)}>Compare</button>
        <button type="button" class="btn" onClick={() => setSelectedKeys(keptCells(session).map(cellId))}>Select kept</button>
        <span class="hint">{selected.length} selected, Ctrl: toggle, Shift: range, double-click: view</span>
        <label class="validation-heat">Heat map <select aria-label="Heat map" value={heat} onChange={(event) => setHeat(event.currentTarget.value as HeatMode)}>
          <option value="off">Off</option><option value="spread">Spread</option><option value="cell" disabled={!result.baseline}>Per cell</option>
        </select></label>
        {heat !== "off" ? <label class="validation-overlay-control">Overlay <input type="range" aria-label="Overlay" min={0} max={1} step={0.05} value={overlay}
          onInput={(event) => setOverlay(Number(event.currentTarget.value))} /></label> : null}
      </div>
      <div class="validation-tools" aria-label="Grid zoom">
        <button type="button" class="btn" aria-label="Zoom out" onClick={() => zoomTo(zoomState.current.zoom / 1.25)}>-</button>
        <span class="hint">{Math.round(zoom * 100)}%</span>
        <button type="button" class="btn" aria-label="Zoom in" onClick={() => zoomTo(zoomState.current.zoom * 1.25)}>+</button>
        <button type="button" class="btn" onClick={() => zoomTo(1)}>100%</button>
        <button type="button" class="btn" onClick={() => {
          if (viewport.current) zoomTo((viewport.current.clientWidth - SEED_WIDTH) / (session.loras.length * fullWidth));
        }}>Fit width</button>
        <span class="hint">Ctrl+wheel: zoom, Shift+wheel: sideways, middle drag: pan</span>
        {result.grids.length ? <button type="button" class="btn" onClick={() => setGrid(result.grids[result.grids.length - 1])}>Saved grid</button> : null}
      </div>
      {result.preloadNote ? <p class="hint" role="status">{result.preloadNote}</p> : null}
      {status ? <p class="hint" role="status">{status}</p> : null}
      {heat === "spread" && maps.spread && baseline ? <figure class="validation-spread"><div class="validation-overlay"><img src={baseline.image.url} alt="Reference cell" /><img class="heat-overlay" src={maps.spread} alt="Mean luminance spread across LoRAs" /></div><figcaption class="hint">Spread across selected cells, or all LoRA columns when none are selected</figcaption></figure> : null}
      <div ref={viewport} class="validation-cell-scroll" data-panning={panning} onAuxClick={(event) => { if (event.button === 1) event.preventDefault(); }}
        onPointerDown={(event) => {
          if (event.button !== 1) return;
          event.preventDefault();
          const el = event.currentTarget;
          pan.current = { x: event.clientX, y: event.clientY, left: el.scrollLeft, top: el.scrollTop };
          el.setPointerCapture(event.pointerId); setPanning(true);
        }} onPointerMove={(event) => {
          if (!pan.current) return;
          event.currentTarget.scrollLeft = pan.current.left - (event.clientX - pan.current.x);
          event.currentTarget.scrollTop = pan.current.top - (event.clientY - pan.current.y);
        }} onPointerUp={(event) => {
          if (!pan.current) return;
          pan.current = null; setPanning(false);
          event.currentTarget.releasePointerCapture(event.pointerId);
        }} onLostPointerCapture={() => { pan.current = null; setPanning(false); }}>
        <div class="validation-cells" style={{ gridTemplateColumns: `${SEED_WIDTH}px repeat(${session.loras.length}, ${cellWidth}px)`,
          gridTemplateRows: `${HEADER_HEIGHT}px`, width: `${SEED_WIDTH + cellWidth * session.loras.length}px` }}>
          <span class="validation-axis validation-corner">Seed / Y</span>
          {session.loras.map((lora) => <div class="validation-axis validation-column" data-crossed={session.crossedLoras.includes(lora)} key={lora} title={lora}>
            <LoraHeading lora={lora} width={cellWidth} /><IconButton label={`${session.crossedLoras.includes(lora) ? "Restore" : "Cross out"} column ${loraLabel(lora)}`}
              pressed={session.crossedLoras.includes(lora)} onClick={() => setValidationSession(toggleColumn(validationSession.value, lora))}><Cross /></IconButton>
          </div>)}
          {session.batches.map((batch, b) => <div class="validation-batch" key={batch.id} style={{
            // Columns line up with the header in every batch; only row height follows the batch's aspect.
            gridTemplateColumns: `${SEED_WIDTH}px repeat(${session.loras.length}, ${cellWidth}px)`,
            gridTemplateRows: `${BATCH_HEIGHT}px repeat(${batch.seeds.length}, ${cellWidth * (sizes[batch.id]?.height ?? fields.value.height) / (sizes[batch.id]?.width ?? fields.value.width)}px)`,
          }}>
            <div class="validation-batch-head" title={`${batch.prompt}${batch.error ? `: ${batch.error}` : ""}`}>
              <div class="validation-batch-line">
                <span>Batch {b + 1}:</span><span class="validation-batch-prompt">{batch.prompt || "(empty prompt)"}</span>
                <span>weight {batch.weight}, {batch.status}</span>
                {batch.error ? <span class="validation-batch-error" title={batch.error}>{batch.error}</span> : null}
                <IconButton label={`Remove batch ${b + 1}`} disabled={batch.status === "pending" || batch.status === "running"}
                  onClick={() => setValidationSession(removeBatch(validationSession.value, batch.id))}><Cross /></IconButton>
              </div>
            </div>
            {batch.seeds.map((seed, y) => <div class="validation-cell-row" key={y}>
              <span class="validation-axis validation-seed" title={`${batch.rowLabel ?? "Seed"}: ${batch.rows?.[y] ?? seed}`}>{batch.rows?.[y] ?? seed}</span>
              {session.loras.map((lora) => {
                const key = cellKey(lora, seed), cell = batch.cells[key];
                const id = `${batch.id}:${key}`, index = indices.get(id) ?? -1;
                const crossed = session.crossedLoras.includes(lora) || batch.crossed.includes(key) || !batch.loras.includes(lora);
                return <div class={`validation-cell${!cell ? " validation-missing" : ""}`} key={lora} data-crossed={crossed} data-selected={selectedKeys.includes(id)}>
                  {cell ? <>
                    <button type="button" class="validation-cell-pick" aria-pressed={selectedKeys.includes(id)} aria-label={`${loraLabel(lora)}, ${batch.rows?.[y] ?? seed}, batch ${b + 1}`}
                      onClick={(event) => {
                        setSelectedKeys(selectCells(selected, index, indices.get(anchor.current) ?? -1, order, event.ctrlKey || event.metaKey, event.shiftKey).map((i) => cellId(result.cells[i])));
                        if (!event.shiftKey) anchor.current = id;
                      }} onDblClick={() => setViewedKey(id)} onKeyDown={(event) => {
                        if (!event.key.startsWith("Arrow")) return;
                        event.preventDefault();
                        const next = neighbour(result.cells, index, event.key), nextId = cellId(result.cells[next]);
                        setSelectedKeys([nextId]); anchor.current = nextId;
                        viewport.current?.querySelector<HTMLButtonElement>(`[data-cell-index="${next}"]`)?.focus();
                      }} data-cell-index={index}>
                      <img src={cell.image.url} alt={`${loraLabel(lora)}, ${batch.rows?.[y] ?? seed}`} loading="lazy" draggable={false} onLoad={(event) => {
                        const image = event.currentTarget;
                        if (!image.naturalWidth || !image.naturalHeight) return;
                        setSizes((held) => held[batch.id]?.width === image.naturalWidth && held[batch.id]?.height === image.naturalHeight ? held
                          : { ...held, [batch.id]: { width: image.naturalWidth, height: image.naturalHeight } });
                      }} />
                      {heat === "cell" && (!selected.length || selectedKeys.includes(id)) && maps[cell.image.url] ? <img class="heat-overlay" src={maps[cell.image.url]} alt="Difference from row baseline" /> : null}
                    </button>
                    <span class="validation-cross"><IconButton label={`${batch.crossed.includes(key) ? "Restore" : "Cross out"} cell`} pressed={batch.crossed.includes(key)}
                      onClick={() => setValidationSession(toggleCell(validationSession.value, batch.id, key))}><Cross /></IconButton></span>
                  </> : <span>{!batch.loras.includes(lora) ? "Not run" : batch.status === "pending" || batch.status === "running" ? batch.status : "No cell"}</span>}
                </div>;
              })}
            </div>)}
          </div>)}
        </div>
      </div>
      {viewed !== undefined && result.cells[viewed] ? <ValidationViewer result={result} index={viewed} onIndex={(index) => {
        const id = cellId(result.cells[index]); setViewedKey(id); setSelectedKeys([id]); anchor.current = id;
      }} onClose={() => setViewedKey(null)} /> : null}
      {grid ? <FullView src={grid.url} name={grid.name} resetKey={grid.url} caption={grid.name} onClose={() => setGrid(null)} bar={<div class="imgedit-tools"><button type="button" class="btn" onClick={() => void saveImages("validation:grid", [grid])}>Save grid</button></div>} /> : null}
      {comparing && chosen.length === 2 ? <Compare images={[chosen[0].image, chosen[1].image]} onClose={() => setComparing(false)} /> : null}
    </> : <p class="empty-note">Pick LoRAs and generate a validation grid.</p>}
  </section>;
}
