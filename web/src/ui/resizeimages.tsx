/** Inspect the dataset's sizes, and crop single images to one. */
import { useEffect, useRef, useState } from "preact/hooks";
import { api, type ImageOpsEntry } from "../lib/api";
import { arrowDirection, arrowsBlocked, nextSelection } from "../lib/arrows";
import { type CropRect } from "../lib/cropbox";
import type { ResizePlan } from "../lib/dsresize";
import { reportError } from "../lib/store";
import { Field, IconButton, NumberBox } from "./controls";
import { Check, Cross, Refresh } from "./icons";
import { CropBox } from "./cropbox";
import { FullView } from "./fullview";

export function ResizeImages({ dir, plan, revision }: { dir: string; plan: ResizePlan | null; revision: number }) {
  const [images, setImages] = useState<ImageOpsEntry[]>([]);
  const [loadedDir, setLoadedDir] = useState("");
  const [selected, setSelected] = useState("");
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [width, setWidth] = useState(1024), [height, setHeight] = useState(1024);
  const [popup, setPopup] = useState<{ bulk: boolean; rel: string; width: number; height: number } | null>(null);
  const request = useRef(0);
  const refresh = async () => {
    const id = ++request.current;
    if (!dir.trim()) { setImages([]); setLoadedDir(dir); setBusy(false); return; }
    setBusy(true);
    try {
      const next = await api.imageOpsList({ dir });
      if (id !== request.current) return;
      setImages(next.images); setLoadedDir(dir); setError("");
      setSelected((rel) => next.images.some((image) => image.rel === rel) ? rel : "");
    } catch (cause) {
      if (id !== request.current) return;
      setImages([]); setLoadedDir(dir);
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (id === request.current) setBusy(false);
    }
  };
  useEffect(() => {
    setSelected(""); setPopup(null); setError("");
    void refresh();
    return () => { request.current++; };
  }, [dir, revision]);

  const entries = loadedDir === dir ? images : [];
  const groups = new Map<string, number>();
  for (const image of entries) {
    const size = `${image.width}x${image.height}`;
    groups.set(size, (groups.get(size) ?? 0) + 1);
  }
  const current = entries.find((image) => image.rel === selected);
  const visible = entries.filter((image) => `${image.rel} ${image.width}x${image.height}`.toLowerCase().includes(query.toLowerCase()));
  return <div class="panel dsedit-output">
    <div class="panelhead"><strong>Images</strong><span class="hint">{entries.length} images</span></div>
    <div class="resize-resolution-summary mono" aria-label="Image resolutions" aria-live="polite" aria-busy={busy}>
      {[...groups].sort(([a, ac], [b, bc]) => bc - ac || a.localeCompare(b)).map(([size, count]) =>
        <div key={size}><span>{size}</span><span>{count}</span></div>)}
      <div class="resize-resolution-total"><span>Total</span><span>{entries.length}</span></div>
    </div>
    <div class="dsedit-tagrow">
      <input type="search" aria-label="Filter images" placeholder="Filter images" value={query}
        onInput={(event) => setQuery(event.currentTarget.value)} />
      <IconButton label="Refresh images" disabled={busy || !dir} onClick={() => void refresh()}><Refresh /></IconButton>
    </div>
    {error ? <p class="hint" data-bad="true">{error}</p> : null}
    <div class="dsedit-files" aria-label="Images">
      {visible.map((image) => <button type="button" key={image.rel} class="dsedit-file" aria-pressed={selected === image.rel}
        onClick={() => setSelected(image.rel)} title={image.rel}>
        <span>{image.rel}</span><span class="mono">{image.width}x{image.height}</span>
      </button>)}
    </div>
    {!error && !entries.length ? <p class="hint">{busy ? "Reading the images." : dir ? "No images left in this folder." : "Your images show here once the train folder above is set."}</p> : null}
    {entries.length && !visible.length ? <p class="hint">No images match the filter.</p> : null}
    <div class="outbar">
      <button type="button" class="btn" disabled={!current || busy} onClick={() => current && setPopup({ bulk: false, rel: current.rel, width: current.width, height: current.height })}>Hard resize</button>
    </div>
    <div class="dsedit-load">
      <Field label="W"><NumberBox label="Bulk crop width" value={width} min={1} max={16384} step={1} onChange={(v) => setWidth(Math.round(v))} /></Field>
      <Field label="H"><NumberBox label="Bulk crop height" value={height} min={1} max={16384} step={1} onChange={(v) => setHeight(Math.round(v))} /></Field>
      <button type="button" class="btn" disabled={!entries.length || busy || width < 1 || height < 1}
        onClick={() => setPopup({ bulk: true, rel: current?.rel ?? entries[0].rel, width, height })}>Load</button>
    </div>
    {popup && entries.length ? <CropOutput key={dir} dir={dir} images={entries} plan={plan} initial={popup}
      onClose={() => setPopup(null)} onWritten={async (entry) => {
        setImages((items) => items.map((item) => item.rel === entry.rel ? entry : item));
        await refresh();
      }} /> : null}
  </div>;
}

function CropOutput({ dir, images, plan, initial, onClose, onWritten }: {
  dir: string; images: ImageOpsEntry[]; plan: ResizePlan | null;
  initial: { bulk: boolean; rel: string; width: number; height: number };
  onClose: () => void; onWritten: (entry: ImageOpsEntry) => Promise<void>;
}) {
  const [rel, setRel] = useState(initial.rel);
  const [bucket, setBucket] = useState({ width: initial.width, height: initial.height });
  const [done, setDone] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const writing = useRef(false);
  const [error, setError] = useState("");
  const [version, setVersion] = useState(0);
  const workspace = useRef<HTMLDivElement>(null);
  const current = images.find((image) => image.rel === rel) ?? images[0];
  const index = images.indexOf(current);
  const resetKey = `${current.rel}:${current.mtime}:${bucket.width}x${bucket.height}:${version}`;
  const chosenBox = useRef<{ key: string; box: CropRect } | null>(null);
  const buckets = new Map<string, { width: number; height: number; count: number; planned: number }>();
  for (const image of images) {
    const key = `${image.width}x${image.height}`, prev = buckets.get(key);
    buckets.set(key, { width: image.width, height: image.height, count: (prev?.count ?? 0) + 1, planned: 0 });
  }
  for (const size of plan?.sizes ?? []) {
    const key = `${size.width}x${size.height}`, prev = buckets.get(key);
    buckets.set(key, { ...size, count: prev?.count ?? 0, planned: size.count });
  }
  const crop = async () => {
    const box = chosenBox.current;
    if (writing.current || !box || box.key !== resetKey) return;
    writing.current = true; setBusy(true); setError("");
    try {
      const entry = await api.imageOpsBucketCrop({ dir, rel: current.rel, box: box.box, ...bucket });
      setDone((old) => new Set([...old, current.rel]));
      await onWritten(entry);
      setVersion((old) => old + 1);
      if (!initial.bulk) onClose();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause)); reportError(cause);
    } finally { writing.current = false; setBusy(false); }
  };
  const latest = useRef({ crop, busy, index, images, onClose });
  latest.current = { crop, busy, index, images, onClose };
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    workspace.current?.focus();
    const key = (event: KeyboardEvent) => {
      const state = latest.current;
      if (event.key === "Escape") {
        event.preventDefault(); event.stopImmediatePropagation();
        if (!writing.current) state.onClose();
        return;
      }
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault(); event.stopImmediatePropagation(); return;
      }
      if (event.key === "Tab" && workspace.current) {
        const controls = Array.from(workspace.current.querySelectorAll<HTMLElement>('button:not(:disabled), input:not(:disabled), [tabindex="0"]'));
        const first = controls[0], last = controls[controls.length - 1];
        if (event.shiftKey && (document.activeElement === first || document.activeElement === workspace.current)) {
          event.preventDefault(); last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault(); first?.focus();
        }
      }
      const target = event.target as HTMLElement;
      if (arrowsBlocked({ tag: target.tagName?.toLowerCase() ?? "", editable: target.isContentEditable, inSource: false }, event)) return;
      if (event.key === "Enter") {
        event.preventDefault(); event.stopImmediatePropagation();
        if (!writing.current) void state.crop();
      } else if (initial.bulk) {
        const direction = arrowDirection(event.key);
        if (direction !== null) {
          event.preventDefault(); event.stopImmediatePropagation();
          const next = nextSelection(state.index, state.images.length, direction);
          if (!writing.current && next !== null) { setRel(state.images[next].rel); setError(""); }
        }
      }
    };
    addEventListener("keydown", key, true);
    return () => { removeEventListener("keydown", key, true); previous?.focus(); };
  }, []);

  const src = api.imageOpsFile(dir, current.rel, current.mtime);
  return <FullView src={src} name={initial.bulk ? "Bulk crop" : "Hard resize"} resetKey={resetKey} caption={current.name}
    onClose={() => { if (!writing.current) onClose(); }} content={
      <div class="dsedit-dialog" ref={workspace} tabIndex={-1}>
        <div class="dsedit-dialoghead">
          <strong>{initial.bulk ? "Bulk crop" : "Hard resize"}: {bucket.width}x{bucket.height}</strong>
          <span class="mono">{index + 1} of {images.length}</span>
          <span class="dsedit-name" title={current.rel}>{current.name}</span>
          <IconButton label="Close crop (Esc)" disabled={busy} onClick={onClose}><Cross /></IconButton>
        </div>
        <div class="dsedit-cropbody">
          <CropBox key={resetKey} mode="frame" src={src} imageW={current.width} imageH={current.height}
            frameW={bucket.width} frameH={bucket.height} disabled={busy}
            onChange={(box) => { chosenBox.current = { key: resetKey, box }; }} onApply={() => void crop()} />
          <aside class="dsedit-sidebar" aria-label={initial.bulk ? "Crop images" : "Buckets"}>
            {initial.bulk ? images.map((image) => <button type="button" key={image.rel} class="dsedit-thumb" disabled={busy}
              aria-current={current.rel === image.rel} onClick={() => { setRel(image.rel); setError(""); }} title={image.rel}>
              <img loading="lazy" src={api.imageOpsThumb(dir, image.rel, image.mtime)} alt={image.name} />
              <span>{image.name}</span>{done.has(image.rel) ? <span class="dsedit-done" aria-label="Cropped this session"><Check /></span> : null}
            </button>) : <>
              <strong>Buckets</strong>
              {[...buckets.values()].sort((a, b) => a.width - b.width || a.height - b.height).map((size) =>
                <button type="button" class="dsedit-bucket" disabled={busy} key={`${size.width}x${size.height}`}
                  aria-pressed={bucket.width === size.width && bucket.height === size.height}
                  onClick={() => setBucket({ width: size.width, height: size.height })}>
                  <span class="mono">{size.width}x{size.height}</span><span>{size.count} images{size.planned ? `, ${size.planned} planned` : ""}</span>
                </button>)}
            </>}
          </aside>
        </div>
        <div class="dsedit-dialogfoot">
          <button type="button" class="btn" disabled={busy} onClick={() => void crop()}>{busy ? "Cropping" : "Crop"}</button>
          <span class="hint">{initial.bulk ? "Enter crops, Left and Right change image, Esc closes." : "Drag to place, scroll or use Scale, Enter crops, Esc closes."}</span>
          {error ? <span class="hint" data-bad="true">{error}</span> : null}
        </div>
      </div>
    } />;
}
