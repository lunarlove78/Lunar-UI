/** The image tools, sharing the Tagger tiles and full-size preview. */
import type { ComponentChildren, JSX } from "preact";
import { useEffect, useLayoutEffect, useRef } from "preact/hooks";
import { api } from "../lib/api";
import { arrowDirection, arrowsBlocked, nextSelection } from "../lib/arrows";
import {
  applyImageCrop, beginImageCrop, imageEditBusy, imageEditChosen,
  imageEditCrop, imageEditDegrees, imageEditError, imageEditKey, imageEditListing,
  imageEditTargets, imageEditTile, imageEditView, openImageFolder, pickImageEdit, runImageEdit,
  setImageEditDegrees, setImageEditTile, TILE_MAX, TILE_MIN, undoImageEdit,
} from "../lib/imageedit";
import { byFolder, trainFolder, trainFolderRevision } from "../lib/trainfolder";
import { IconButton, NumberBox, Slider } from "./controls";
import { tab } from "../lib/store";
import { taggerSub } from "./taggerresize";
import { CropBox } from "./cropbox";
import { FullView } from "./fullview";
import { Bin, Caret, Copy, Cross, Frames, Revert, Rotate, Search, Swap } from "./icons";

// The grid stays mounted on rescan. This also restores its position on tab return.
let scroll = { dir: "", top: 0 };

function Action({ label, reason, children, onClick, compact }: {
  label: string; reason?: string; children: ComponentChildren; onClick: () => void; compact?: boolean;
}) {
  if (compact) return <button type="button" class="btn imgedit-action compact" disabled={!!reason} title={reason || label} onClick={onClick}>{children}<span>{label}</span></button>;
  return <button type="button" class="btn imgedit-action" disabled={!!reason} title={reason || label} onClick={onClick}>
    {children}<span>{label}</span>
  </button>;
}

const UNDO_NAMES: Record<string, string> = {
  delete: "Delete", crop: "Crop", flip: "Flip", rotate: "Rotate", duplicate: "Duplicate",
};

function Status() {
  return <>
    {imageEditBusy.value ? <span class="hint" role="status">Working...</span> : null}
    {imageEditError.value ? <div class="imgedit-error" role="alert" title={imageEditError.value}>{imageEditError.value}</div> : null}
  </>;
}

/** Compact is the full view: one tight row, and no View (it is already open). */
function Actions({ compact }: { compact?: boolean }) {
  const count = imageEditTargets().length;
  const crop = imageEditCrop.value;
  const blocked = imageEditBusy.value ? "Wait for the current request" :
    !count ? "Select at least one image" : "";
  const ordinary = blocked || (crop ? "Apply or cancel the crop first" : "");
  const single = blocked || (count !== 1 ? "Select exactly one image to crop" : "");
  const cropReason = (duplicate: boolean) => single || (crop ?
    crop.duplicate !== duplicate ? "Apply or cancel the current crop first" :
      !crop.box ? "Draw a crop rectangle first" : "" : "");
  const last = imageEditListing.value?.undo;
  const undoReason = imageEditBusy.value ? "Wait for the current request" :
    crop ? "Apply or cancel the crop first" : !last ? "Nothing to undo" : "";
  const undoLabel = last ? `Undo ${UNDO_NAMES[last] ?? last}` : "Undo";
  return <div class="imgedit-actions" role="group" aria-label="Image actions">
    <Action compact={compact} label={undoLabel} reason={undoReason} onClick={() => void undoImageEdit()}><Revert /></Action>
    {compact ? null : <Action label="View" reason={ordinary} onClick={() => { imageEditView.value = imageEditTargets()[0] ?? null; }}><Search /></Action>}
    <Action compact={compact} label="Delete" reason={ordinary} onClick={() => void runImageEdit("delete")}><Bin /></Action>
    <Action compact={compact} label="Crop" reason={cropReason(false)} onClick={() => beginImageCrop()}><Frames /></Action>
    <Action compact={compact} label="Duplicate" reason={ordinary} onClick={() => void runImageEdit("duplicate")}><Copy /></Action>
    <Action compact={compact} label="Flip left/right" reason={ordinary} onClick={() => void runImageEdit("flip")}><Swap /></Action>
    <Action compact={compact} label="Flip up/down" reason={ordinary} onClick={() => void runImageEdit("flipv")}><Swap style={{ transform: "rotate(90deg)" }} /></Action>
    <span class="imgedit-rotate" title="Degrees to turn, clockwise. Negative turns the other way.">
      <Action compact={compact} label="Rotate" reason={ordinary} onClick={() => void runImageEdit("rotate")}><Rotate /></Action>
      <NumberBox label="Rotate degrees" value={imageEditDegrees.value} min={-359} max={359} step={1} disabled={!!ordinary} onChange={setImageEditDegrees} />
    </span>
    <Action compact={compact} label="Crop and Duplicate" reason={cropReason(true)} onClick={() => beginImageCrop(true)}><Frames /><Copy /></Action>
    <Action compact={compact} label="Flip and Duplicate" reason={ordinary} onClick={() => void runImageEdit("flip", true)}><Swap /><Copy /></Action>
  </div>;
}

function closeViewer(): void {
  if (imageEditBusy.value) return;
  if (imageEditCrop.value) imageEditCrop.value = null;
  else imageEditView.value = null;
}

function stepViewer(direction: number): void {
  const images = imageEditListing.value?.images ?? [];
  if (imageEditBusy.value || imageEditCrop.value) return;
  const at = images.findIndex((image) => image.rel === imageEditView.value);
  const next = nextSelection(at, images.length, direction);
  if (next !== null) {
    imageEditView.value = images[next].rel;
    pickImageEdit(images[next].rel);
  }
}

export function ImageEdit() {
  const root = useRef<HTMLDivElement>(null);
  const grid = useRef<HTMLDivElement>(null);
  const found = imageEditListing.value;
  const images = found?.images ?? [];
  const viewed = images.find((image) => image.rel === imageEditView.value);
  const crop = imageEditCrop.value;
  const busy = imageEditBusy.value;

  const dir = trainFolder.value?.input_dir ?? null;
  useEffect(() => { void openImageFolder(dir); }, [dir, trainFolderRevision.value]);
  useLayoutEffect(() => {
    if (!grid.current || !found) return;
    grid.current.scrollTop = scroll.dir === found.dir ? scroll.top : 0;
    scroll = { dir: found.dir, top: grid.current.scrollTop };
  }, [found]);
  useLayoutEffect(() => {
    const surface = viewed ? root.current?.querySelector<HTMLElement>('[role="dialog"]') : root.current;
    if (surface) { surface.tabIndex = -1; surface.focus({ preventScroll: true }); }
  }, [!!viewed, !!crop]);
  useEffect(() => {
    if (!busy && document.activeElement === document.body) root.current?.focus({ preventScroll: true });
  }, [busy]);

  const onKeyDown = (event: JSX.TargetedKeyboardEvent<HTMLDivElement>) => {
    if (tab.value !== "tagger" || taggerSub.value !== "imageedit" || event.defaultPrevented || event.isComposing) return;
    const element = event.target as HTMLElement;
    const nonTextInput = element instanceof HTMLInputElement && ["checkbox", "radio", "range", "button"].includes(element.type);
    const target = { tag: nonTextInput ? "button" : element.tagName.toLowerCase(), editable: element.isContentEditable, inSource: false };
    const key = imageEditKey(event.key, target, event);
    const direction = arrowDirection(event.key);
    if (viewed && direction !== null && !arrowsBlocked(target, event)) {
      event.preventDefault(); event.stopPropagation(); stepViewer(direction); return;
    }
    if (crop && event.key === "Enter" && !arrowsBlocked(target, event) && target.tag !== "button") {
      event.preventDefault(); event.stopPropagation(); if (!event.repeat) void applyImageCrop(); return;
    }
    if (!key) return;
    event.preventDefault(); event.stopPropagation();
    if (busy || event.repeat) return;
    if (key === "escape") {
      if (viewed) closeViewer();
      else imageEditChosen.value = new Set();
      return;
    }
    if (key === "all" && !viewed) imageEditChosen.value = new Set(images.map((image) => image.rel));
    else if (key === "delete") void runImageEdit("delete");
    else if (key === "undo") void undoImageEdit();
    else if (key === "crop") beginImageCrop(crop?.duplicate ?? false);
    else if (key === "flip" || key === "duplicate") void runImageEdit(key);
  };

  const at = images.findIndex((image) => image.rel === viewed?.rel);
  const tools = <div class="imgedit-tools">
    <div class="imgedit-navigation">
      <IconButton label="Previous image (ArrowLeft)" disabled={busy || !!crop || at <= 0} onClick={() => stepViewer(-1)}>
        <Caret style={{ transform: "rotate(180deg)" }} />
      </IconButton>
      <span class="mono">{at + 1} / {images.length}</span>
      <IconButton label="Next image (ArrowRight)" disabled={busy || !!crop || at >= images.length - 1} onClick={() => stepViewer(1)}><Caret /></IconButton>
    </div>
    <Actions compact /><Status />
  </div>;
  const src = viewed && found ? api.imageOpsFile(found.dir, viewed.rel, viewed.mtime) : "";

  return <div class="imgedit-root" ref={root} tabIndex={-1} onKeyDown={onKeyDown}>
    <section class="panel imgedit-panel" aria-label="Image Edit" aria-busy={busy}>
      <div class="panelhead imgedit-head">
        <strong>Image Edit</strong>
        <span class="hint">Edits change your original images.</span>
        <div class="imgedit-zoom">
          <span aria-hidden="true">Image size</span>
          <Slider label="Image size" value={imageEditTile.value} min={TILE_MIN} max={TILE_MAX} step={1} inside onChange={setImageEditTile} />
        </div>
      </div>
      {found ? <>
        <div class="datagrid dsedit-grid imgedit-grid" ref={grid} tabIndex={0} role="group" aria-label="Image Edit selection"
          style={{ "--tile": `${imageEditTile.value}px` }}
          onScroll={(event) => { scroll = { dir: found.dir, top: event.currentTarget.scrollTop }; }}>
          {byFolder(images).map((group) => [<div key={`${group.folder}/`} class="imgedit-folder"><span class="mono">{group.folder}</span><span>{group.items.length}</span></div>,
          ...group.items.map((image) => <button type="button" key={image.rel} class="datatile imgedit-tile" disabled={busy}
            aria-pressed={imageEditChosen.value.has(image.rel)} title={image.rel}
            onClick={(event) => pickImageEdit(image.rel, event.ctrlKey || event.metaKey, event.shiftKey)}
            onDblClick={() => { if (!busy) imageEditView.value = image.rel; }}>
            <img loading="lazy" decoding="async" src={api.imageOpsThumb(found.dir, image.rel, image.mtime, imageEditTile.value > 256 ? 512 : 256)} alt={image.rel} />
            <span class="imgedit-name">{image.name}</span><span class="imgedit-size mono">{image.width}x{image.height}</span>
          </button>)])}
        </div>
        {!images.length ? <p class="empty">No images left in this folder.</p> : null}
        <div class="imgedit-count mono">{imageEditChosen.value.size} selected, {images.length} images</div>
        {imageEditChosen.value.size || found.undo ? <Actions /> : null}
      </> : <p class="empty">{dir ? "Reading the images." : "Your images show here once the train folder above is set."}</p>}
      {!viewed ? <Status /> : null}
    </section>
    {viewed ? <FullView src={src} name={viewed.name} resetKey={`${viewed.rel}:${viewed.mtime}`} onClose={closeViewer}
      bar={tools} caption={<>{viewed.rel}, {viewed.width}x{viewed.height}</>}
      content={crop ? <div class="imgedit-cropdialog">
        <div class="imgedit-crophead"><strong>{crop.duplicate ? "Crop and Duplicate" : "Crop"}</strong>
          <span class="imgedit-name mono">{viewed.name}, {viewed.width}x{viewed.height}</span>
          <IconButton label="Cancel crop (Esc)" disabled={busy} onClick={closeViewer}><Cross /></IconButton>
        </div>
        <div class="imgedit-cropstage" onPointerDownCapture={(event) => {
          const target = event.target as HTMLElement;
          // A new drag replaces the old rectangle, even before it has area.
          if (!busy && event.button === 0 && target.closest(".cropbox-stage") && !target.closest(".cropbox-rect") && imageEditCrop.value) {
            imageEditCrop.value = { ...imageEditCrop.value, box: null };
          }
        }}>
          <CropBox key={viewed.rel} mode="free" src={src} imageW={viewed.width} imageH={viewed.height} disabled={busy}
            onChange={(box) => { if (imageEditCrop.value) imageEditCrop.value = { ...imageEditCrop.value, box }; }} onApply={() => void applyImageCrop()} />
        </div>
        <div class="imgedit-cropfoot"><Actions /><Status /><span class="hint">Drag a rectangle, then move or resize it. Enter applies, Esc cancels.</span></div>
      </div> : undefined} /> : null}
  </div>;
}
