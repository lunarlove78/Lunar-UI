/**
 * PNG Info, as a drop target rather than a tab.
 *
 * Reading an image's parameters is something you do WHILE composing a prompt,
 * so it happens where the prompt is: a well in the tool row takes the file,
 * and what it found opens directly under that well, in the empty space of the
 * actions column. Not a modal -- the form stays visible, because the whole
 * point is comparing what the image asks for against what is loaded, and the
 * panel stays open while you apply and then edit.
 */

import { signal } from "@preact/signals";
import { useEffect, useRef } from "preact/hooks";
import { MISSING, api, type ImageInfoResponse } from "../lib/api";
import { detailLines, extractLoras, hasNetwork } from "../lib/imageinfo";
import { paramsToFields } from "../lib/infotext";
import {
  applyFieldPatch,
  applyXyzImport,
  checkpoints,
  diffusionModels,
  networks,
  reportError,
  samplers,
  say,
  schedulers,
  textEncoders,
  type SeedTab,
} from "../lib/store";
import { DropImage, Fill } from "./icons";
import { carriesFiles, firstImage } from "./imagewell";

interface Opened {
  info: ImageInfoResponse;
  /** The image's object URL, or null when the read came from pasted text. */
  url: string | null;
  name: string;
}

const opened = signal<Opened | null>(null);
const busy = signal(false);
/** An image is being dragged over the prompt row right now. */
const armed = signal(false);

/**
 * Apply a parsed infotext to the form. Returns how many fields were written,
 * so the caller can say nothing was found instead of lying. The target names
 * whose form is written, seed included; without one it is the tab in view,
 * which is only right for a caller that is standing on its destination.
 */
export function applyParams(
  params: Record<string, unknown>,
  target?: SeedTab,
): number {
  const patch = paramsToFields(params, {
    samplers: samplers.value,
    schedulers: schedulers.value,
    checkpoints: checkpoints.value,
    diffusionModels: diffusionModels.value,
    textEncoders: textEncoders.value,
  });
  let count = Object.keys(patch).length;
  if (count) applyFieldPatch(patch, target);
  // A grid's infotext also says how the plot was set up.
  const plot = applyXyzImport(params.extra, target);
  if (plot) {
    count += 1;
    // The callers say how many parameters landed right after this returns, so
    // the warning waits for that to be on screen first.
    if (plot.length) queueMicrotask(() => say("warn", plot.join("; ")));
  }
  return count;
}

function close(): void {
  const current = opened.value;
  if (current?.url) URL.revokeObjectURL(current.url);
  opened.value = null;
}

/** Send one image file to the server and open what it says. */
export async function readImageFile(file: Blob, name = "image"): Promise<void> {
  busy.value = true;
  try {
    const info = await api.imageInfo(file);
    close();
    opened.value = { info, url: URL.createObjectURL(file), name };
  } catch (error) {
    reportError(error);
  } finally {
    busy.value = false;
  }
}

/**
 * Read an infotext that arrived as plain text (pasted into the well) and show
 * it in the same panel, with no thumbnail. Nothing is written to the form
 * until you ask for it, exactly as with a dropped image.
 */
export async function readInfotext(text: string): Promise<void> {
  const source = text.trim();
  if (!source) return;
  busy.value = true;
  try {
    const { params } = await api.parseInfotext(source);
    const found = params && Object.keys(params).length ? params : null;
    close();
    opened.value = {
      info: {
        ok: true,
        infotext: source,
        params: found,
        width: 0,
        height: 0,
        format: null,
        other: [],
      },
      url: null,
      name: "pasted text",
    };
  } catch (error) {
    reportError(error);
  } finally {
    busy.value = false;
  }
}

// ---------------------------------------------------------------------------
// the last output
// ---------------------------------------------------------------------------
const fetching = signal(false);

/**
 * Put the newest output image's parameters straight into the form. The server
 * reads them off the disk, so this is the way back to where you were after a
 * restart, when the session's own history is empty.
 */
export function LastParams() {
  const run = async () => {
    if (fetching.value) return;
    fetching.value = true;
    try {
      const last = await api.lastOutput();
      if (last === MISSING) {
        say("info", "restart Lunar to use this");
        return;
      }
      if (!last.ok) {
        say("info", "no output images yet");
        return;
      }
      const count = last.params ? applyParams(last.params) : 0;
      const name = last.name ?? "the last image";
      say("info", count ? `applied ${count} parameters from ${name}` : `no parameters in ${name}`);
    } catch (error) {
      reportError(error);
    } finally {
      fetching.value = false;
    }
  };

  return (
    <button
      type="button"
      class="btn"
      title="Put the parameters of the last output image into the form"
      disabled={fetching.value}
      onClick={() => void run()}
    >
      <span class="btn-ico">
        <Fill size={14} /> Last
      </span>
    </button>
  );
}

// ---------------------------------------------------------------------------
// the well
// ---------------------------------------------------------------------------
export function ImageDrop() {
  const picker = useRef<HTMLInputElement>(null);

  const take = (file: File | null) => {
    if (!file) return;
    void readImageFile(file, file.name);
  };

  return (
    <div
      class="dropwell"
      tabIndex={0}
      role="button"
      aria-label="Read parameters: drop an image here, press Enter to pick a file, or paste an infotext"
      title="Drop an image, press Enter to pick one, or paste an infotext here"
      data-armed={armed.value}
      data-busy={busy.value}
      onClick={() => picker.current?.click()}
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          picker.current?.click();
        }
      }}
      onDragOver={(event) => {
        if (!carriesFiles(event)) return;
        event.preventDefault();
        if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
      }}
      onDrop={(event) => {
        event.preventDefault();
        armed.value = false;
        take(firstImage(event.dataTransfer?.files));
      }}
      onPaste={(event) => {
        const image = firstImage(event.clipboardData?.files);
        if (image) {
          event.preventDefault();
          take(image);
          return;
        }
        const text = event.clipboardData?.getData("text") ?? "";
        if (text.trim()) {
          event.preventDefault();
          void readInfotext(text);
        }
      }}
    >
      <DropImage size={14} />
      <span>{busy.value ? "Reading" : "Add"}</span>
      <input
        ref={picker}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        hidden
        onChange={(event) => {
          const input = event.currentTarget as HTMLInputElement;
          take(firstImage(input.files));
          input.value = "";
        }}
      />
    </div>
  );
}

/**
 * Arm the well whenever an image is dragged anywhere over the prompt row, so
 * the target announces itself before the pointer has found it. Returns the
 * handlers to spread onto the row; the counter survives the dragleave that
 * fires every time the pointer crosses a child element.
 */
export function useDragArming() {
  const depth = useRef(0);

  useEffect(() => () => {
    armed.value = false;
  }, []);

  return {
    onDragEnter: (event: DragEvent) => {
      if (!carriesFiles(event)) return;
      depth.current += 1;
      armed.value = true;
    },
    onDragOver: (event: DragEvent) => {
      if (carriesFiles(event)) event.preventDefault();
    },
    onDragLeave: () => {
      depth.current = Math.max(0, depth.current - 1);
      if (depth.current === 0) armed.value = false;
    },
    onDrop: (event: DragEvent) => {
      // A file dropped on the row rather than on the well itself is nobody's:
      // swallow it, or the browser leaves the page to open the file.
      if (carriesFiles(event)) event.preventDefault();
      depth.current = 0;
      armed.value = false;
    },
  };
}

// ---------------------------------------------------------------------------
// the panel
// ---------------------------------------------------------------------------
interface LoraLine {
  text: string;
  missing: boolean;
}

function loraLines(prompt: string): LoraLine[] {
  const installed = networks.value.lora;
  return extractLoras(prompt).map(({ name, weight }) => {
    // A null list means "not loaded yet", which is not the same as "absent".
    const missing = installed ? !hasNetwork(name, installed) : false;
    return { text: missing ? `${name} missing` : `${name} ${weight}`, missing };
  });
}

/**
 * Import and Close, sitting in the tool row to the right of the well that
 * opened the read. They live here rather than inside the panel so the note
 * itself is nothing but text: the row already holds the well at `--row`
 * height, so adding these changes no height and moves nothing.
 */
export function ImageInfoActions() {
  const current = opened.value;
  if (!current) return null;
  const { info } = current;

  const importAll = () => {
    if (!info.params) return;
    const count = applyParams(info.params);
    say("info", count ? `applied ${count} parameters` : "no parameters found in that image");
  };

  return (
    <>
      <button
        type="button"
        class="btn"
        disabled={!info.params}
        title="Apply every parameter this image carries"
        onClick={importAll}
      >
        Import
      </button>
      <button type="button" class="btn" title="Close this read (Esc)" onClick={close}>
        Close
      </button>
    </>
  );
}

/**
 * What one read actually says, as plain text and nothing else.
 *
 * Both the prompt-row panel and the PNG Info tab render this: they differ in
 * where they sit and what you can do with what they found, not in what a
 * parameter looks like once it has been read. No buttons and no state in
 * here, so the two never drift apart.
 */
export function InfoBody({
  info,
  url,
  name,
}: {
  info: ImageInfoResponse;
  url?: string | null;
  name?: string;
}) {
  const params = info.params ?? {};
  const details = info.params ? detailLines(params) : [];
  const loras = loraLines(String(params.prompt ?? ""));
  const positive = typeof params.prompt === "string" ? params.prompt.trim() : "";
  const negative =
    typeof params.negative_prompt === "string" ? params.negative_prompt.trim() : "";

  // Named, never dumped: a ComfyUI workflow is tens of kilobytes of JSON and
  // knowing it is there is the whole of what the reader wants.
  const other = info.other.length ? `Other metadata: ${info.other.join(", ")}` : null;

  if (!info.infotext) {
    return (
      <p class="empty">
        No generation parameters found in this image.
        {other ? <span class="found">{other}</span> : null}
      </p>
    );
  }

  return (
    <>
      {url ? <img class="thumb" src={url} alt={name ?? "image"} title={name} /> : null}
      {positive ? <p class="ptext">{positive}</p> : null}
      {negative ? <p class="neg">Negative: {negative}</p> : null}

      {details.map((line) => (
        <p class="line" key={line}>
          {line}
        </p>
      ))}

      {loras.map((lora, index) => (
        <p class={lora.missing ? "line gone" : "line"} key={`${lora.text}-${index}`}>
          {lora.text}
        </p>
      ))}

      {other ? <p class="line">{other}</p> : null}
    </>
  );
}

export function ImageInfoPanel() {
  const current = opened.value;
  const box = useRef<HTMLDivElement>(null);

  // Esc closes; nothing else does. Importing leaves the panel up on purpose,
  // so you can edit the prompt it just wrote without losing what it read.
  useEffect(() => {
    if (!current) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [current]);

  if (!current) return null;

  return (
    /* the slot takes the column's leftover height and nothing more: the panel
       inside it is absolute, so an open read never grows the prompt row */
    <div class="imginfoslot">
      <div class="imginfo" ref={box}>
        <InfoBody info={current.info} url={current.url} name={current.name} />
      </div>
    </div>
  );
}
