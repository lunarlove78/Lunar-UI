/**
 * PNG Info as a tab: read one image, then decide where its settings go.
 *
 * The prompt row already has a well for reading an image while you compose;
 * this is the other half of the same job -- a picture you want to look at
 * properly, with room for the whole prompt, and one Send that names every
 * destination rather than one Import into whatever tab happens to be in view.
 *
 * The reading itself is `InfoBody`, shared with that panel, so a parameter
 * looks the same wherever it was read.
 */

import { signal } from "@preact/signals";
import { api, type ImageInfoResponse } from "../lib/api";
import { fileToDataUrl, reportError } from "../lib/store";
import { InfoBody } from "./imageinfo";
import { ImageWell } from "./imagewell";
import { SendButton } from "./sendmenu";

interface Read {
  info: ImageInfoResponse;
  /** The image as a data URL, or null when the read came from pasted text. */
  url: string | null;
  name: string;
}

/* Module level, so what you read survives a trip to another tab and back. */
const read = signal<Read | null>(null);
const busy = signal(false);

async function readFile(file: File): Promise<void> {
  busy.value = true;
  try {
    const [info, url] = await Promise.all([api.imageInfo(file), fileToDataUrl(file)]);
    read.value = { info, url, name: file.name };
  } catch (error) {
    reportError(error);
  } finally {
    busy.value = false;
  }
}

/** An infotext pasted as plain text reads the same way, without a picture. */
async function readText(text: string): Promise<void> {
  const source = text.trim();
  if (!source) return;
  busy.value = true;
  try {
    const { params } = await api.parseInfotext(source);
    read.value = {
      info: {
        ok: true,
        infotext: source,
        params: params && Object.keys(params).length ? params : null,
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

/**
 * Take an image over to this tab and read it here, which makes PNG Info a
 * destination like any other. The read goes through the same route a dropped
 * file goes through, so a sent picture and a dropped one say the same thing.
 */
export async function sendToPngInfo(dataUrl: string, name = "that image"): Promise<void> {
  busy.value = true;
  try {
    const blob = await (await fetch(dataUrl)).blob();
    read.value = { info: await api.imageInfo(blob), url: dataUrl, name };
  } finally {
    busy.value = false;
  }
}

export function PngInfoPanel() {
  const current = read.value;

  return (
    <div class="i2i">
      {current?.url ? (
        <div class="srcbox srcstill pngstill">
          <img src={current.url} alt={current.name} />
          <button
            type="button"
            class="btn srcclear"
            title="Read a different image"
            onClick={() => (read.value = null)}
          >
            Remove
          </button>
          <span class="srcmeta mono" title={current.name}>
            {current.info.width}&times;{current.info.height}
            {current.info.format ? ` · ${current.info.format}` : ""}
          </span>
        </div>
      ) : (
        <ImageWell
          label={
            busy.value
              ? "Reading"
              : "Drop an image, click to pick one, or paste an image or an infotext"
          }
          onFile={(file) => void readFile(file)}
          onText={(text) => void readText(text)}
        />
      )}
    </div>
  );
}

export function PngInfoParams() {
  const current = read.value;

  /**
   * What was read, described the way every other tab describes a picture it is
   * sending on. The seed travels with the rest: a picture you came here to read
   * is one you want to make again, and reproducing it is the whole point.
   *
   * A read that came from pasted text has no pixels, so the destinations that
   * want an image say so rather than sending nothing; txt2img wants only the
   * settings and works either way.
   */
  const payload = current
    ? {
        image: async () => {
          if (!current.url) {
            throw new Error("that read came from pasted text, so there is no image to send");
          }
          return { dataUrl: current.url, name: current.name };
        },
        params: async () => current.info.params ?? undefined,
        infotext: current.info.infotext ?? undefined,
        source: "pnginfo" as const,
        keepSeed: true,
      }
    : null;

  return (
    <div class="output pnginfo">
      <div class="imginfo pngbox">
        {current ? (
          <InfoBody info={current.info} />
        ) : (
          <p class="empty">Drop an image on the left to read what made it.</p>
        )}
      </div>

      {/* no bar at all until there is something to send: a row of one disabled
          button is a row of nothing */}
      {payload ? (
        <div class="outbar">
          <SendButton payload={payload} />
        </div>
      ) : null}
    </div>
  );
}
