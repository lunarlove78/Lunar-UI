/**
 * One description of a picture being sent, and one place that knows every
 * destination it can be sent to.
 *
 * Every tab used to carry its own row of arrow buttons, each with its own copy
 * of the same four decisions: whether the settings travel, whether the seed
 * travels with them, which tab's form they land in, and which tab ends up in
 * view. Four copies of a decision is four chances to get it wrong silently, and
 * a row that grew by one button every time a tab was added. So the picture is
 * described once -- as a `SendPayload` -- and the destinations live here.
 *
 * The image and its parameters are functions rather than values because most
 * callers only hold a URL: fetching the pixels and asking the server to read an
 * infotext are both too expensive to do for a menu that may never be opened.
 * They are resolved when a destination is picked and not before.
 *
 * The destination side of this module reaches into the tabs themselves, which
 * is the wrong direction for a `lib` file to point, so those four calls are
 * loaded when a send actually happens. That also keeps `sendTargets` -- the
 * pure part, and the one worth pinning down in a test -- free of the whole UI.
 */

import { withoutSeeds } from "./infotext";
import {
  fields,
  generate,
  loadExtrasImage,
  loadInitImage,
  reportError,
  settingValue,
  tab,
  say,
  useInitImageSize,
  validationDrafts,
  validationMode,
  validationState,
  type Tab,
} from "./store";
import { withBatch } from "./validation";

/** Everywhere a picture can be sent. Not every tab is one: the Browser reads. */
export type SendTarget =
  | "txt2img"
  | "img2img"
  | "inpaint"
  | "sketch"
  | "extras"
  | "tagger"
  | "validation"
  | "pnginfo";

/** Which tab an image was sent from. "other" covers anything else. */
export type SendSource =
  | "txt2img"
  | "img2img"
  | "inpaint"
  | "extras"
  | "sketch"
  | "browser"
  | "pnginfo"
  | "tagger"
  | "other";

export interface SendPayload {
  /** Resolved lazily: many callers only have a URL until the user picks a target. */
  image: () => Promise<{ dataUrl: string; name: string; relative?: string }>;
  /** Parsed generation params, when the picture has any. */
  params?: () => Promise<Record<string, unknown> | undefined>;
  /** Raw infotext, when the picture has one. */
  infotext?: string;
  /** Where it is being sent from; the menu hides the tab you are on. */
  source: SendSource;
  /** Keep the seed when applying params (the Browser does; outputs do not). */
  keepSeed?: boolean;
  /** What Validation would make a batch of. Only a Browser picture offers it. */
  batch?: { prompt: string | null; seed: number | null };
}

/** The list, in the order it is always shown. */
const ORDER: { target: SendTarget; label: string }[] = [
  { target: "txt2img", label: "txt2img (settings only)" },
  { target: "img2img", label: "img2img" },
  { target: "inpaint", label: "Inpaint" },
  { target: "sketch", label: "Sketch" },
  { target: "extras", label: "Extras" },
  { target: "tagger", label: "Tagger" },
  { target: "validation", label: "Validation (new batch)" },
  { target: "pnginfo", label: "PNG info" },
];

/**
 * The three tabs that make pictures offer themselves too, and say what that
 * means there: txt2img takes the settings back into its own form, and the two
 * picture tabs take the result as the next source, for another pass over it.
 */
const SELF: Partial<Record<SendTarget, string>> = {
  txt2img: "txt2img (reuse settings)",
  img2img: "img2img (use as source)",
  inpaint: "Inpaint (use as source)",
};

/**
 * Everywhere this picture can go from the tab it is on. A tab that only reads
 * or holds pictures does not offer itself; the three that generate do.
 */
export function sendTargets(
  from: Tab | SendSource,
  hasBatch = false,
): { target: SendTarget; label: string }[] {
  const out: { target: SendTarget; label: string }[] = [];
  for (const entry of ORDER) {
    if (entry.target === "validation" && !hasBatch) continue;
    if (entry.target === from) {
      const own = SELF[entry.target];
      if (own) out.push({ target: entry.target, label: own });
      continue;
    }
    out.push(entry);
  }
  return out;
}

/** Whether the settings travel at all. One setting, read in one place. */
function paramsWanted(): boolean {
  return settingValue("ui.send_to_params") !== false;
}

/**
 * True when the settings stay behind. A picture tab sending to itself is
 * another pass over what it just made, not an import, so only the picture
 * moves and the form stays as you set it a moment ago.
 *
 * Judged by the tab the send is made from, never by `payload.source`.
 */
export function keepsForm(from: Tab, target: SendTarget): boolean {
  return from === target && (target === "img2img" || target === "inpaint");
}

/**
 * The settings to write into a destination's form, or nothing.
 *
 * The seeds are dropped
 * unless the caller says otherwise -- a repaint that reuses the seed of the
 * picture it started from is a coincidence, not a default -- but a picture
 * picked out of the Browser or read in PNG Info is one you want to make again,
 * and reproducing it is the whole point of going there.
 */
async function paramsFor(
  payload: SendPayload,
  target: SendTarget,
): Promise<Record<string, unknown> | undefined> {
  if (!payload.params || keepsForm(tab.peek(), target) || !paramsWanted()) return undefined;
  const read = await payload.params();
  if (!read || !Object.keys(read).length) return undefined;
  return payload.keepSeed ? read : withoutSeeds(read);
}

/** The tabs' own take-this-picture calls, which only a real send needs. */
async function destinations() {
  const [imageinfo, sketch, tagger, pnginfo] = await Promise.all([
    import("../ui/imageinfo"),
    import("../ui/sketch"),
    import("../ui/tagger"),
    import("../ui/pnginfo"),
  ]);
  return {
    applyParams: imageinfo.applyParams,
    sendToSketch: sketch.sendToSketch,
    sendToTagger: tagger.sendToTagger,
    sendToPngInfo: pnginfo.sendToPngInfo,
  };
}

/**
 * Send one picture to one destination.
 *
 * Whatever goes wrong goes to the toast rather than nowhere: a send is one
 * click on a menu that has already closed, so a silent failure looks exactly
 * like a tab that forgot to switch.
 */
export async function send(payload: SendPayload, target: SendTarget): Promise<void> {
  try {
    if (target === "validation") {
      // The prompt and the seed, not the picture: Validation has no source image.
      const prompt = payload.batch?.prompt?.trim();
      if (!prompt) {
        say("warn", "That image has no prompt to send");
        return;
      }
      const from = { prompt, seed: payload.batch?.seed ?? null };
      validationDrafts.value = withBatch(validationDrafts.value, from, validationState.value);
      validationMode.value = "all";
      tab.value = "validation";
      return;
    }

    const to = await destinations();

    if (target === "txt2img") {
      // Nothing of the picture itself travels: txt2img has no source image for
      // it to become. With no settings to read this is only the tab change.
      const params = await paramsFor(payload, "txt2img");
      if (params) to.applyParams(params, "txt2img");
      tab.value = "txt2img";
      return;
    }

    const { dataUrl, name, relative } = await payload.image();

    if (target === "img2img" || target === "inpaint") {
      await loadInitImage(dataUrl, name, target, relative, {
        // Inpaint sending to itself keeps its width, its height and -- when the
        // new picture is the same size -- its mask, so a second pass over the
        // same spot needs no repainting.
        keepSize: tab.peek() === target && target === "inpaint",
        // A send never carries a size into Inpaint: its width and height are
        // whatever they were set to there.
        leaveSize: target === "inpaint",
      });
      const params = await paramsFor(payload, target);
      if (params) {
        to.applyParams(params, target);
        // The infotext holds the pre-hires size; the picture's own size wins.
        if (target !== "inpaint") useInitImageSize(target);
      }
      tab.value = target;
      return;
    }

    if (target === "sketch") {
      // The Sketch tab has no form for a parameter to land in: it carries them
      // untouched, and strips the seeds itself if the sheet is sent on.
      const carried = payload.params ? await payload.params() : undefined;
      await to.sendToSketch(dataUrl, name, carried ?? null);
      return;
    }

    if (target === "extras") {
      await loadExtrasImage(dataUrl, name);
      tab.value = "extras";
      return;
    }

    if (target === "tagger") {
      // Switches the tab itself, the way it did when the Tagger was the only
      // destination that was not a form.
      await to.sendToTagger(dataUrl, name);
      return;
    }

    await to.sendToPngInfo(dataUrl, name);
    tab.value = "pnginfo";
  } catch (error) {
    reportError(error);
  }
}

/**
 * Straight through img2img: the picture and its prompt go over, everything else
 * on that tab stays as it is set, and the job starts. The prompt is the
 * picture's own when it carries one, and the form's otherwise.
 */
export async function sendAndRun(payload: SendPayload): Promise<void> {
  try {
    const to = await destinations();
    const { dataUrl, name, relative } = await payload.image();
    await loadInitImage(dataUrl, name, "img2img", relative);
    const own = payload.params ? await payload.params() : undefined;
    const form = fields.value;
    to.applyParams(
      {
        prompt: typeof own?.prompt === "string" ? own.prompt : form.prompt,
        negative_prompt:
          typeof own?.negative_prompt === "string" ? own.negative_prompt : form.negative_prompt,
      },
      "img2img",
    );
    tab.value = "img2img";
    await generate();
  } catch (error) {
    reportError(error);
  }
}
