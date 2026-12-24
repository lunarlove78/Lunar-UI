/**
 * What the Inpaint tab owns, and what it must never share with img2img.
 *
 * Inpaint is a main tab rather than an img2img sub-tab, which means a whole
 * form, a whole gallery and -- the part that is easy to get wrong silently --
 * its own source picture. Loading an image on one tab used to replace the
 * other's, because there was only ever one. These pin down that it does not.
 *
 * The store is signals and plain functions, so this runs without a browser.
 * Only `probeSize` needs one, for the natural size of a data URL, so `Image`
 * is stubbed with something that reads the size out of the URL itself.
 */

import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { api, type ModelsResponse } from "./api";
import { currentMask, maskCanvas, resetMask } from "./mask";
import { DEFAULT_IMG2IMG } from "./img2img";
import { galleryTabOf } from "./arrows";
import { emptyOutputs } from "./outputs";
import { PRESET_TABS } from "./genpresets";
import { NO_JOBS, noteJob } from "./jobqueue";
import { DEFAULT_FIELDS } from "./fields";
import { paramsToFields } from "./infotext";
import {
  GEN_TABS,
  applyFieldPatch,
  applyJob,
  checkpointOptions,
  checkpoints,
  currentModel,
  diffusionModels,
  loadModels,
  needsTextEncoder,
  pickCheckpoint,
  textEncoderOptions,
  textEncoders,
  clearInitImage,
  fields,
  fieldsTab,
  genTab,
  jobTab,
  jobs,
  loadInitImage,
  noteQueueCleared,
  noteRunning,
  queued,
  running,
  runningTab,
  setField,
  setImg2ImgParam,
  setImg2ImgScale,
  setImg2ImgSizeMode,
  snapshotTab,
  tab,
  tabFields,
  tabImg2ImgParams,
  tabInitImage,
  tabScale,
  tabSizeMode,
  waiting,
  xyzAvailable,
} from "./store";

/** A data URL that carries its own size, so the stub has something to read. */
function url(width: number, height: number): string {
  return `data:image/png;base64,AAAA#${width}x${height}`;
}

class FakeImage {
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  naturalWidth = 0;
  naturalHeight = 0;

  set src(value: string) {
    const found = /#(\d+)x(\d+)$/.exec(value);
    this.naturalWidth = found ? Number(found[1]) : 1;
    this.naturalHeight = found ? Number(found[2]) : 1;
    queueMicrotask(() => this.onload?.());
  }
}

beforeAll(() => {
  (globalThis as unknown as { Image: unknown }).Image = FakeImage;
});

beforeEach(() => {
  tab.value = "txt2img";
  for (const which of ["img2img", "inpaint"] as const) {
    tabInitImage[which].value = null;
    tabImg2ImgParams[which].value = { ...DEFAULT_IMG2IMG };
    tabSizeMode[which].value = "to";
    tabScale[which].value = 1;
  }
});

describe("the two source pictures", () => {
  it("are separate: loading one leaves the other alone", async () => {
    await loadInitImage(url(64, 48), "wide.png", "img2img");
    await loadInitImage(url(100, 200), "tall.png", "inpaint");

    expect(tabInitImage.img2img.value).toMatchObject({
      name: "wide.png",
      width: 64,
      height: 48,
    });
    expect(tabInitImage.inpaint.value).toMatchObject({
      name: "tall.png",
      width: 100,
      height: 200,
    });
  });

  it("goes to the tab in view when no target is named", async () => {
    tab.value = "inpaint";
    await loadInitImage(url(10, 10), "painted.png");
    expect(tabInitImage.inpaint.value?.name).toBe("painted.png");
    expect(tabInitImage.img2img.value).toBeNull();

    tab.value = "img2img";
    await loadInitImage(url(20, 20), "plain.png");
    expect(tabInitImage.img2img.value?.name).toBe("plain.png");
    // the one loaded a moment ago is still there
    expect(tabInitImage.inpaint.value?.name).toBe("painted.png");
  });

  it("falls back to img2img from a tab that has no picture of its own", async () => {
    tab.value = "pnginfo";
    await loadInitImage(url(8, 8), "sent.png");
    expect(tabInitImage.img2img.value?.name).toBe("sent.png");
    expect(tabInitImage.inpaint.value).toBeNull();
  });

  it("keeps Inpaint's width and height when Inpaint sends to itself", async () => {
    await loadInitImage(url(640, 384), "first.png", "inpaint");
    expect(tabFields.inpaint.value.width).toBe(640);
    expect(tabFields.inpaint.value.height).toBe(384);

    await loadInitImage(url(512, 768), "again.png", "inpaint", undefined, { keepSize: true });
    expect(tabInitImage.inpaint.value?.name).toBe("again.png");
    expect(tabFields.inpaint.value.width).toBe(640);
    expect(tabFields.inpaint.value.height).toBe(384);
  });

  it("leaves Inpaint's width and height alone on a send from elsewhere", async () => {
    await loadInitImage(url(640, 384), "first.png", "inpaint");
    await loadInitImage(url(512, 768), "sent.png", "inpaint", undefined, { leaveSize: true });
    expect(tabInitImage.inpaint.value?.name).toBe("sent.png");
    expect(tabFields.inpaint.value.width).toBe(640);
    expect(tabFields.inpaint.value.height).toBe(384);
  });

  it("still takes the size from the picture when img2img sends to itself", async () => {
    await loadInitImage(url(640, 384), "first.png", "img2img");
    await loadInitImage(url(512, 768), "again.png", "img2img");
    expect(tabFields.img2img.value.width).toBe(512);
    expect(tabFields.img2img.value.height).toBe(768);
  });

  it("clears one without clearing the other", async () => {
    await loadInitImage(url(64, 48), "a.png", "img2img");
    await loadInitImage(url(64, 48), "b.png", "inpaint");
    clearInitImage("inpaint");
    expect(tabInitImage.inpaint.value).toBeNull();
    expect(tabInitImage.img2img.value?.name).toBe("a.png");
  });
});

/**
 * The mask is one offscreen canvas, so it needs a `document` to be made at
 * all. Only its width and height are read here, which a stub can carry.
 */
describe("the mask that goes with the Inpaint picture", () => {
  beforeEach(() => {
    (globalThis as unknown as { document: unknown }).document = {
      createElement: () => ({ width: 0, height: 0, getContext: () => null }),
    };
    resetMask();
  });
  afterEach(() => {
    resetMask();
    delete (globalThis as unknown as { document?: unknown }).document;
  });

  it("survives Inpaint sending to itself at the same size", async () => {
    await loadInitImage(url(640, 384), "first.png", "inpaint");
    const painted = maskCanvas(640, 384);

    await loadInitImage(url(640, 384), "again.png", "inpaint", undefined, { keepSize: true });
    expect(currentMask()).toBe(painted);
  });

  it("goes when the picture comes back a different size", async () => {
    await loadInitImage(url(640, 384), "first.png", "inpaint");
    maskCanvas(640, 384);

    await loadInitImage(url(512, 768), "again.png", "inpaint", undefined, { keepSize: true });
    expect(currentMask()).toBeNull();
  });

  it("goes on any other load, whatever the size", async () => {
    await loadInitImage(url(640, 384), "first.png", "inpaint");
    maskCanvas(640, 384);

    await loadInitImage(url(640, 384), "dropped.png", "inpaint");
    expect(currentMask()).toBeNull();
  });
});

describe("the knobs", () => {
  it("keeps the inpaint-only settings off img2img", () => {
    setImg2ImgParam("mask_blur", 31, "inpaint");
    setImg2ImgParam("inpainting_fill", 2, "inpaint");
    expect(tabImg2ImgParams.inpaint.value.mask_blur).toBe(31);
    expect(tabImg2ImgParams.img2img.value.mask_blur).toBe(DEFAULT_IMG2IMG.mask_blur);
    expect(tabImg2ImgParams.img2img.value.inpainting_fill).toBe(
      DEFAULT_IMG2IMG.inpainting_fill,
    );
  });

  it("keeps denoising, size mode and scale per tab", () => {
    setImg2ImgParam("denoising_strength", 0.2, "inpaint");
    setImg2ImgSizeMode("by", "inpaint");
    setImg2ImgScale(2.5, "inpaint");

    expect(tabImg2ImgParams.img2img.value.denoising_strength).toBe(
      DEFAULT_IMG2IMG.denoising_strength,
    );
    expect(tabSizeMode.img2img.value).toBe("to");
    expect(tabScale.img2img.value).toBe(1);
  });

  it("starts Inpaint on the same numbers img2img starts on", () => {
    expect(tabImg2ImgParams.inpaint.value).toEqual(tabImg2ImgParams.img2img.value);
  });
});

describe("the form", () => {
  it("is Inpaint's own, and the shared controls edit it while it is in view", () => {
    tab.value = "inpaint";
    expect(fieldsTab.value).toBe("inpaint");
    setField("steps", 7);
    expect(tabFields.inpaint.value.steps).toBe(7);
    expect(tabFields.img2img.value.steps).not.toBe(7);
  });

  it("counts Inpaint among the tabs that own one", () => {
    expect(GEN_TABS).toContain("inpaint");
    expect(PRESET_TABS).toContain("inpaint");
  });

  it("saves a preset with the picture half, marked as Inpaint", () => {
    setImg2ImgParam("mask_blur", 12, "inpaint");
    const snap = snapshotTab("inpaint");
    expect(snap.img2img?.mode).toBe("inpaint");
    expect(snap.img2img?.params.mask_blur).toBe(12);
  });
});

/**
 * PNG Info sends from a tab that owns no form, so `fieldsTab` there is whatever
 * generation tab was last in view -- NOT the destination. The seed is the one
 * field this can lose silently, because every other field is shared: these pin
 * down that a named target takes the seed with it.
 */
describe("an imported seed", () => {
  const LISTS = { samplers: [], schedulers: [], checkpoints: [] };

  it("lands on the tab the send names, not the tab in view", () => {
    tab.value = "pnginfo";
    expect(fieldsTab.value).toBe("txt2img");

    const patch = paramsToFields({ seed: 4242, subseed: 7, steps: 28 }, LISTS);
    expect(patch.seed).toBe(4242);
    applyFieldPatch(patch, "inpaint");

    expect(tabFields.inpaint.value.seed).toBe(4242);
    expect(tabFields.inpaint.value.subseed).toBe(7);
    expect(tabFields.txt2img.value.seed).toBe(DEFAULT_FIELDS.seed);
  });

  it("still lands on the tab in view when the send names none", () => {
    tab.value = "img2img";
    applyFieldPatch(paramsToFields({ seed: 99 }, LISTS));

    expect(tabFields.img2img.value.seed).toBe(99);
    expect(tabFields.txt2img.value.seed).toBe(DEFAULT_FIELDS.seed);
  });
});

describe("where the results land", () => {
  it("gives Inpaint a bucket of its own", () => {
    expect(Object.keys(emptyOutputs())).toContain("inpaint");
  });

  it("routes the tab in view to that bucket", () => {
    tab.value = "inpaint";
    expect(genTab.value).toBe("inpaint");
    expect(galleryTabOf(tab.value)).toBe("inpaint");

    tab.value = "img2img";
    expect(genTab.value).toBe("img2img");
  });
});

describe("the queue", () => {
  beforeEach(() => {
    jobs.value = NO_JOBS;
    queued.value = 0;
    jobTab.value = "txt2img";
  });

  it("makes the tab whose job is on the worker the only busy one", () => {
    jobs.value = noteJob(NO_JOBS, "a", "img2img");
    queued.value = 1;
    noteRunning("a");

    expect(running.value).toBe(true);
    expect(runningTab.value).toBe("img2img");
    expect(jobTab.value).toBe("img2img");
    expect(waiting.value).toBe(0);
  });

  it("counts the jobs waiting behind it", () => {
    jobs.value = noteJob(noteJob(NO_JOBS, "a", "txt2img"), "b", "inpaint");
    queued.value = 2;
    noteRunning("a");
    expect(waiting.value).toBe(1);
  });

  it("stays busy until the last queued job is gone", () => {
    jobs.value = noteJob(noteJob(NO_JOBS, "a", "txt2img"), "b", "inpaint");
    queued.value = 2;
    noteRunning("a");

    // the first job finishes; the second has not started yet
    queued.value = 1;
    applyJob({ id: "a", kind: "txt2img", status: "completed", result: null });
    expect(running.value).toBe(true);
    expect(runningTab.value).toBeNull();

    // it starts, and the readouts move to the tab that posted it
    noteRunning("b");
    expect(runningTab.value).toBe("inpaint");

    queued.value = 0;
    applyJob({ id: "b", kind: "txt2img", status: "completed", result: null });
    expect(running.value).toBe(false);
    expect(runningTab.value).toBeNull();
  });

  it("keeps the running job when the waiting ones are dropped", () => {
    jobs.value = noteJob(noteJob(NO_JOBS, "a", "txt2img"), "b", "inpaint");
    queued.value = 2;
    noteRunning("a");

    noteQueueCleared();
    expect(queued.value).toBe(1);
    expect(running.value).toBe(true);
    expect(runningTab.value).toBe("txt2img");
    expect(waiting.value).toBe(0);
  });
});

describe("the script block", () => {
  it("is offered on the two tabs the backend can plot, and not on Inpaint", () => {
    tab.value = "txt2img";
    expect(xyzAvailable.value).toBe(true);
    tab.value = "img2img";
    expect(xyzAvailable.value).toBe(true);
    tab.value = "inpaint";
    expect(xyzAvailable.value).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// picking a model does not load one
// ---------------------------------------------------------------------------
describe("picking a checkpoint", () => {
  beforeEach(() => {
    checkpoints.value = ["sdxl.safetensors", "pony.safetensors"];
    diffusionModels.value = ["anima.safetensors"];
    textEncoders.value = ["qwen3.safetensors"];
    currentModel.value = null;
    for (const which of GEN_TABS) setField("checkpoint", null, which);
  });

  it("only remembers it: nothing is loaded until a job runs", () => {
    const spy = vi.spyOn(api, "setCheckpoint");
    pickCheckpoint("pony.safetensors");
    expect(tabFields.txt2img.value.checkpoint).toBe("pony.safetensors");
    expect(spy).not.toHaveBeenCalled();
    // and the top bar still shows what is really resident, which is nothing
    expect(currentModel.value).toBeNull();
    spy.mockRestore();
  });

  it("is per tab: the other tabs keep the model they were naming", () => {
    setField("checkpoint", "sdxl.safetensors", "inpaint");
    pickCheckpoint("pony.safetensors");
    expect(tabFields.inpaint.value.checkpoint).toBe("sdxl.safetensors");
  });

  it("ignores an empty pick rather than blanking the field", () => {
    setField("checkpoint", "sdxl.safetensors");
    pickCheckpoint("");
    expect(tabFields.txt2img.value.checkpoint).toBe("sdxl.safetensors");
  });

  it("offers checkpoints and then diffusion models, told apart", () => {
    const options = checkpointOptions.value;
    expect(options.map((item) => item.id)).toEqual([
      "sdxl.safetensors",
      "pony.safetensors",
      "diffusion_models/anima.safetensors",
    ]);
    expect(options[2].label).toContain("diffusion model");
  });

  it("asks for a text encoder only when a diffusion model is named", () => {
    pickCheckpoint("sdxl.safetensors");
    expect(needsTextEncoder.value).toBe(false);
    pickCheckpoint("diffusion_models/anima.safetensors");
    expect(needsTextEncoder.value).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// the text encoder field
//
// A checkpoint carries its own, so the field stays empty for one. Filling it in
// regardless is what used to reload the model before every generation: the
// backend stored no encoder for a checkpoint, so the identity it compared
// against never matched the one the job asked for.
// ---------------------------------------------------------------------------
describe("the text encoder field", () => {
  beforeEach(() => {
    checkpoints.value = ["sdxl.safetensors"];
    diffusionModels.value = ["anima.safetensors"];
    textEncoders.value = ["qwen3.safetensors", "clip-l.safetensors"];
    for (const which of GEN_TABS) {
      setField("checkpoint", null, which);
      setField("text_encoder", "", which);
    }
  });

  const answer = (overrides: Partial<ModelsResponse> = {}) =>
    ({
      checkpoints: ["sdxl.safetensors"],
      diffusion_models: ["anima.safetensors"],
      text_encoders: ["qwen3.safetensors"],
      vae: ["Automatic"],
      loras: [],
      embeddings: [],
      upscalers: [],
      current: null,
      ...overrides,
    }) as ModelsResponse;

  it("is left empty for a checkpoint, however many times models are loaded", async () => {
    const spy = vi.spyOn(api, "models").mockResolvedValue(answer());
    await loadModels();
    // the fallback model is the first checkpoint, which carries its own encoder
    expect(tabFields.txt2img.value.checkpoint).toBe("sdxl.safetensors");
    expect(tabFields.txt2img.value.text_encoder).toBe("");
    await loadModels();
    expect(tabFields.txt2img.value.text_encoder).toBe("");
    spy.mockRestore();
  });

  it("is filled in for a diffusion model, which cannot run without one", async () => {
    for (const which of GEN_TABS) {
      setField("checkpoint", "diffusion_models/anima.safetensors", which);
    }
    const spy = vi.spyOn(api, "models").mockResolvedValue(answer());
    await loadModels();
    expect(tabFields.txt2img.value.text_encoder).toBe("qwen3.safetensors");
    spy.mockRestore();
  });

  it("takes the first encoder when a diffusion model is picked with none named", () => {
    pickCheckpoint("sdxl.safetensors");
    expect(fields.value.text_encoder).toBe("");
    pickCheckpoint("diffusion_models/anima.safetensors");
    expect(fields.value.text_encoder).toBe("qwen3.safetensors");
  });

  it("keeps the encoder already named when switching between diffusion models", () => {
    pickCheckpoint("diffusion_models/anima.safetensors");
    setField("text_encoder", "clip-l.safetensors");
    pickCheckpoint("diffusion_models/anima.safetensors");
    expect(fields.value.text_encoder).toBe("clip-l.safetensors");
  });

  it("clears it again on the way back to a checkpoint", () => {
    pickCheckpoint("diffusion_models/anima.safetensors");
    expect(fields.value.text_encoder).toBe("qwen3.safetensors");
    pickCheckpoint("sdxl.safetensors");
    expect(fields.value.text_encoder).toBe("");
  });

  it("leaves an override on a checkpoint alone", () => {
    pickCheckpoint("sdxl.safetensors");
    setField("text_encoder", "clip-l.safetensors");
    pickCheckpoint("sdxl.safetensors");
    expect(fields.value.text_encoder).toBe("clip-l.safetensors");
  });

  it("offers 'Built-in' to a checkpoint and not to a diffusion model", () => {
    pickCheckpoint("sdxl.safetensors");
    expect(textEncoderOptions.value[0]).toEqual({ id: "", label: "Built-in" });
    pickCheckpoint("diffusion_models/anima.safetensors");
    expect(textEncoderOptions.value.map((item) => item.id)).toEqual([
      "qwen3.safetensors",
      "clip-l.safetensors",
    ]);
  });
});
