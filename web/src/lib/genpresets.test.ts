import { describe, expect, it } from "vitest";
import { DEFAULT_FIELDS, type Fields } from "./fields";
import { DEFAULT_IMG2IMG } from "./img2img";
import { DEFAULT_UPSCALE } from "./upscale";
import { DEFAULT_XYZ } from "./xyz";
import {
  buildSnapshot,
  hasImg2ImgHalf,
  PRESET_TABS,
  readSnapshot,
  type Img2ImgSnapshot,
  type SnapshotInput,
} from "./genpresets";

const fields: Fields = {
  ...DEFAULT_FIELDS,
  prompt: "a lighthouse",
  negative_prompt: "blurry",
  checkpoint: "sdxl.safetensors",
  steps: 34,
  cfg_scale: 7.5,
  width: 832,
  height: 1216,
  seed: 12345,
  clip_skip: 1,
  enable_hr: true,
  hr_scale: 1.5,
};

const upscale = { ...DEFAULT_UPSCALE, enabled: true, upscaling_resize: 3 };

const xyz = {
  ...DEFAULT_XYZ,
  script: "xyz" as const,
  x: { type: "steps", values: "10, 20, 30" },
};

const img2img: Img2ImgSnapshot = {
  params: { ...DEFAULT_IMG2IMG, denoising_strength: 0.42, mask_blur: 9 },
  mode: "inpaint",
  sizeMode: "by",
  scale: 1.75,
};

const input: SnapshotInput = { fields, upscale, xyz, img2img };

describe("buildSnapshot", () => {
  it("freezes a txt2img form and leaves the img2img half out", () => {
    const snap = buildSnapshot("txt2img", input);
    expect(snap.v).toBe(1);
    expect(snap.fields).toEqual(fields);
    expect(snap.upscale).toEqual(upscale);
    expect(snap.xyz).toEqual(xyz);
    expect(snap.img2img).toBeUndefined();
  });

  it("carries the picture half on an img2img preset", () => {
    const snap = buildSnapshot("img2img", input);
    // The tab is the mode: this fixture says "inpaint", and an img2img preset
    // is an img2img preset whatever the caller handed over.
    expect(snap.img2img).toEqual({ ...img2img, mode: "img2img" });
  });

  it("carries it on an Inpaint preset, marked as Inpaint", () => {
    const snap = buildSnapshot("inpaint", input);
    expect(snap.img2img).toEqual({ ...img2img, mode: "inpaint" });
  });

  it("counts both picture tabs among the ones with a preset set", () => {
    expect(PRESET_TABS).toEqual(["txt2img", "img2img", "inpaint"]);
    for (const which of PRESET_TABS) {
      expect(hasImg2ImgHalf(which)).toBe(which !== "txt2img");
    }
  });

  it("fills the img2img half from the defaults when none is given", () => {
    const snap = buildSnapshot("img2img", { fields, upscale, xyz });
    expect(snap.img2img).toEqual({
      params: DEFAULT_IMG2IMG,
      mode: "img2img",
      sizeMode: "to",
      scale: 1,
    });
  });

  it("copies rather than aliases, so later edits cannot reach it", () => {
    const snap = buildSnapshot("img2img", input);
    expect(snap.fields).not.toBe(fields);
    expect(snap.upscale).not.toBe(upscale);
    expect(snap.img2img?.params).not.toBe(img2img.params);
  });

  it("never carries a picture: there is nowhere for one to go", () => {
    const snap = buildSnapshot("img2img", input);
    const text = JSON.stringify(snap);
    expect(text).not.toContain("data:image");
    expect(Object.keys(snap).sort()).toEqual(["fields", "img2img", "upscale", "v", "xyz"]);
    expect(Object.keys(snap.img2img ?? {}).sort()).toEqual([
      "mode",
      "params",
      "scale",
      "sizeMode",
    ]);
  });
});

describe("readSnapshot", () => {
  it("round trips a txt2img preset", () => {
    const snap = buildSnapshot("txt2img", input);
    const back = readSnapshot("txt2img", JSON.parse(JSON.stringify(snap)));
    expect(back).toEqual(snap);
  });

  it("round trips an img2img preset", () => {
    const snap = buildSnapshot("img2img", input);
    const back = readSnapshot("img2img", JSON.parse(JSON.stringify(snap)));
    expect(back).toEqual(snap);
  });

  it("falls back to the stock defaults for anything missing", () => {
    const back = readSnapshot("txt2img", { v: 1, fields: { prompt: "only this" } });
    expect(back.fields).toEqual({ ...DEFAULT_FIELDS, prompt: "only this" });
    expect(back.upscale).toEqual(DEFAULT_UPSCALE);
    expect(back.xyz).toEqual(DEFAULT_XYZ);
  });

  it("reads an empty, missing or nonsense preset as the stock defaults", () => {
    for (const junk of [null, undefined, {}, "a string", 7, []]) {
      const back = readSnapshot("txt2img", junk);
      expect(back.fields).toEqual(DEFAULT_FIELDS);
      expect(back.upscale).toEqual(DEFAULT_UPSCALE);
      expect(back.xyz).toEqual(DEFAULT_XYZ);
    }
  });

  it("drops unknown keys and values of the wrong type", () => {
    const back = readSnapshot("txt2img", {
      fields: { prompt: "kept", steps: "not a number", nonsense: 1 },
      upscale: { enabled: true, upscaler_1: 7 },
    });
    expect(back.fields.prompt).toBe("kept");
    expect(back.fields.steps).toBe(DEFAULT_FIELDS.steps);
    expect("nonsense" in back.fields).toBe(false);
    expect(back.upscale.enabled).toBe(true);
    expect(back.upscale.upscaler_1).toBe(DEFAULT_UPSCALE.upscaler_1);
  });

  it("normalises the img2img half rather than trusting it", () => {
    const back = readSnapshot("img2img", {
      img2img: { mode: "wat", sizeMode: "wat", scale: -3, params: { mask_blur: 2 } },
    });
    expect(back.img2img).toEqual({
      params: { ...DEFAULT_IMG2IMG, mask_blur: 2 },
      mode: "img2img",
      sizeMode: "to",
      scale: 1,
    });
  });

  it("leaves the img2img half off a txt2img read, whatever was stored", () => {
    const back = readSnapshot("txt2img", { img2img: { mode: "inpaint" } });
    expect(back.img2img).toBeUndefined();
  });

  it("reads the picture half back for the Inpaint tab too", () => {
    const back = readSnapshot("inpaint", {
      img2img: { params: { mask_blur: 11 }, sizeMode: "by", scale: 2 },
    });
    expect(back.img2img?.params.mask_blur).toBe(11);
    expect(back.img2img?.sizeMode).toBe("by");
    expect(back.img2img?.scale).toBe(2);
  });

  it("ignores a stored source image", () => {
    const back = readSnapshot("img2img", {
      initImage: { url: "data:image/png;base64,AAAA" },
      mask: "data:image/png;base64,BBBB",
      fields: { prompt: "kept" },
    });
    expect(JSON.stringify(back)).not.toContain("data:image");
    expect(back.fields.prompt).toBe("kept");
  });
});

describe("the two network lists", () => {
  it("fills them in for a preset written before the bar existed", () => {
    const old = { v: 1, fields: { prompt: "a cat", steps: 12 }, upscale: {}, xyz: {} };
    const snapshot = readSnapshot("txt2img", old);
    expect(snapshot.fields.loras).toEqual([]);
    expect(snapshot.fields.embeddings).toEqual([]);
    expect(snapshot.fields.prompt).toBe("a cat");
  });

  it("rebuilds an entry rather than trusting what was stored", () => {
    const snapshot = readSnapshot("txt2img", {
      fields: {
        loras: [
          { name: "a.safetensors", stem: "a", weight: 0.8, activation: "trig" },
          { stem: "b", weight: "heavy" },
          "nonsense",
          { weight: 1 },
        ],
        embeddings: [{ name: "bad.pt", stem: "bad", negative: "yes" }],
      },
    });
    expect(snapshot.fields.loras).toEqual([
      { name: "a.safetensors", stem: "a", weight: 0.8, activation: "trig" },
      { name: "b", stem: "b", weight: 1 },
    ]);
    expect(snapshot.fields.embeddings).toEqual([
      { name: "bad.pt", stem: "bad", negative: false },
    ]);
  });

  it("drops a list that is not a list", () => {
    const snapshot = readSnapshot("txt2img", { fields: { loras: { a: 1 }, embeddings: 7 } });
    expect(snapshot.fields.loras).toEqual([]);
    expect(snapshot.fields.embeddings).toEqual([]);
  });

  it("copies the entries out of the form rather than sharing them", () => {
    const held = { name: "a.safetensors", stem: "a", weight: 0.8 };
    const snapshot = buildSnapshot("txt2img", {
      ...input,
      fields: { ...fields, loras: [held] },
    });
    snapshot.fields.loras[0].weight = 0.1;
    expect(held.weight).toBe(0.8);
  });
});

describe("prompt box heights", () => {
  it("round-trips the heights it was handed", () => {
    const snap = buildSnapshot("txt2img", {
      ...input,
      ui: { promptHeights: { prompt: 180, negative_prompt: 96 } },
    });
    expect(snap.ui).toEqual({ promptHeights: { prompt: 180, negative_prompt: 96 } });
    const read = readSnapshot("txt2img", JSON.parse(JSON.stringify(snap)));
    expect(read.ui).toEqual({ promptHeights: { prompt: 180, negative_prompt: 96 } });
    // `v` is unchanged: an older build reads this preset the way it always did
    expect(read.v).toBe(1);
  });

  it("writes nothing when no box was ever dragged", () => {
    expect(buildSnapshot("txt2img", input).ui).toBeUndefined();
    expect(buildSnapshot("txt2img", { ...input, ui: { promptHeights: {} } }).ui).toBeUndefined();
  });

  it("says nothing about the boxes when a preset has no ui block", () => {
    expect(readSnapshot("txt2img", { fields: { prompt: "a cat" } }).ui).toBeUndefined();
    expect(readSnapshot("txt2img", { ui: 7 }).ui).toBeUndefined();
    expect(readSnapshot("txt2img", { ui: { promptHeights: {} } }).ui).toBeUndefined();
  });

  it("drops a height that is not a number and pulls a wild one into range", () => {
    expect(
      readSnapshot("txt2img", { ui: { promptHeights: { prompt: "tall", negative_prompt: null } } })
        .ui,
    ).toBeUndefined();
    expect(
      readSnapshot("txt2img", {
        ui: { promptHeights: { prompt: Number.NaN, negative_prompt: 240.4 } },
      }).ui,
    ).toEqual({ promptHeights: { negative_prompt: 240 } });
    expect(
      readSnapshot("txt2img", { ui: { promptHeights: { prompt: 5, negative_prompt: 99999 } } }).ui,
    ).toEqual({ promptHeights: { prompt: 40, negative_prompt: 1200 } });
  });

  it("keeps one box's height off the other tab's preset", () => {
    const snap = buildSnapshot("img2img", {
      ...input,
      ui: { promptHeights: { prompt: 300 } },
    });
    expect(snap.ui).toEqual({ promptHeights: { prompt: 300 } });
    expect(snap.img2img).toBeDefined();
  });
});
