import { describe, expect, it } from "vitest";
import { buildTxt2ImgBody, DEFAULT_FIELDS, DEFAULT_SEED, seedOf } from "./fields";
import { DEFAULT_UPSCALE } from "./upscale";

describe("buildTxt2ImgBody", () => {
  it("carries the whole form over", () => {
    const fields = { ...DEFAULT_FIELDS, prompt: "a cat", steps: 28 };
    const body = buildTxt2ImgBody(fields, { showRescaleCfg: true });
    expect(body.prompt).toBe("a cat");
    expect(body.steps).toBe(28);
    expect(body.enable_hr).toBe(false);
  });

  it("zeroes Rescale CFG while the control is hidden", () => {
    const body = buildTxt2ImgBody({ ...DEFAULT_FIELDS, rescale_cfg: 0.7 });
    expect(body.rescale_cfg).toBe(0);
  });

  it("sends Rescale CFG as set once the control is shown", () => {
    const body = buildTxt2ImgBody({ ...DEFAULT_FIELDS, rescale_cfg: 0.7 }, { showRescaleCfg: true });
    expect(body.rescale_cfg).toBe(0.7);
  });

  it("does not mutate the form it was given", () => {
    const fields = { ...DEFAULT_FIELDS, rescale_cfg: 0.7 };
    buildTxt2ImgBody(fields);
    expect(fields.rescale_cfg).toBe(0.7);
  });

  it("carries no upscale block when the caller passes none", () => {
    expect(buildTxt2ImgBody(DEFAULT_FIELDS).upscale).toBeUndefined();
  });

  it("nests the upscale block whole, switch and all, while it is off", () => {
    const body = buildTxt2ImgBody(DEFAULT_FIELDS, { upscale: DEFAULT_UPSCALE });
    expect(body.upscale).toEqual({
      enabled: false,
      resize_mode: 0,
      upscaling_resize: 2,
      max_side: 0,
      upscaling_resize_w: 1024,
      upscaling_resize_h: 1024,
      upscaling_crop: true,
      upscaler_1: "Lanczos",
      upscaler_2: "None",
      extras_upscaler_2_visibility: 0,
    });
  });

  it("sends the block the tab handed it, not a default", () => {
    const body = buildTxt2ImgBody(DEFAULT_FIELDS, {
      upscale: { ...DEFAULT_UPSCALE, enabled: true, upscaling_resize: 3, max_side: 2048 },
    });
    const upscale = body.upscale as Record<string, unknown>;
    expect(upscale.enabled).toBe(true);
    expect(upscale.upscaling_resize).toBe(3);
    expect(upscale.max_side).toBe(2048);
  });

  it("keeps the upscale block off the top level, where it would clash", () => {
    const body = buildTxt2ImgBody(DEFAULT_FIELDS, { upscale: DEFAULT_UPSCALE });
    expect(body.resize_mode).toBeUndefined();
    expect(body.upscaling_resize).toBeUndefined();
    expect(body.upscaler_1).toBeUndefined();
  });
});

describe("the seed group", () => {
  it("defaults to a random seed", () => {
    expect(DEFAULT_SEED.seed).toBe(-1);
    expect(DEFAULT_SEED.subseed).toBe(-1);
    expect(DEFAULT_SEED.subseed_strength).toBe(0);
  });

  it("lifts exactly the seed keys out of a form", () => {
    const fields = { ...DEFAULT_FIELDS, seed: 9, subseed: 8, prompt: "x" };
    expect(seedOf(fields)).toEqual({
      seed: 9,
      subseed: 8,
      subseed_strength: 0,
      seed_resize_from_w: 0,
      seed_resize_from_h: 0,
    });
  });
});

describe("the bar, folded into a body", () => {
  it("writes the tags and sends neither list", () => {
    const body = buildTxt2ImgBody({
      ...DEFAULT_FIELDS,
      prompt: "a cat",
      loras: [{ name: "a.safetensors", stem: "a", weight: 0.8 }],
      embeddings: [{ name: "bad.pt", stem: "bad", negative: true }],
    });
    expect(body.prompt).toBe("a cat <lora:a:0.8>");
    expect(body.negative_prompt).toBe("bad");
    expect(body.loras).toBeUndefined();
    expect(body.embeddings).toBeUndefined();
  });

  it("leaves the form's own prompt untouched", () => {
    const fields = {
      ...DEFAULT_FIELDS,
      prompt: "a cat",
      loras: [{ name: "a.safetensors", stem: "a", weight: 0.8 }],
    };
    buildTxt2ImgBody(fields);
    expect(fields.prompt).toBe("a cat");
  });
});
