import { describe, expect, it } from "vitest";
import { DEFAULT_FIELDS } from "./fields";
import { buildImg2ImgBody, DEFAULT_IMG2IMG, type Img2ImgParams } from "./img2img";
import { DEFAULT_UPSCALE } from "./upscale";

const FIELDS = { ...DEFAULT_FIELDS, prompt: "a cat", steps: 28, width: 832 };
const PARAMS: Img2ImgParams = {
  ...DEFAULT_IMG2IMG,
  denoising_strength: 0.42,
  resize_mode: 2,
  mask_blur: 12,
  inpainting_mask_invert: true,
  inpainting_fill: 3,
  inpaint_full_res: true,
  inpaint_full_res_padding: 96,
};

const INIT = "data:image/png;base64,AAAA";
const MASK = "data:image/png;base64,BBBB";

const INPAINT_KEYS = [
  "mask",
  "mask_blur",
  "inpainting_mask_invert",
  "inpainting_fill",
  "inpaint_full_res",
  "inpaint_full_res_padding",
];

describe("buildImg2ImgBody", () => {
  it("carries the whole shared form over, unchanged", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, { mode: "img2img", initImage: INIT });
    expect(body.prompt).toBe("a cat");
    expect(body.steps).toBe(28);
    expect(body.width).toBe(832);
    expect(body.sampler).toBe(DEFAULT_FIELDS.sampler);
    expect(body.batch_count).toBe(DEFAULT_FIELDS.batch_count);
  });

  it("adds the picture and the two img2img knobs", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, { mode: "img2img", initImage: INIT });
    expect(body.init_image).toBe(INIT);
    expect(body.denoising_strength).toBe(0.42);
    expect(body.resize_mode).toBe(2);
  });

  it("sends no inpaint field on the img2img sub-tab, even if a mask is handed in", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, {
      mode: "img2img",
      initImage: INIT,
      mask: MASK,
    });
    for (const key of INPAINT_KEYS) expect(body).not.toHaveProperty(key);
  });

  it("sends the mask and every inpaint field on the Inpaint sub-tab", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, {
      mode: "inpaint",
      initImage: INIT,
      mask: MASK,
    });
    expect(body.mask).toBe(MASK);
    expect(body.mask_blur).toBe(12);
    expect(body.inpainting_mask_invert).toBe(true);
    expect(body.inpainting_fill).toBe(3);
    expect(body.inpaint_full_res).toBe(true);
    expect(body.inpaint_full_res_padding).toBe(96);
    // the img2img pair still travels: inpainting is img2img with a stencil
    expect(body.denoising_strength).toBe(0.42);
    expect(body.resize_mode).toBe(2);
  });

  it.each([
    ["null", null],
    ["undefined", undefined],
    ["empty", ""],
    ["blank", "   "],
  ])("omits the mask entirely when it is %s, making the job plain img2img", (_name, mask) => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, {
      mode: "inpaint",
      initImage: INIT,
      mask: mask as string | null | undefined,
    });
    for (const key of INPAINT_KEYS) expect(body).not.toHaveProperty(key);
    expect(body.init_image).toBe(INIT);
    expect(body.denoising_strength).toBe(0.42);
  });

  it("trims a mask that arrived with whitespace around it", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, {
      mode: "inpaint",
      initImage: INIT,
      mask: `\n${MASK}\n`,
    });
    expect(body.mask).toBe(MASK);
  });

  it("uses the defaults the plan asked for when nothing has been touched", () => {
    expect(DEFAULT_IMG2IMG.denoising_strength).toBe(0.75);
    expect(DEFAULT_IMG2IMG.resize_mode).toBe(0);
    expect(DEFAULT_IMG2IMG.mask_blur).toBe(4);
    expect(DEFAULT_IMG2IMG.inpainting_fill).toBe(1);
    expect(DEFAULT_IMG2IMG.inpaint_full_res).toBe(false);
    expect(DEFAULT_IMG2IMG.inpaint_full_res_padding).toBe(32);
    expect(DEFAULT_IMG2IMG.inpainting_mask_invert).toBe(false);
  });

  it("does not mutate what it was given", () => {
    const fields = { ...FIELDS };
    const params = { ...PARAMS };
    buildImg2ImgBody(fields, params, { mode: "inpaint", initImage: INIT, mask: MASK });
    expect(fields).toEqual(FIELDS);
    expect(params).toEqual(PARAMS);
  });
});

describe("buildImg2ImgBody: what img2img does not share with txt2img", () => {
  const SEED = {
    seed: 4242,
    subseed: 7,
    subseed_strength: 0.3,
    seed_resize_from_w: 64,
    seed_resize_from_h: 128,
  };

  it("sends img2img's own seed group, not the one in the shared form", () => {
    const fields = { ...FIELDS, seed: 111, subseed: 222, subseed_strength: 0.9 };
    const body = buildImg2ImgBody(fields, PARAMS, {
      mode: "img2img",
      initImage: INIT,
      seed: SEED,
    });
    expect(body.seed).toBe(4242);
    expect(body.subseed).toBe(7);
    expect(body.subseed_strength).toBe(0.3);
    expect(body.seed_resize_from_w).toBe(64);
    expect(body.seed_resize_from_h).toBe(128);
  });

  it("falls back to the form's seed when none is handed in", () => {
    const body = buildImg2ImgBody({ ...FIELDS, seed: 5 }, PARAMS, {
      mode: "img2img",
      initImage: INIT,
    });
    expect(body.seed).toBe(5);
  });

  it("sends no hires key at all, whatever the txt2img tab left enabled", () => {
    const fields = { ...FIELDS, enable_hr: true, hr_scale: 2, hr_upscaler: "Latent" };
    const body = buildImg2ImgBody(fields, PARAMS, { mode: "img2img", initImage: INIT });
    for (const key of Object.keys(body)) expect(key.startsWith("hr_")).toBe(false);
    expect(body).not.toHaveProperty("enable_hr");
  });

  it("zeroes Rescale CFG while the control is hidden", () => {
    const fields = { ...FIELDS, rescale_cfg: 0.7 };
    const body = buildImg2ImgBody(fields, PARAMS, { mode: "img2img", initImage: INIT });
    expect(body.rescale_cfg).toBe(0);
  });

  it("sends Rescale CFG as set once the control is shown", () => {
    const fields = { ...FIELDS, rescale_cfg: 0.7 };
    const body = buildImg2ImgBody(fields, PARAMS, {
      mode: "img2img",
      initImage: INIT,
      showRescaleCfg: true,
    });
    expect(body.rescale_cfg).toBe(0.7);
  });

  it("sends the computed width and height when Resize by decided them", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, {
      mode: "img2img",
      initImage: INIT,
      size: { width: 1216, height: 832 },
    });
    expect(body.width).toBe(1216);
    expect(body.height).toBe(832);
  });

  it("keeps the shared width and height when Resize to is in charge", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, {
      mode: "img2img",
      initImage: INIT,
      size: null,
    });
    expect(body.width).toBe(832);
    expect(body.height).toBe(DEFAULT_FIELDS.height);
  });
});

describe("the upscale block on img2img", () => {
  it("travels nested, whole, when the tab hands one over", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, {
      mode: "img2img",
      initImage: INIT,
      upscale: { ...DEFAULT_UPSCALE, enabled: true, upscaler_1: "Nearest" },
    });
    const upscale = body.upscale as Record<string, unknown>;
    expect(upscale.enabled).toBe(true);
    expect(upscale.upscaler_1).toBe("Nearest");
  });

  it("is absent when the tab hands none over", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, { mode: "img2img", initImage: INIT });
    expect(body.upscale).toBeUndefined();
  });

  /**
   * img2img's own resize_mode is 0-2 and says what to do with a source that
   * does not match the target; the upscale pass's is 0-1 and says whether it
   * is scaling by a factor or to a size. Two different numbers under one name,
   * which is exactly the kind of thing that silently overwrites.
   */
  it("keeps its own resize_mode clear of the upscale pass's", () => {
    const body = buildImg2ImgBody(FIELDS, PARAMS, {
      mode: "img2img",
      initImage: INIT,
      upscale: { ...DEFAULT_UPSCALE, enabled: true, resize_mode: 1 },
    });
    expect(body.resize_mode).toBe(2);
    expect((body.upscale as Record<string, unknown>).resize_mode).toBe(1);
  });
});
