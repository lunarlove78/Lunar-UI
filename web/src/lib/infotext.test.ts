import { describe, expect, it } from "vitest";
import { paramsToFields, resolveFile, resolveNamed, splitInfotext, withoutSeeds } from "./infotext";

const lists = {
  samplers: [
    { id: "euler", label: "Euler" },
    { id: "dpmpp_2m", label: "DPM++ 2M" },
  ],
  schedulers: [
    { id: "normal", label: "Normal" },
    { id: "karras", label: "Karras" },
  ],
  checkpoints: ["sdxl/juggernautXL_v9.safetensors", "pony.safetensors"],
};

describe("resolveNamed", () => {
  it("accepts a display name or an id", () => {
    expect(resolveNamed("DPM++ 2M", lists.samplers)).toBe("dpmpp_2m");
    expect(resolveNamed("dpmpp_2m", lists.samplers)).toBe("dpmpp_2m");
    expect(resolveNamed("  karras ", lists.schedulers)).toBe("karras");
  });

  it("drops a name nothing matches rather than sending it on", () => {
    expect(resolveNamed("Restart", lists.samplers)).toBeNull();
    expect(resolveNamed("", lists.samplers)).toBeNull();
  });
});

describe("resolveFile", () => {
  it("matches on the full path, the stem, or the bare file name", () => {
    expect(resolveFile("sdxl/juggernautXL_v9.safetensors", lists.checkpoints)).toBe(
      "sdxl/juggernautXL_v9.safetensors",
    );
    expect(resolveFile("sdxl/juggernautXL_v9", lists.checkpoints)).toBe(
      "sdxl/juggernautXL_v9.safetensors",
    );
    expect(resolveFile("juggernautXL_v9", lists.checkpoints)).toBe(
      "sdxl/juggernautXL_v9.safetensors",
    );
    expect(resolveFile("nothing-here", lists.checkpoints)).toBeNull();
  });
});

describe("paramsToFields", () => {
  it("renames the engine's vocabulary to the request's", () => {
    const out = paramsToFields(
      {
        prompt: "a cat",
        negative_prompt: "blurry",
        steps: 28,
        sampler: "DPM++ 2M",
        scheduler: "Karras",
        cfg_scale: 6.5,
        width: 832,
        height: 1216,
        seed: 12345,
        clip_skip: 2,
        model: "juggernautXL_v9",
        denoising_strength: 0.35,
        hires_upscale: 1.5,
        hires_steps: 10,
        hires_upscaler: "4x-UltraSharp",
      },
      lists,
    );
    expect(out).toEqual({
      prompt: "a cat",
      negative_prompt: "blurry",
      steps: 28,
      sampler: "dpmpp_2m",
      scheduler: "karras",
      cfg_scale: 6.5,
      width: 832,
      height: 1216,
      seed: 12345,
      clip_skip: 2,
      checkpoint: "sdxl/juggernautXL_v9.safetensors",
      hr_denoising_strength: 0.35,
      hr_scale: 1.5,
      hr_steps: 10,
      hr_upscaler: "4x-UltraSharp",
      enable_hr: true,
    });
  });

  it("leaves hires off when the infotext never mentions it", () => {
    const out = paramsToFields({ prompt: "a cat", steps: 20 }, lists);
    expect(out.enable_hr).toBeUndefined();
    expect(out).toEqual({ prompt: "a cat", steps: 20 });
  });

  it("does not turn on hires for an img2img denoising strength", () => {
    const out = paramsToFields({ prompt: "a cat", steps: 20, denoising_strength: 0.6 }, lists);
    expect(out.enable_hr).toBeUndefined();
    expect(out).not.toHaveProperty("hr_denoising_strength");
    expect(out).toEqual({ prompt: "a cat", steps: 20 });
  });

  it("still turns hires on, with its denoise, for a real hires infotext", () => {
    const out = paramsToFields({ denoising_strength: 0.4, hires_upscale: 2 }, lists);
    expect(out).toEqual({ hr_denoising_strength: 0.4, hr_scale: 2, enable_hr: true });
  });

  it("maps the variation-seed fields through unchanged", () => {
    const out = paramsToFields(
      { subseed: 7, subseed_strength: 0.2, seed_resize_from_w: 512, seed_resize_from_h: 512 },
      lists,
    );
    expect(out).toEqual({
      subseed: 7,
      subseed_strength: 0.2,
      seed_resize_from_w: 512,
      seed_resize_from_h: 512,
    });
  });

  it("drops the descriptive keys that are not request fields", () => {
    const out = paramsToFields(
      { model_hash: "abc123", lora_hashes: [["a", "b"]], app_version: "1.0", extra: { X: "y" } },
      lists,
    );
    expect(out).toEqual({});
  });

  it("drops a checkpoint or sampler that is not installed", () => {
    const out = paramsToFields({ model: "not-installed", sampler: "Restart" }, lists);
    expect(out).toEqual({});
  });

  it("maps the hires sampler and checkpoint onto their hr_ names", () => {
    const out = paramsToFields({ hires_sampler: "Euler", hires_checkpoint: "pony" }, lists);
    expect(out).toEqual({
      hr_sampler: "euler",
      hr_checkpoint: "pony.safetensors",
      enable_hr: true,
    });
  });
});

describe("withoutSeeds", () => {
  it("drops every seed key and keeps the rest", () => {
    const params = {
      prompt: "a cat",
      steps: 30,
      seed: 1234,
      subseed: 99,
      subseed_strength: 0.2,
      seed_resize_from_w: 512,
      seed_resize_from_h: 768,
      variation_seed: 7,
      width: 1024,
    };
    expect(withoutSeeds(params)).toEqual({
      prompt: "a cat",
      steps: 30,
      width: 1024,
    });
    // the input is left alone
    expect(params.seed).toBe(1234);
  });

  it("leaves params with no seeds in them unchanged", () => {
    expect(withoutSeeds({ steps: 20 })).toEqual({ steps: 20 });
    expect(withoutSeeds({})).toEqual({});
  });
});

describe("a picture written by a split diffusion model", () => {
  const withDiffusion = {
    ...lists,
    diffusionModels: ["anima_v1.safetensors"],
    textEncoders: ["qwen3_0.6b.safetensors"],
  };

  it("restores the model to its prefixed dropdown entry", () => {
    const out = paramsToFields({ model: "anima_v1" }, withDiffusion);
    expect(out.checkpoint).toBe("diffusion_models/anima_v1.safetensors");
  });

  it("restores the text encoder too", () => {
    const out = paramsToFields({ text_encoder: "qwen3_0.6b" }, withDiffusion);
    expect(out.text_encoder).toBe("qwen3_0.6b.safetensors");
  });

  it("drops a text encoder that is not installed", () => {
    const out = paramsToFields({ text_encoder: "not-here" }, withDiffusion);
    expect(out.text_encoder).toBeUndefined();
  });

  it("prefers a real checkpoint of the same name", () => {
    const out = paramsToFields({ model: "pony" }, withDiffusion);
    expect(out.checkpoint).toBe("pony.safetensors");
  });

  it("still resolves the hires checkpoint against checkpoints only", () => {
    const out = paramsToFields({ hires_checkpoint: "anima_v1" }, withDiffusion);
    expect(out.hr_checkpoint).toBeUndefined();
  });

  it("works when the server sent no diffusion models at all", () => {
    const out = paramsToFields({ model: "pony" }, lists);
    expect(out.checkpoint).toBe("pony.safetensors");
  });
});

describe("splitInfotext", () => {
  it("splits the prompt, the negative and the parameter line", () => {
    const text = "a cat,\n<lora:fur:0.8>\nNegative prompt: blurry,\nugly\nSteps: 20, Sampler: Euler";
    expect(splitInfotext(text)).toEqual({
      positive: "a cat,\n<lora:fur:0.8>",
      negative: "blurry,\nugly",
      params: "Steps: 20, Sampler: Euler",
    });
  });

  it("copes with no negative and no parameters", () => {
    expect(splitInfotext("just a prompt")).toEqual({
      positive: "just a prompt",
      negative: "",
      params: "",
    });
    expect(splitInfotext("")).toEqual({ positive: "", negative: "", params: "" });
  });
});
