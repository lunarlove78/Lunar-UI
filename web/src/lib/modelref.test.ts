import { describe, expect, it } from "vitest";
import {
  bareModelName,
  diffusionRef,
  isDiffusionRef,
  modelOptions,
  modelRefs,
} from "./modelref";

describe("isDiffusionRef", () => {
  it("is false for a plain checkpoint", () => {
    expect(isDiffusionRef("sdxl/foo.safetensors")).toBe(false);
  });

  it("is true for a prefixed name", () => {
    expect(isDiffusionRef("diffusion_models/anima.safetensors")).toBe(true);
  });

  it("tolerates null", () => {
    expect(isDiffusionRef(null)).toBe(false);
    expect(isDiffusionRef(undefined)).toBe(false);
  });
});

describe("bareModelName", () => {
  it("strips the prefix", () => {
    expect(bareModelName("diffusion_models/anima.safetensors")).toBe("anima.safetensors");
  });

  it("leaves a checkpoint alone", () => {
    expect(bareModelName("sdxl/foo.safetensors")).toBe("sdxl/foo.safetensors");
  });
});

describe("diffusionRef", () => {
  it("adds the prefix once", () => {
    const once = diffusionRef("anima.safetensors");
    expect(once).toBe("diffusion_models/anima.safetensors");
    expect(diffusionRef(once)).toBe(once);
  });
});

describe("modelOptions", () => {
  it("lists checkpoints first, then diffusion models", () => {
    const out = modelOptions(["a.safetensors"], ["b.safetensors"]);
    expect(out).toEqual([
      { id: "a.safetensors", label: "a.safetensors" },
      { id: "diffusion_models/b.safetensors", label: "b.safetensors · diffusion model" },
    ]);
  });

  it("is just the checkpoints when there are no diffusion models", () => {
    expect(modelOptions(["a.safetensors"], [])).toHaveLength(1);
  });
});

describe("modelRefs", () => {
  it("is every id the dropdown can hold", () => {
    expect(modelRefs(["a.ckpt"], ["b.ckpt"])).toEqual([
      "a.ckpt",
      "diffusion_models/b.ckpt",
    ]);
  });
});
