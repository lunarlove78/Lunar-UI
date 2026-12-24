import { describe, expect, it } from "vitest";
import {
  detailLines,
  extractLoras,
  hasFile,
  hasNetwork,
  shorten,
  sizeLabel,
} from "./imageinfo";

describe("extractLoras", () => {
  it("reads name and weight, in order", () => {
    expect(extractLoras("a cat <lora:detail_slider:0.8>, sitting <lora:style_x:1.2>")).toEqual([
      { name: "detail_slider", weight: 0.8 },
      { name: "style_x", weight: 1.2 },
    ]);
  });

  it("defaults a missing weight to 1", () => {
    expect(extractLoras("<lora:plain>")).toEqual([{ name: "plain", weight: 1 }]);
  });

  it("keeps the first weight when a CLIP weight follows", () => {
    expect(extractLoras("<lora:two:0.7:0.3>")).toEqual([{ name: "two", weight: 0.7 }]);
  });

  it("reads lyco tags too, and negative weights", () => {
    expect(extractLoras("<lyco:thing:-0.5>")).toEqual([{ name: "thing", weight: -0.5 }]);
  });

  it("finds nothing in a prompt with no tags", () => {
    expect(extractLoras("just words, (emphasis:1.2), <not a lora>")).toEqual([]);
    expect(extractLoras("")).toEqual([]);
  });
});

describe("hasNetwork", () => {
  const items = [
    { name: "detail_slider.safetensors", stem: "detail_slider", rel: "sdxl/detail_slider.safetensors" },
    { name: "style_x.safetensors", stem: "style_x", rel: "style_x.safetensors" },
  ];

  it("matches the bare name an infotext writes", () => {
    expect(hasNetwork("detail_slider", items)).toBe(true);
  });

  it("matches the full filename", () => {
    expect(hasNetwork("style_x.safetensors", items)).toBe(true);
  });

  it("ignores the subfolder", () => {
    expect(hasNetwork("sdxl/detail_slider", items)).toBe(true);
  });

  it("says no when nothing matches", () => {
    expect(hasNetwork("someone_elses_lora", items)).toBe(false);
    expect(hasNetwork("", items)).toBe(false);
  });
});

describe("hasFile", () => {
  const names = ["sdxl/ponyDiffusionV6XL.safetensors", "illustrious.safetensors"];

  it("matches a checkpoint by stem", () => {
    expect(hasFile("ponyDiffusionV6XL", names)).toBe(true);
  });

  it("flags one this install does not have", () => {
    expect(hasFile("juggernautXL", names)).toBe(false);
  });
});

describe("sizeLabel", () => {
  it("joins a real pair", () => {
    expect(sizeLabel(832, 1216)).toBe("832x1216");
  });

  it("refuses anything that is not a size", () => {
    expect(sizeLabel(undefined, 512)).toBeNull();
    expect(sizeLabel(0, 0)).toBeNull();
  });
});

describe("shorten", () => {
  it("leaves a short value alone", () => {
    expect(shorten("euler")).toBe("euler");
  });

  it("clips a long one to the limit", () => {
    expect(shorten("a".repeat(60), 10)).toBe(`${"a".repeat(7)}...`);
  });
});

describe("detailLines", () => {
  it("writes checkpoint, sampling, then seed and size", () => {
    expect(
      detailLines({
        model: "dreamshaperXL.safetensors",
        sampler: "dpmpp_2m",
        scheduler: "karras",
        steps: 28,
        cfg_scale: 5.5,
        seed: 1234567890,
        width: 832,
        height: 1216,
      }),
    ).toEqual([
      "dreamshaperXL.safetensors",
      "dpmpp_2m, karras, 28 steps, CFG 5.5",
      "Seed 1234567890, 832x1216",
    ]);
  });

  it("omits a line whose values are all absent", () => {
    expect(detailLines({ seed: 7 })).toEqual(["Seed 7"]);
    expect(detailLines({})).toEqual([]);
  });

  it("keeps the parts of a line that are present", () => {
    expect(detailLines({ sampler: "euler", cfg_scale: 7 })).toEqual(["euler, CFG 7"]);
    expect(detailLines({ width: 512, height: 512 })).toEqual(["512x512"]);
  });

  it("treats an empty string as absent", () => {
    expect(detailLines({ model: "  ", steps: 20 })).toEqual(["20 steps"]);
  });
});
