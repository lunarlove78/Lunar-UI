import { describe, expect, it } from "vitest";
import {
  exportFileName,
  exportText,
  mergeSettings,
  parseImport,
  percent,
  planChanges,
  planNotes,
  planSummary,
  resizeBlocked,
  resizeConfirmation,
  resizeResultLine,
  settingsOf,
  type ResizePlan,
  type ResizeSettings,
} from "./dsresize";

const DEFAULTS: ResizeSettings = {
  min_side: 1024,
  max_side: 1536,
  fill_max: false,
  bucket: 64,
  upscaler: "Lanczos",
  format: "keep",
  quality: 95,
};

function plan(part: Partial<ResizePlan> = {}): ResizePlan {
  return {
    count: 10,
    upscaled: 3,
    downscaled: 5,
    unchanged: 2,
    trimmed: 0,
    worst_trim: 0,
    under_min: 0,
    unreadable: 0,
    converted: 0,
    transparent: 0,
    animated: 0,
    clashing: 0,
    sizes: [],
    more_sizes: 0,
    input_dir: "D:/set",
    ...part,
  };
}

describe("merging a saved form", () => {
  it("keeps known keys of the right type and drops the rest", () => {
    const merged = mergeSettings(DEFAULTS, {
      min_side: 768,
      bucket: "128",
      upscaler: "4x-UltraSharp.pth",
      input_dir: "C:/elsewhere",
      quality: Number.NaN,
    });
    expect(merged.min_side).toBe(768);
    expect(merged.bucket).toBe(64);
    expect(merged.upscaler).toBe("4x-UltraSharp.pth");
    expect(merged.quality).toBe(95);
    expect("input_dir" in merged).toBe(false);
  });

  it("reads nonsense as the defaults", () => {
    expect(mergeSettings(DEFAULTS, null)).toEqual(DEFAULTS);
    expect(mergeSettings(DEFAULTS, [1, 2])).toEqual(DEFAULTS);
  });

  it("does not carry the old copies' png over to the originals", () => {
    const old = { format: "png", copy_txt: true, output_name: "resized" };
    expect(mergeSettings(DEFAULTS, old).format).toBe("keep");
    expect(mergeSettings(DEFAULTS, { ...old, format: "webp" }).format).toBe("webp");
    expect(mergeSettings(DEFAULTS, { format: "png" }).format).toBe("png");
    expect("copy_txt" in settingsOf(DEFAULTS, mergeSettings(DEFAULTS, old))).toBe(false);
  });
});

describe("export and import", () => {
  it("round trips a preset", () => {
    const text = exportText("sdxl 1536", { ...DEFAULTS, bucket: 128 });
    const back = parseImport(text, DEFAULTS);
    expect(back?.name).toBe("sdxl 1536");
    expect(back?.settings.bucket).toBe(128);
  });

  it("refuses a file that is not a preset", () => {
    expect(parseImport("not json", DEFAULTS)).toBeNull();
    expect(parseImport('{"min_side": 512}', DEFAULTS)).toBeNull();
    expect(parseImport('{"kind":"lunar-resize-preset"}', DEFAULTS)).toBeNull();
  });

  it("names the file safely", () => {
    expect(exportFileName("sdxl 1536 / wide")).toBe("resize-sdxl-1536-wide.json");
    expect(exportFileName("  ")).toBe("resize-preset.json");
  });
});

describe("what the tab says", () => {
  it("summarises a plan", () => {
    expect(planSummary(plan())).toBe("10 images: 3 upscaled, 5 downscaled, 2 already fit");
    expect(planSummary(plan({ count: 0 }))).toBe("No images in that folder.");
  });

  it("only notes what happened", () => {
    expect(planNotes(plan(), DEFAULTS)).toEqual([]);
    const notes = planNotes(
      plan({ trimmed: 4, worst_trim: 0.0312, under_min: 1, unreadable: 2, converted: 3, transparent: 1, animated: 1, clashing: 2 }),
      { ...DEFAULTS, format: "jpg" },
    );
    expect(notes[0]).toBe("4 images trimmed to reach a multiple of 64, 3.1% of the picture at most");
    expect(notes[1]).toContain("1 image too long and narrow to reach 1024");
    expect(notes[2]).toBe("2 images could not be read");
    expect(notes[3]).toBe("3 images changed to jpg, replacing the old file");
    expect(notes[4]).toContain("1 image with see-through parts");
    expect(notes[5]).toContain("1 image animated");
    expect(notes[6]).toContain("2 images left alone");
  });

  it("never rounds a real trim down to nothing", () => {
    expect(percent(0)).toBe("0%");
    expect(percent(0.0002)).toBe("under 0.1%");
    expect(percent(0.125)).toBe("12.5%");
  });

  it("reports a run", () => {
    expect(
      resizeResultLine({
        status: "interrupted",
        total: 10,
        written: 4,
        skipped: 1,
        failed: 0,
        upscaled: 2,
        errors: [],
        input_dir: "",
        elapsed: 1,
      }),
    ).toBe("stopped: 4 written (2 upscaled), 1 already fit, 0 failed of 10");
  });

  it("says why Start is not available", () => {
    expect(resizeBlocked(DEFAULTS)).toBe("");
    expect(resizeBlocked({ ...DEFAULTS, min_side: 2048 })).toContain("smallest");
    expect(resizeBlocked({ ...DEFAULTS, min_side: 2048, fill_max: true })).toBe("");
  });

  it("always says that a run overwrites the originals", () => {
    const text = resizeConfirmation(plan(), DEFAULTS);
    expect(text).toContain("D:/set");
    expect(text).toContain("overwrites your original images and cannot be undone");
    expect(resizeConfirmation(plan({ converted: 2 }), { ...DEFAULTS, format: "png" })).toContain("2 images changed to png");
  });

  it("knows when there is nothing to do", () => {
    expect(planChanges(plan())).toBe(true);
    expect(planChanges(plan({ upscaled: 0, downscaled: 0, unchanged: 10 }))).toBe(false);
    expect(planChanges(plan({ upscaled: 0, downscaled: 0, unchanged: 10, converted: 1 }))).toBe(true);
  });

  it("names the long side only when every image goes to it", () => {
    expect(resizeConfirmation(plan(), { ...DEFAULTS, fill_max: true })).toContain("Every image goes to 1536 on the long side");
    expect(resizeConfirmation(plan(), DEFAULTS)).not.toContain("long side");
  });
});
