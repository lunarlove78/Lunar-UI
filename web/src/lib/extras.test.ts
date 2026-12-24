import { describe, expect, it } from "vitest";
import type { NamedItem } from "./api";
import {
  buildExtrasBody,
  DEFAULT_EXTRAS,
  extrasSizeLabel,
  PIXEL_UPSCALERS,
  upscaler2Options,
  upscalerOptions,
  type ExtrasParams,
} from "./extras";

const CATALOGUE: NamedItem[] = [
  { id: "Latent", label: "Latent", kind: "latent" },
  { id: "Latent (bicubic)", label: "Latent (bicubic)", kind: "latent" },
  { id: "None", label: "None", kind: "pixel" },
  { id: "Lanczos", label: "Lanczos", kind: "pixel" },
  { id: "Nearest", label: "Nearest", kind: "pixel" },
  { id: "4x-UltraSharp.pth", label: "4x-UltraSharp.pth", kind: "model" },
];

function params(patch: Partial<ExtrasParams> = {}): ExtrasParams {
  return { ...DEFAULT_EXTRAS, ...patch };
}

describe("the upscaler lists", () => {
  it("drops every latent mode", () => {
    const ids = upscalerOptions(CATALOGUE).map((option) => option.id);
    expect(ids).toEqual(["None", "Lanczos", "Nearest", "4x-UltraSharp.pth"]);
  });

  it("falls back to the three that need no model file", () => {
    expect(upscalerOptions([]).map((option) => option.id)).toEqual(
      PIXEL_UPSCALERS.map((item) => item.id),
    );
  });

  it("puts None first in the second list", () => {
    const reordered: NamedItem[] = [
      { id: "Lanczos", label: "Lanczos", kind: "pixel" },
      { id: "None", label: "None", kind: "pixel" },
    ];
    expect(upscaler2Options(reordered).map((option) => option.id)).toEqual([
      "None",
      "Lanczos",
    ]);
  });

  it("offers None in the second list even if the catalogue omits it", () => {
    const without: NamedItem[] = [{ id: "Lanczos", label: "Lanczos", kind: "pixel" }];
    expect(upscaler2Options(without)[0].id).toBe("None");
  });

  it("falls back to the id when a label is empty", () => {
    const bare: NamedItem[] = [{ id: "x.pth", label: "", kind: "model" }];
    expect(upscalerOptions(bare)[0].label).toBe("x.pth");
  });
});

describe("buildExtrasBody", () => {
  it("sends the factor and no size on scale by", () => {
    const body = buildExtrasBody(params({ resize_mode: 0, upscaling_resize: 2.5 }), "IMG");
    expect(body).toEqual({
      image: "IMG",
      resize_mode: 0,
      upscaler_1: "Lanczos",
      upscaler_2: "None",
      extras_upscaler_2_visibility: 0,
      upscaling_resize: 2.5,
      max_side: 0,
    });
    expect(body.upscaling_resize_w).toBeUndefined();
    expect(body.upscaling_resize_h).toBeUndefined();
    expect(body.upscaling_crop).toBeUndefined();
  });

  it("sends the size and the crop flag and no factor on scale to", () => {
    const body = buildExtrasBody(
      params({
        resize_mode: 1,
        upscaling_resize: 7,
        upscaling_resize_w: 640,
        upscaling_resize_h: 480,
        upscaling_crop: false,
      }),
      "IMG",
    );
    expect(body.upscaling_resize).toBeUndefined();
    expect(body.upscaling_resize_w).toBe(640);
    expect(body.upscaling_resize_h).toBe(480);
    expect(body.upscaling_crop).toBe(false);
  });

  it("carries the cap with the factor and rounds it", () => {
    const body = buildExtrasBody(params({ resize_mode: 0, max_side: 2048.4 }), "IMG");
    expect(body.max_side).toBe(2048);
  });

  it("leaves the cap out of a scale-to job, which has no factor to cap", () => {
    const body = buildExtrasBody(params({ resize_mode: 1, max_side: 2048 }), "IMG");
    expect(body.max_side).toBeUndefined();
  });

  it("carries both upscalers and the visibility", () => {
    const body = buildExtrasBody(
      params({ upscaler_1: "Nearest", upscaler_2: "Lanczos", extras_upscaler_2_visibility: 0.4 }),
      "IMG",
    );
    expect(body.upscaler_1).toBe("Nearest");
    expect(body.upscaler_2).toBe("Lanczos");
    expect(body.extras_upscaler_2_visibility).toBe(0.4);
  });

  it("never sends a prompt, a seed or a sampler", () => {
    const keys = Object.keys(buildExtrasBody(params(), "IMG"));
    for (const forbidden of ["prompt", "seed", "sampler", "steps", "width", "height"]) {
      expect(keys).not.toContain(forbidden);
    }
  });

  it("does not mutate the params it was handed", () => {
    const original = params();
    const copy = { ...original };
    buildExtrasBody(original, "IMG");
    expect(original).toEqual(copy);
  });
});

describe("extrasSizeLabel", () => {
  it("multiplies the source on scale by", () => {
    expect(extrasSizeLabel({ width: 320, height: 200 }, params({ upscaling_resize: 2 }))).toBe(
      "640 × 400",
    );
  });

  it("rounds rather than truncating", () => {
    expect(extrasSizeLabel({ width: 101, height: 101 }, params({ upscaling_resize: 1.5 }))).toBe(
      "152 × 152",
    );
  });

  it("holds the longest side to the cap", () => {
    expect(
      extrasSizeLabel(
        { width: 1024, height: 1536 },
        params({ upscaling_resize: 2, max_side: 2048 }),
      ),
    ).toBe("1365 × 2048");
  });

  it("ignores a cap the picture is already past rather than shrinking it", () => {
    expect(
      extrasSizeLabel({ width: 2000, height: 1000 }, params({ upscaling_resize: 2, max_side: 512 })),
    ).toBe("2000 × 1000");
  });

  it("says so when there is no source to multiply", () => {
    expect(extrasSizeLabel(null, params({ resize_mode: 0 }))).toBeNull();
  });

  it("reads the box straight off the fields on scale to, with no source", () => {
    expect(
      extrasSizeLabel(
        null,
        params({ resize_mode: 1, upscaling_resize_w: 1280, upscaling_resize_h: 720 }),
      ),
    ).toBe("1280 × 720");
  });
});
