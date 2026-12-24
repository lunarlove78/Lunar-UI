import { describe, expect, it } from "vitest";
import {
  buildUpscaleBody,
  cappedFactor,
  cappedSize,
  DEFAULT_UPSCALE,
  upscaleSizeLabel,
  type UpscaleParams,
} from "./upscale";

function params(patch: Partial<UpscaleParams> = {}): UpscaleParams {
  return { ...DEFAULT_UPSCALE, ...patch };
}

describe("the defaults", () => {
  it("are the backend's own, and off", () => {
    expect(DEFAULT_UPSCALE).toEqual({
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
});

describe("cappedFactor", () => {
  it("is the factor asked for when there is no cap", () => {
    expect(cappedFactor(2, 0, 1024, 1536)).toBe(2);
  });

  it("holds the longest side to the cap", () => {
    expect(cappedFactor(2, 2048, 1024, 1536)).toBeCloseTo(2048 / 1536, 10);
  });

  it("leaves a factor that already fits alone", () => {
    expect(cappedFactor(1.5, 4096, 1024, 1024)).toBe(1.5);
  });

  it("never shrinks: a cap under the picture's own size means no growth", () => {
    expect(cappedFactor(2, 512, 2000, 1000)).toBe(1);
  });

  it("has nothing to cap without a size", () => {
    expect(cappedFactor(3, 2048, 0, 0)).toBe(3);
  });
});

describe("cappedSize", () => {
  it("works the plan's example", () => {
    expect(cappedSize({ width: 1024, height: 1536 }, params({ upscaling_resize: 2, max_side: 2048 })))
      .toEqual({ width: 1365, height: 2048 });
  });

  it("multiplies both sides when nothing caps it", () => {
    expect(cappedSize({ width: 640, height: 480 }, params({ upscaling_resize: 2 }))).toEqual({
      width: 1280,
      height: 960,
    });
  });

  it("reads the boxes on scale to, source or no source", () => {
    const p = params({ resize_mode: 1, upscaling_resize_w: 1280, upscaling_resize_h: 720 });
    expect(cappedSize(null, p)).toEqual({ width: 1280, height: 720 });
    expect(cappedSize({ width: 64, height: 64 }, p)).toEqual({ width: 1280, height: 720 });
  });

  it("has no answer for a factor with no source", () => {
    expect(cappedSize(null, params())).toBeNull();
    expect(upscaleSizeLabel(null, params())).toBeNull();
  });
});

describe("buildUpscaleBody", () => {
  it("is whole even while disabled, so the settings are remembered", () => {
    expect(buildUpscaleBody(params())).toEqual({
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

  it("carries the switch and every knob when it is on", () => {
    const body = buildUpscaleBody(
      params({
        enabled: true,
        resize_mode: 1,
        upscaling_resize: 3,
        max_side: 4096,
        upscaling_resize_w: 1920,
        upscaling_resize_h: 1080,
        upscaling_crop: false,
        upscaler_1: "4x-UltraSharp.pth",
        upscaler_2: "Lanczos",
        extras_upscaler_2_visibility: 0.35,
      }),
    );
    expect(body.enabled).toBe(true);
    expect(body.resize_mode).toBe(1);
    expect(body.upscaling_resize).toBe(3);
    expect(body.max_side).toBe(4096);
    expect(body.upscaling_resize_w).toBe(1920);
    expect(body.upscaling_resize_h).toBe(1080);
    expect(body.upscaling_crop).toBe(false);
    expect(body.upscaler_1).toBe("4x-UltraSharp.pth");
    expect(body.upscaler_2).toBe("Lanczos");
    expect(body.extras_upscaler_2_visibility).toBe(0.35);
  });

  it("rounds the sides and the cap, which are whole pixels", () => {
    const body = buildUpscaleBody(
      params({ max_side: 2047.6, upscaling_resize_w: 1023.4, upscaling_resize_h: 767.5 }),
    );
    expect(body.max_side).toBe(2048);
    expect(body.upscaling_resize_w).toBe(1023);
    expect(body.upscaling_resize_h).toBe(768);
  });

  it("does not mutate the params it was handed", () => {
    const original = params({ enabled: true });
    const copy = { ...original };
    buildUpscaleBody(original);
    expect(original).toEqual(copy);
  });
});
