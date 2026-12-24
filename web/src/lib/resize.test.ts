import { describe, expect, it } from "vitest";
import { fitSide, MAX_SIDE, MIN_SIDE, scaledSize, sizeLabel, snapSide } from "./resize";

describe("snapSide", () => {
  it("rounds to the nearest multiple of 8", () => {
    expect(snapSide(1216)).toBe(1216);
    expect(snapSide(1215)).toBe(1216);
    expect(snapSide(1211)).toBe(1208);
    expect(snapSide(100)).toBe(104);
  });

  it("never goes below the minimum side", () => {
    expect(snapSide(0)).toBe(MIN_SIDE);
    expect(snapSide(12)).toBe(MIN_SIDE);
    expect(snapSide(-400)).toBe(MIN_SIDE);
    expect(snapSide(64)).toBe(64);
  });

  it("answers with the minimum for a number that is not one", () => {
    expect(snapSide(Number.NaN)).toBe(MIN_SIDE);
    expect(snapSide(Number.POSITIVE_INFINITY)).toBe(MIN_SIDE);
  });
});

describe("scaledSize", () => {
  it("multiplies the source's natural size", () => {
    expect(scaledSize({ width: 608, height: 416 }, 2)).toEqual({ width: 1216, height: 832 });
  });

  it("leaves the size alone at scale 1", () => {
    expect(scaledSize({ width: 1216, height: 832 }, 1)).toEqual({ width: 1216, height: 832 });
  });

  it("snaps each side independently", () => {
    // 700 * 0.55 = 385 -> 384; 461 * 0.55 = 253.55 -> 256
    expect(scaledSize({ width: 700, height: 461 }, 0.55)).toEqual({ width: 384, height: 256 });
  });

  it("clamps a tiny scale up to the minimum side", () => {
    expect(scaledSize({ width: 1024, height: 512 }, 0.05)).toEqual({ width: 64, height: 64 });
  });

  it("has no answer without a source image", () => {
    expect(scaledSize(null, 2)).toBeNull();
    expect(scaledSize(undefined, 2)).toBeNull();
    expect(scaledSize({ width: 0, height: 100 }, 2)).toBeNull();
  });

  it("treats a broken scale as zero, which snaps to the minimum", () => {
    expect(scaledSize({ width: 512, height: 512 }, Number.NaN)).toEqual({ width: 64, height: 64 });
    expect(scaledSize({ width: 512, height: 512 }, -3)).toEqual({ width: 64, height: 64 });
  });
});

describe("sizeLabel", () => {
  it("reads as the plan asked", () => {
    expect(sizeLabel({ width: 1216, height: 832 })).toBe("1216 × 832");
  });

  it("says what to do when there is no image", () => {
    expect(sizeLabel(null)).toBe("load an image");
  });
});

describe("fitSide", () => {
  it("snaps to eight inside the sliders' own limits", () => {
    expect(fitSide(1023)).toBe(1024);
    expect(fitSide(1019)).toBe(1016);
    expect(fitSide(20)).toBe(MIN_SIDE);
    expect(fitSide(9000)).toBe(MAX_SIDE);
    expect(fitSide(4096)).toBe(MAX_SIDE);
  });
});
