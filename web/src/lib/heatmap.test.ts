import { describe, expect, it } from "vitest";
import { colourise, diffMap, normalise, spreadMap, TURBO_RAMP, type Pixels, type Ramp } from "./heatmap";

function grey(...values: number[]): Pixels {
  return { width: values.length, height: 1, data: Uint8ClampedArray.from(values.flatMap((value) => [value, value, value, 255])) };
}

describe("percentile normalisation", () => {
  it("uses the nearest-rank 99th percentile and clips outliers", () => {
    const data = normalise([...Array(98).fill(2), 4, 1000]);
    expect(data[0]).toBe(0.5); expect(data[98]).toBe(1); expect(data[99]).toBe(1);
  });
  it("keeps zero maps finite", () => { expect([...normalise([0, 0])]).toEqual([0, 0]); });
  it("retains sparse differences when the percentile is zero", () => {
    const map = normalise([...Array(100).fill(0), 10]);
    expect(map[0]).toBe(0); expect(map[100]).toBe(1);
  });
  it("handles an empty map", () => { expect([...normalise([])]).toEqual([]); });
});

describe("diffMap", () => {
  it("measures absolute differences, independent of image order", () => {
    const a = grey(10, 40, 50), b = grey(30, 40, 10);
    expect([...diffMap(a, b).data]).toEqual([0.5, 0, 1]);
    expect(diffMap(a, b)).toEqual(diffMap(b, a));
  });
  it("returns zero for identical pixels", () => { expect([...diffMap(grey(50, 200), grey(50, 200)).data]).toEqual([0, 0]); });
  it("uses luminance rather than the mean RGB channel difference", () => {
    const a: Pixels = { width: 2, height: 1, data: [255, 0, 0, 255, 0, 255, 0, 255] };
    const map = diffMap(a, grey(0, 0));
    expect(map.data[0]).toBeCloseTo(0.2126 / 0.7152);
    expect(map.data[1]).toBe(1);
  });
  it("rejects unmatched dimensions", () => { expect(() => diffMap(grey(1), grey(1, 2))).toThrow("matching dimensions"); });
});

describe("spreadMap", () => {
  it("averages each row's population standard deviation before normalising", () => {
    // Row deviations are [1, 2] and [3, 0], so the mean is [2, 1].
    const map = spreadMap([[grey(0, 0), grey(2, 4)], [grey(0, 20), grey(6, 20)]]);
    expect([...map.data]).toEqual([1, 0.5]);
  });
  it("does not mistake differences between seeds for LoRA spread", () => {
    expect([...spreadMap([[grey(0), grey(0)], [grey(255), grey(255)]]).data]).toEqual([0]);
  });
  it("returns zero with a single column", () => { expect([...spreadMap([[grey(20, 60)]]).data]).toEqual([0, 0]); });
  it("rejects empty rows", () => { expect(() => spreadMap([[]])).toThrow("Every row"); });
  it("rejects unequal image sizes", () => { expect(() => spreadMap([[grey(1)], [grey(1, 2)]])).toThrow("matching dimensions"); });
});

describe("colourise", () => {
  const ramp: Ramp = [[0, 10, 20], [100, 110, 120], [200, 210, 220]];
  it("interpolates through the middle colour and retains map dimensions", () => {
    const pixels = colourise({ width: 5, height: 1, data: Float32Array.from([0, 0.25, 0.5, 0.75, 1]) }, ramp);
    expect(pixels.width).toBe(5); expect(pixels.height).toBe(1);
    expect([...pixels.data]).toEqual([0, 10, 20, 255, 50, 60, 70, 255, 100, 110, 120, 255, 150, 160, 170, 255, 200, 210, 220, 255]);
  });
  it("clamps values to the ramp endpoints", () => {
    expect([...colourise({ width: 2, height: 1, data: Float32Array.from([-1, 2]) }, ramp).data]).toEqual([0, 10, 20, 255, 200, 210, 220, 255]);
  });
  it("interpolates across any number of evenly spaced stops", () => {
    const stops: Ramp = [[0, 0, 0], [20, 40, 60], [100, 120, 140], [200, 220, 240], [240, 240, 240]];
    const pixels = colourise({ width: 3, height: 1, data: Float32Array.from([0.125, 0.625, 1]) }, stops);
    expect([...pixels.data]).toEqual([10, 20, 30, 255, 150, 170, 190, 255, 240, 240, 240, 255]);
  });
  it("supports a constant colour and rejects an empty scale", () => {
    const map = { width: 2, height: 1, data: Float32Array.from([0, 1]) };
    expect([...colourise(map, [[10, 20, 30]]).data]).toEqual([10, 20, 30, 255, 10, 20, 30, 255]);
    expect(() => colourise(map, [])).toThrow("colour stop");
  });
  it("maps low differences to cold blue and high differences to hot red", () => {
    const pixels = colourise({ width: 2, height: 1, data: Float32Array.from([0, 1]) }, TURBO_RAMP);
    expect(TURBO_RAMP.length).toBeGreaterThan(20);
    expect(pixels.data[2]).toBeGreaterThan(pixels.data[0]);
    expect(pixels.data[4]).toBeGreaterThan(pixels.data[6]);
    expect([...pixels.data]).toEqual([...TURBO_RAMP[0], 255, ...TURBO_RAMP[TURBO_RAMP.length - 1], 255]);
  });
});
