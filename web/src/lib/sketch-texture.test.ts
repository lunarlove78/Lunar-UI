import { describe, expect, it } from "vitest";
import {
  MIN_SPACING,
  TEXTURE_SPACING_RATIO,
  falloffAlpha,
  textureSpacing,
  tintTip,
  tipInk,
  tipMask,
  walkSegment,
} from "./sketch";

describe("textureSpacing", () => {
  it("is a quarter of the size", () => {
    expect(TEXTURE_SPACING_RATIO).toBe(0.25);
    expect(textureSpacing(100)).toBeCloseTo(25);
    expect(textureSpacing(48)).toBeCloseTo(12);
  });

  it("never drops below the dab minimum", () => {
    expect(textureSpacing(1)).toBe(MIN_SPACING);
    expect(textureSpacing(0)).toBe(MIN_SPACING);
  });

  it("lays stamps evenly along a stroke when fed to the walk", () => {
    const walk = walkSegment({ x: 0, y: 0 }, { x: 100, y: 0 }, textureSpacing(40));
    expect(walk.points.map((p) => p.x)).toEqual([10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);
  });
});

describe("tipMask", () => {
  it("is a circle: the centre solid, the corners empty", () => {
    const mask = tipMask(20, 1);
    expect(mask.length).toBe(400);
    expect(mask[10 * 20 + 10]).toBe(1);
    expect(mask[0]).toBe(0);
    expect(mask[19]).toBe(0);
    expect(mask[19 * 20]).toBe(0);
    expect(mask[399]).toBe(0);
  });

  it("is symmetric about the centre", () => {
    const side = 15;
    const mask = tipMask(side, 0.3);
    for (let y = 0; y < side; y += 1) {
      for (let x = 0; x < side; x += 1) {
        expect(mask[y * side + x]).toBeCloseTo(mask[(side - 1 - y) * side + (side - 1 - x)]);
        expect(mask[y * side + x]).toBeCloseTo(mask[x * side + y]);
      }
    }
  });

  it("follows the brush falloff, so hardness feathers it", () => {
    const side = 32;
    const soft = tipMask(side, 0);
    const hard = tipMask(side, 0.9);
    const at = 16 * side + 26; // ten and a half pixels right of centre
    expect(soft[at]).toBeCloseTo(falloffAlpha(10.5, 16, 0));
    expect(hard[at]).toBeCloseTo(falloffAlpha(10.5, 16, 0.9));
    expect(soft[at]).toBeLessThan(hard[at]);
  });
});

/** Square RGBA pixels, one grey level per pixel, fully opaque. */
function greys(levels: number[]): Uint8ClampedArray {
  const data = new Uint8ClampedArray(levels.length * 4);
  levels.forEach((level, i) => data.set([level, level, level, 255], i * 4));
  return data;
}

describe("tipInk", () => {
  it("makes dark ink and light bare, stretched over the patch's range", () => {
    const ink = tipInk(greys([40, 140, 240, 240]));
    expect(ink[0]).toBeCloseTo(1);
    expect(ink[1]).toBeCloseTo(0.5);
    expect(ink[2]).toBeCloseTo(0);
  });

  it("makes a flat patch solid ink", () => {
    expect(Array.from(tipInk(greys([90, 90, 90, 90])))).toEqual([1, 1, 1, 1]);
  });

  it("leaves a see-through pixel without ink", () => {
    const data = greys([0, 255, 0, 255]);
    data[3] = 0;
    expect(tipInk(data)[0]).toBe(0);
  });
});

describe("tintTip", () => {
  it("paints every pixel the colour, ink times the circle as alpha", () => {
    const side = 4;
    const levels = Array.from({ length: side * side }, (_, i) => (i % 2 ? 255 : 0));
    const out = tintTip(greys(levels), side, 1, { r: 200, g: 10, b: 30 });
    const mask = tipMask(side, 1);
    for (let i = 0; i < side * side; i += 1) {
      expect([out[i * 4], out[i * 4 + 1], out[i * 4 + 2]]).toEqual([200, 10, 30]);
      expect(out[i * 4 + 3]).toBe(Math.round(255 * (i % 2 ? 0 : 1) * mask[i]));
    }
  });

  it("follows the colour it is given, the patch's own hue does not leak", () => {
    const data = new Uint8ClampedArray(4 * 4);
    for (let i = 0; i < 4; i += 1) data.set([255, 0, 0, 255], i * 4);
    const out = tintTip(data, 2, 1, { r: 0, g: 0, b: 255 });
    expect([out[0], out[1], out[2]]).toEqual([0, 0, 255]);
  });
});
