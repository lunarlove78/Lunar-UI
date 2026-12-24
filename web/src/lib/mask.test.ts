import { describe, expect, it } from "vitest";
import {
  alphaBounds,
  dabRect,
  normRect,
  paddedRegion,
  padRect,
  trimHistory,
  unionRect,
  writeRegion,
  type MaskRegion,
  type Rect,
} from "./mask";

describe("unionRect", () => {
  it("returns the other box when one side is missing", () => {
    const box: Rect = { x: 1, y: 2, width: 3, height: 4 };
    expect(unionRect(null, box)).toEqual(box);
    expect(unionRect(box, null)).toEqual(box);
    expect(unionRect(null, null)).toBeNull();
  });

  it("covers both boxes", () => {
    expect(unionRect({ x: 0, y: 0, width: 2, height: 2 }, { x: 8, y: 6, width: 2, height: 4 })).toEqual({
      x: 0,
      y: 0,
      width: 10,
      height: 10,
    });
  });

  it("leaves a box alone when the other is inside it", () => {
    const outer: Rect = { x: 0, y: 0, width: 10, height: 10 };
    expect(unionRect(outer, { x: 3, y: 3, width: 1, height: 1 })).toEqual(outer);
  });
});

describe("padRect", () => {
  it("grows on every side and snaps to whole pixels", () => {
    expect(padRect({ x: 4.5, y: 4.5, width: 1, height: 1 }, 2, 100, 100)).toEqual({
      x: 2,
      y: 2,
      width: 6,
      height: 6,
    });
  });

  it("clamps to the canvas", () => {
    expect(padRect({ x: 0, y: 0, width: 4, height: 4 }, 10, 8, 6)).toEqual({
      x: 0,
      y: 0,
      width: 8,
      height: 6,
    });
  });

  it("is null when the box falls outside the canvas", () => {
    expect(padRect({ x: -50, y: 0, width: 4, height: 4 }, 1, 100, 100)).toBeNull();
  });
});

describe("dabRect", () => {
  it("is the square around a brush dab", () => {
    expect(dabRect(10, 20, 3)).toEqual({ x: 7, y: 17, width: 6, height: 6 });
  });
});

describe("normRect", () => {
  const size = { width: 100, height: 80 };

  it("boxes two corners whichever way the drag went", () => {
    const want: Rect = { x: 10, y: 20, width: 30, height: 10 };
    expect(normRect({ x: 10, y: 20 }, { x: 40, y: 30 }, size)).toEqual(want);
    expect(normRect({ x: 40, y: 30 }, { x: 10, y: 20 }, size)).toEqual(want);
  });

  it("snaps a fractional drag out to whole pixels", () => {
    expect(normRect({ x: 10.4, y: 20.9 }, { x: 11.2, y: 21.1 }, size)).toEqual({
      x: 10,
      y: 20,
      width: 2,
      height: 2,
    });
  });

  it("clamps a drag that left the picture", () => {
    expect(normRect({ x: -40, y: -10 }, { x: 400, y: 200 }, size)).toEqual({
      x: 0,
      y: 0,
      width: 100,
      height: 80,
    });
  });

  it("is null for a press that did not move", () => {
    expect(normRect({ x: 12, y: 12 }, { x: 12, y: 12 }, size)).toBeNull();
  });

  it("is null for a drag with no height", () => {
    expect(normRect({ x: 10, y: 12 }, { x: 60, y: 12 }, size)).toBeNull();
  });

  it("is null wholly outside the picture, on either side", () => {
    expect(normRect({ x: -60, y: 10 }, { x: -20, y: 40 }, size)).toBeNull();
    expect(normRect({ x: 180, y: 10 }, { x: 240, y: 40 }, size)).toBeNull();
  });

  it("has no box on a canvas with no size", () => {
    expect(normRect({ x: 0, y: 0 }, { x: 10, y: 10 }, { width: 0, height: 0 })).toBeNull();
  });
});

describe("writeRegion", () => {
  /** A fill covering the listed pixels of a width x height image. */
  const region = (
    width: number,
    height: number,
    on: [number, number][],
    bounds: Rect,
  ): MaskRegion => {
    const mask = new Uint8Array(width * height);
    for (const [x, y] of on) mask[y * width + x] = 1;
    return { mask, width, height, bounds };
  };

  /** The box's RGBA, every pixel already painted the given colour and alpha. */
  const patch = (width: number, height: number, byte: number) =>
    new Uint8ClampedArray(width * height * 4).fill(byte);

  const pixel = (data: Uint8ClampedArray, width: number, x: number, y: number) =>
    Array.from(data.subarray((y * width + x) * 4, (y * width + x) * 4 + 4));

  const paint = { r: 200, g: 100, b: 50 };

  it("paints the covered pixels and leaves the rest alone", () => {
    const fill = region(4, 4, [
      [1, 1],
      [2, 1],
    ], { x: 1, y: 1, width: 2, height: 1 });
    const data = patch(2, 1, 0);
    writeRegion(data, fill, paint, false);
    expect(pixel(data, 2, 0, 0)).toEqual([200, 100, 50, 255]);
    expect(pixel(data, 2, 1, 0)).toEqual([200, 100, 50, 255]);
  });

  it("skips a pixel the fill did not reach", () => {
    const fill = region(4, 4, [[1, 1]], { x: 1, y: 1, width: 2, height: 1 });
    const data = patch(2, 1, 0);
    writeRegion(data, fill, paint, false);
    expect(pixel(data, 2, 1, 0)).toEqual([0, 0, 0, 0]);
  });

  it("indexes the fill by its own full-image stride, not the box's", () => {
    // one pixel at the far corner of a 5x4 image, in a 2x2 box around it
    const fill = region(5, 4, [[4, 3]], { x: 3, y: 2, width: 2, height: 2 });
    const data = patch(2, 2, 0);
    writeRegion(data, fill, paint, false);
    expect(pixel(data, 2, 1, 1)).toEqual([200, 100, 50, 255]);
    expect(pixel(data, 2, 0, 0)).toEqual([0, 0, 0, 0]);
  });

  it("clears only the alpha when erasing, so nothing else is disturbed", () => {
    const fill = region(2, 1, [[0, 0]], { x: 0, y: 0, width: 2, height: 1 });
    const data = patch(2, 1, 255);
    writeRegion(data, fill, paint, true);
    expect(pixel(data, 2, 0, 0)).toEqual([255, 255, 255, 0]);
    expect(pixel(data, 2, 1, 0)).toEqual([255, 255, 255, 255]);
  });

  it("writes nothing for a box with no area", () => {
    const fill = region(2, 2, [[0, 0]], { x: 0, y: 0, width: 0, height: 0 });
    const data = patch(2, 2, 0);
    writeRegion(data, fill, paint, false);
    expect(Array.from(data)).toEqual(Array.from(patch(2, 2, 0)));
  });
});

describe("trimHistory", () => {
  const steps = (...sizes: number[]) => sizes.map((bytes) => ({ bytes }));

  it("keeps everything that fits", () => {
    const list = steps(1, 2, 3);
    expect(trimHistory(list, 24, 100)).toEqual(list);
  });

  it("drops the oldest past the step cap", () => {
    expect(trimHistory(steps(1, 2, 3, 4), 2, 1000)).toEqual(steps(3, 4));
  });

  it("drops the oldest past the byte cap", () => {
    expect(trimHistory(steps(50, 50, 50), 24, 100)).toEqual(steps(50, 50));
  });

  it("keeps the newest step even when it alone busts the budget", () => {
    expect(trimHistory(steps(10, 500), 24, 100)).toEqual(steps(500));
  });

  it("does not change the input", () => {
    const list = steps(1, 2, 3);
    trimHistory(list, 1, 1);
    expect(list).toHaveLength(3);
  });
});

describe("alphaBounds", () => {
  /** A width x height RGBA buffer with the listed pixels made opaque. */
  const buffer = (width: number, height: number, on: [number, number][]) => {
    const data = new Uint8ClampedArray(width * height * 4);
    for (const [x, y] of on) data[(y * width + x) * 4 + 3] = 255;
    return data;
  };

  it("is null when nothing is painted", () => {
    expect(alphaBounds(buffer(4, 4, []), 4, 4)).toBeNull();
  });

  it("boxes a single pixel", () => {
    expect(alphaBounds(buffer(4, 4, [[2, 1]]), 4, 4)).toEqual({ x: 2, y: 1, width: 1, height: 1 });
  });

  it("boxes scattered pixels", () => {
    const data = buffer(8, 8, [
      [1, 2],
      [5, 6],
      [3, 0],
    ]);
    expect(alphaBounds(data, 8, 8)).toEqual({ x: 1, y: 0, width: 5, height: 7 });
  });
});

describe("paddedRegion", () => {
  const image = { width: 1000, height: 1000 };

  it("has no region when nothing is painted", () => {
    expect(paddedRegion(null, 32, image, { width: 512, height: 512 })).toBeNull();
  });

  it("pads the painted box and squares it up for a square target", () => {
    const painted: Rect = { x: 400, y: 400, width: 100, height: 40 };
    const region = paddedRegion(painted, 20, image, { width: 512, height: 512 });
    // 140x80 after padding, grown to 140x140 around the centre
    expect(region).toEqual({ x: 380, y: 350, width: 140, height: 140 });
  });

  it("follows the target's aspect ratio, growing the shorter side", () => {
    const painted: Rect = { x: 500, y: 500, width: 100, height: 100 };
    const region = paddedRegion(painted, 0, image, { width: 200, height: 100 });
    expect(region).toEqual({ x: 450, y: 500, width: 200, height: 100 });
  });

  it("slides a box back inside the picture rather than shrinking it", () => {
    const painted: Rect = { x: 0, y: 0, width: 50, height: 50 };
    const region = paddedRegion(painted, 20, image, { width: 100, height: 100 });
    expect(region).toEqual({ x: 0, y: 0, width: 90, height: 90 });
  });

  it("clips a box bigger than the picture", () => {
    const painted: Rect = { x: 100, y: 100, width: 800, height: 800 };
    const region = paddedRegion(painted, 400, image, { width: 512, height: 512 });
    expect(region).toEqual({ x: 0, y: 0, width: 1000, height: 1000 });
  });

  it("ignores a target with no size and keeps the padded box", () => {
    const painted: Rect = { x: 100, y: 100, width: 60, height: 20 };
    expect(paddedRegion(painted, 10, image, { width: 0, height: 0 })).toEqual({
      x: 90,
      y: 90,
      width: 80,
      height: 40,
    });
  });
});
