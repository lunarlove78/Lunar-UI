import { describe, expect, it } from "vitest";
import {
  BRUSH_MAX,
  BRUSH_MIN,
  BRUSH_SLIDER_MAX,
  FILL_THRESHOLD_DEFAULT,
  FILL_THRESHOLD_MAX,
  brushSizeAt,
  brushSliderAt,
  fieldFlood,
  fillField,
  fillTolerance,
  floodFill,
  nudgeBrush,
  type Pixels,
} from "./sketch";

/** A tiny image from a grid of colours, one letter per pixel. */
function pixels(rows: string[], palette: Record<string, [number, number, number, number]>): Pixels {
  const height = rows.length;
  const width = rows[0].length;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const colour = palette[rows[y][x]];
      const at = (y * width + x) * 4;
      data[at] = colour[0];
      data[at + 1] = colour[1];
      data[at + 2] = colour[2];
      data[at + 3] = colour[3];
    }
  }
  return { data, width, height };
}

const BLACK: [number, number, number, number] = [0, 0, 0, 255];
const WHITE: [number, number, number, number] = [255, 255, 255, 255];
const NEARLY: [number, number, number, number] = [10, 6, 0, 255];

/** The mask as the same letter grid, for readable expectations. */
function shape(mask: Uint8Array, width: number, height: number): string[] {
  const rows: string[] = [];
  for (let y = 0; y < height; y += 1) {
    let row = "";
    for (let x = 0; x < width; x += 1) row += mask[y * width + x] ? "#" : ".";
    rows.push(row);
  }
  return rows;
}

describe("floodFill", () => {
  it("takes only the exact colour at tolerance zero", () => {
    const image = pixels(["aabaa"], { a: BLACK, b: WHITE });
    const fill = floodFill(image, 0, 0, 0);
    expect(fill).not.toBeNull();
    expect(shape(fill!.mask, 5, 1)).toEqual(["##..."]);
    expect(fill!.bounds).toEqual({ x: 0, y: 0, width: 2, height: 1 });
  });

  it("stops at a wall rather than wrapping around a row", () => {
    const image = pixels(["aba", "aba", "aaa"], { a: BLACK, b: WHITE });
    const fill = floodFill(image, 0, 0, 0);
    // the two columns join along the bottom row, so all of the black is one area
    expect(shape(fill!.mask, 3, 3)).toEqual(["#.#", "#.#", "###"]);
    expect(fill!.bounds).toEqual({ x: 0, y: 0, width: 3, height: 3 });
  });

  it("does not cross a wall that closes the area off", () => {
    const image = pixels(["aab", "aab", "bbb"], { a: BLACK, b: WHITE });
    const fill = floodFill(image, 0, 0, 0);
    expect(shape(fill!.mask, 3, 3)).toEqual(["##.", "##.", "..."]);
    expect(fill!.bounds).toEqual({ x: 0, y: 0, width: 2, height: 2 });
  });

  it("spreads across near colours once the tolerance allows it", () => {
    const image = pixels(["aana"], { a: BLACK, n: NEARLY });
    expect(shape(floodFill(image, 0, 0, 0)!.mask, 4, 1)).toEqual(["##.."]);
    expect(shape(floodFill(image, 0, 0, 16)!.mask, 4, 1)).toEqual(["####"]);
  });

  it("fills everything when the tolerance is wide open", () => {
    const image = pixels(["ab", "ba"], { a: BLACK, b: WHITE });
    const fill = floodFill(image, 1, 1, 255);
    expect(shape(fill!.mask, 2, 2)).toEqual(["##", "##"]);
  });

  it("has nothing to say about a seed off the image", () => {
    const image = pixels(["aa"], { a: BLACK });
    expect(floodFill(image, -1, 0, 0)).toBeNull();
    expect(floodFill(image, 0, 4, 0)).toBeNull();
  });
});

describe("fillTolerance", () => {
  it("is the seed colour and nothing else at zero", () => {
    expect(fillTolerance(0)).toBe(0);
  });

  it("opens up to the whole range as the threshold rises", () => {
    expect(fillTolerance(FILL_THRESHOLD_MAX)).toBe(255);
    let last = -1;
    for (let t = 0; t <= FILL_THRESHOLD_MAX; t += 1) {
      const tol = fillTolerance(t);
      expect(tol).toBeGreaterThanOrEqual(last);
      last = tol;
    }
  });

  it("gives the low end the fine steps", () => {
    expect(fillTolerance(FILL_THRESHOLD_MAX / 2)).toBeLessThan(128);
    expect(fillTolerance(FILL_THRESHOLD_DEFAULT)).toBeGreaterThan(0);
  });

  it("stays inside the range whatever it is handed", () => {
    expect(fillTolerance(-20)).toBe(0);
    expect(fillTolerance(400)).toBe(255);
  });
});

describe("fillField and fieldFlood", () => {
  it("measures every pixel against the one under the cursor", () => {
    const image = pixels(["an", "bb"], { a: BLACK, n: NEARLY, b: WHITE });
    const field = fillField(image, 0, 0)!;
    expect(field.seed).toEqual({ x: 0, y: 0 });
    expect(Array.from(field.distance)).toEqual([0, 10, 255, 255]);
  });

  it("has nothing to measure from a seed off the image", () => {
    const image = pixels(["aa"], { a: BLACK });
    expect(fillField(image, -1, 0)).toBeNull();
    expect(fillField(image, 0, 9)).toBeNull();
  });

  it("takes only the seed colour at tolerance zero", () => {
    const field = fillField(pixels(["aana"], { a: BLACK, n: NEARLY }), 0, 0)!;
    expect(shape(fieldFlood(field, 0).mask, 4, 1)).toEqual(["##.."]);
  });

  it("spreads further as the tolerance grows, over one measurement", () => {
    const field = fillField(pixels(["aana"], { a: BLACK, n: NEARLY }), 0, 0)!;
    expect(shape(fieldFlood(field, 9).mask, 4, 1)).toEqual(["##.."]);
    expect(shape(fieldFlood(field, 10).mask, 4, 1)).toEqual(["####"]);
    // and back again: the field is not consumed by a flood over it
    expect(shape(fieldFlood(field, 0).mask, 4, 1)).toEqual(["##.."]);
  });

  it("stops at a boundary however wide the tolerance is", () => {
    // white walls the black off, and nothing under 255 can cross them
    const field = fillField(pixels(["aab", "aab", "bbb"], { a: BLACK, b: WHITE }), 0, 0)!;
    expect(shape(fieldFlood(field, 254).mask, 3, 3)).toEqual(["##.", "##.", "..."]);
    expect(fieldFlood(field, 254).bounds).toEqual({ x: 0, y: 0, width: 2, height: 2 });
  });

  it("reaches nothing it cannot walk to, near colour or not", () => {
    const image = pixels(["aba", "aba", "aba"], { a: BLACK, b: WHITE });
    const field = fillField(image, 0, 0)!;
    expect(shape(fieldFlood(field, 100).mask, 3, 3)).toEqual(["#..", "#..", "#.."]);
  });
});

describe("the brush size curve", () => {
  it("runs from the smallest brush to the largest", () => {
    expect(brushSizeAt(0)).toBe(BRUSH_MIN);
    expect(brushSizeAt(BRUSH_SLIDER_MAX)).toBe(BRUSH_MAX);
    expect(brushSliderAt(BRUSH_MIN)).toBe(0);
    expect(brushSliderAt(BRUSH_MAX)).toBe(BRUSH_SLIDER_MAX);
  });

  it("never goes backwards along the track", () => {
    let last = 0;
    for (let t = 0; t <= BRUSH_SLIDER_MAX; t += 1) {
      const size = brushSizeAt(t);
      expect(size).toBeGreaterThanOrEqual(last);
      last = size;
    }
  });

  it("is not linear: the low end gets as much of the track as the high end", () => {
    const half = brushSizeAt(BRUSH_SLIDER_MAX / 2);
    expect(half).toBeLessThan((BRUSH_MIN + BRUSH_MAX) / 2);
    expect(half).toBeGreaterThan(BRUSH_MIN);
  });

  it("round-trips every whole size", () => {
    for (let size = BRUSH_MIN; size <= BRUSH_MAX; size += 1) {
      expect(brushSizeAt(brushSliderAt(size))).toBe(size);
    }
  });

  it("stays inside the range whatever it is handed", () => {
    expect(brushSizeAt(-500)).toBe(BRUSH_MIN);
    expect(brushSizeAt(BRUSH_SLIDER_MAX * 3)).toBe(BRUSH_MAX);
    expect(brushSliderAt(0)).toBe(0);
    expect(brushSliderAt(9000)).toBe(BRUSH_SLIDER_MAX);
  });
});

describe("nudgeBrush", () => {
  it("always moves by at least a pixel", () => {
    for (let size = BRUSH_MIN; size < BRUSH_MAX; size += 1) {
      expect(nudgeBrush(size, 80)).toBeGreaterThan(size);
    }
    for (let size = BRUSH_MIN + 1; size <= BRUSH_MAX; size += 1) {
      expect(nudgeBrush(size, -80)).toBeLessThan(size);
    }
  });

  it("stops at the ends", () => {
    expect(nudgeBrush(BRUSH_MIN, -80)).toBe(BRUSH_MIN);
    expect(nudgeBrush(BRUSH_MAX, 80)).toBe(BRUSH_MAX);
  });

  it("steps by a share of the size, not a fixed number of pixels", () => {
    expect(nudgeBrush(100, 80) - 100).toBeGreaterThan(nudgeBrush(10, 80) - 10);
  });
});
