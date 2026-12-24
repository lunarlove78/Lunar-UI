import { describe, expect, it } from "vitest";

import { GROUPS, MAX, MIN, sameSize, sizeLabel, STEP } from "./respresets";

const every = GROUPS.flatMap((group) => group.sizes);

describe("the sizes", () => {
  it("are sixteen pairs under three headings", () => {
    expect(GROUPS.map((group) => group.label)).toEqual(["Square", "Portrait", "Landscape"]);
    expect(GROUPS.map((group) => group.sizes.length)).toEqual([4, 6, 6]);
    expect(every).toHaveLength(16);
  });

  it("lists no pair twice", () => {
    const labels = every.map(sizeLabel);
    expect(new Set(labels).size).toBe(labels.length);
  });

  it("are all inside the slider's range and on its step", () => {
    for (const size of every) {
      for (const side of [size.w, size.h]) {
        expect(side).toBeGreaterThanOrEqual(MIN);
        expect(side).toBeLessThanOrEqual(MAX);
        expect(side % STEP).toBe(0);
      }
    }
  });

  it("are built from the four sides only", () => {
    for (const size of every) {
      expect([1024, 1152, 1280, 1536]).toContain(size.w);
      expect([1024, 1152, 1280, 1536]).toContain(size.h);
    }
  });

  it("puts each pair under the heading its shape says", () => {
    const shape = (label: string) => GROUPS.find((group) => group.label === label)!.sizes;
    for (const size of shape("Square")) expect(size.w).toBe(size.h);
    for (const size of shape("Portrait")) expect(size.h).toBeGreaterThan(size.w);
    for (const size of shape("Landscape")) expect(size.w).toBeGreaterThan(size.h);
  });

  it("gives every portrait the same pair wide", () => {
    const wide = new Set(
      GROUPS.find((group) => group.label === "Landscape")!.sizes.map(sizeLabel),
    );
    for (const size of GROUPS.find((group) => group.label === "Portrait")!.sizes) {
      expect(wide).toContain(sizeLabel({ w: size.h, h: size.w }));
    }
  });
});

describe("labels", () => {
  it("read as width by height", () => {
    expect(sizeLabel({ w: 1024, h: 1536 })).toBe("1024×1536");
  });

  it("match only the exact pair", () => {
    expect(sameSize({ w: 1024, h: 1536 }, 1024, 1536)).toBe(true);
    expect(sameSize({ w: 1024, h: 1536 }, 1536, 1024)).toBe(false);
  });
});
