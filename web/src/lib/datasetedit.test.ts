import { describe, expect, it } from "vitest";
import { captionDelta, commaTags, editCaption, selectRels } from "./datasetedit";

describe("selected caption edits", () => {
  it("compares case, whitespace and underscores equally", () => {
    expect(captionDelta("Blue_Hair, red   hat, a", "blue hair, RED_HAT, a")).toEqual({ add: [], remove: [] });
  });
  it("returns only added and removed comma tags, keeping spelling", () => {
    expect(captionDelta("a, blue_hair, a", " A, Green Eyes, Green Eyes, "))
      .toEqual({ add: ["Green Eyes"], remove: ["blue_hair"] });
  });
  it("handles missing captions and empty drafts", () => {
    expect(captionDelta("", "a")).toEqual({ add: ["a"], remove: [] });
    expect(captionDelta("a", "")).toEqual({ add: [], remove: ["a"] });
  });
  it("deduplicates equivalent requested tags", () => {
    expect(commaTags(" , a, blue_hair, BLUE HAIR, a, ")).toEqual(["a", "BLUE HAIR"]);
  });
  it("applies edits without copying unrelated preview tags", () => {
    const delta = captionDelta("blue hair, hat", "blue hair, scarf");
    expect(editCaption("red hair, HAT, coat", delta.add, delta.remove)).toBe("red hair, coat, scarf");
    expect(editCaption("red hair, scarf", delta.add, delta.remove)).toBe("red hair, scarf");
  });
});

describe("grid selection", () => {
  const rels = ["a", "b", "c", "d"];
  it("plain click replaces and Ctrl toggles", () => {
    expect([...selectRels(rels, new Set(["a", "b"]), "c", "a", false, false)]).toEqual(["c"]);
    expect([...selectRels(rels, new Set(["a"]), "c", "a", true, false)]).toEqual(["a", "c"]);
    expect([...selectRels(rels, new Set(["a", "c"]), "c", "a", true, false)]).toEqual(["a"]);
  });
  it("selects a reverse range from the anchor", () => {
    expect([...selectRels(rels, new Set(["d"]), "b", "d", false, true)]).toEqual(["b", "c", "d"]);
  });
  it("Ctrl+Shift extends and a filtered-out anchor starts a new range", () => {
    expect([...selectRels(rels, new Set(["a"]), "d", "c", true, true)]).toEqual(["a", "c", "d"]);
    expect([...selectRels(["b", "d"], new Set(["a"]), "d", "a", false, true)]).toEqual(["d"]);
  });
});
