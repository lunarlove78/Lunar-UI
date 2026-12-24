import { describe, expect, it } from "vitest";
import { mergeRecent, RECENT_MAX } from "./recentloras";

describe("mergeRecent", () => {
  it("puts the latest job first, in the order that job held them", () => {
    expect(mergeRecent(["old"], ["a", "b"])).toEqual(["a", "b", "old"]);
  });

  it("moves a file used again to the front rather than listing it twice", () => {
    expect(mergeRecent(["a", "b", "c"], ["C"])).toEqual(["C", "a", "b"]);
  });

  it("keeps at most the cap and drops anything that is not a name", () => {
    const many = Array.from({ length: 40 }, (_, i) => `l${i}`);
    expect(mergeRecent(many, [])).toHaveLength(RECENT_MAX);
    expect(mergeRecent(["a", "", 3 as unknown as string], [])).toEqual(["a"]);
  });
});
