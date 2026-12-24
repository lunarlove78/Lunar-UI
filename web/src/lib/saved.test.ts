import { describe as group, expect, it } from "vitest";
import { savedLabel } from "./outputs";

group("what a Save control reports", () => {
  it("says it plainly for one image", () => {
    expect(savedLabel(1, 0, false)).toBe("Saved");
    expect(savedLabel(0, 1, false)).toBe("Already saved");
  });

  it("counts for a batch, and names the ones that were there already", () => {
    expect(savedLabel(3, 0, true)).toBe("Saved 3");
    expect(savedLabel(2, 1, true)).toBe("Saved 2, 1 already");
    expect(savedLabel(0, 4, true)).toBe("4 already saved");
  });
});
