import { describe, expect, it } from "vitest";

import { commitsImmediately } from "./spinner";

describe("commitsImmediately", () => {
  it("is true for a spinner click or an arrow key: no inputType at all", () => {
    expect(commitsImmediately({})).toBe(true);
    expect(commitsImmediately({ inputType: "" })).toBe(true);
    expect(commitsImmediately({ inputType: undefined })).toBe(true);
    expect(commitsImmediately({ inputType: null })).toBe(true);
  });

  it("is false while something is being typed", () => {
    expect(commitsImmediately({ inputType: "insertText" })).toBe(false);
    expect(commitsImmediately({ inputType: "deleteContentBackward" })).toBe(false);
    expect(commitsImmediately({ inputType: "insertFromPaste" })).toBe(false);
  });

  it("does not throw on a missing event", () => {
    expect(commitsImmediately(null)).toBe(true);
    expect(commitsImmediately(undefined)).toBe(true);
  });
});
