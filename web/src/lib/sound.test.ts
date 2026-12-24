import { describe, expect, it } from "vitest";
import { doneVolume, shouldPlayDone } from "./sound";

describe("shouldPlayDone", () => {
  it("chimes for this page's own clean finish, once it has been asked to", () => {
    expect(shouldPlayDone(true, "completed", true)).toBe(true);
  });

  it("stays quiet unless the setting says so", () => {
    expect(shouldPlayDone(true, "completed", false)).toBe(false);
    // unset is not "yes": nothing makes a noise until it is turned on
    expect(shouldPlayDone(true, "completed", undefined)).toBe(false);
    expect(shouldPlayDone(true, "completed", "true")).toBe(false);
  });

  it("stays quiet for a job this page did not post", () => {
    expect(shouldPlayDone(false, "completed", true)).toBe(false);
  });

  it("stays quiet for anything but a clean finish", () => {
    for (const status of ["error", "interrupted", "cancelled", "running", "queued"]) {
      expect(shouldPlayDone(true, status, true)).toBe(false);
    }
  });
});

describe("doneVolume", () => {
  it("keeps a level that is already legal", () => {
    expect(doneVolume(0)).toBe(0);
    expect(doneVolume(60)).toBe(60);
    expect(doneVolume(100)).toBe(100);
  });

  it("pulls a level into range and onto a whole number", () => {
    expect(doneVolume(-20)).toBe(0);
    expect(doneVolume(400)).toBe(100);
    expect(doneVolume(62.4)).toBe(62);
  });

  it("reads anything unusable as the default", () => {
    expect(doneVolume(undefined)).toBe(60);
    expect(doneVolume("60")).toBe(60);
    expect(doneVolume(NaN)).toBe(60);
  });
});
