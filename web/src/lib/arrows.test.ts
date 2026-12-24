import { describe as group, expect, it } from "vitest";
import {
  arrowDirection,
  arrowsBlocked,
  galleryTabOf,
  lightboxAction,
  nextSelection,
} from "./arrows";

const target = (patch: Partial<Parameters<typeof arrowsBlocked>[0]> = {}) => ({
  tag: "body",
  editable: false,
  inSource: false,
  ...patch,
});

group("which way the key points", () => {
  it("reads the two arrows and nothing else", () => {
    expect(arrowDirection("ArrowLeft")).toBe(-1);
    expect(arrowDirection("ArrowRight")).toBe(1);
    expect(arrowDirection("ArrowUp")).toBeNull();
    expect(arrowDirection("a")).toBeNull();
  });
});

group("whose gallery moves", () => {
  it("is the tab in view, when that tab has one", () => {
    expect(galleryTabOf("txt2img")).toBe("txt2img");
    expect(galleryTabOf("img2img")).toBe("img2img");
    expect(galleryTabOf("inpaint")).toBe("inpaint");
    expect(galleryTabOf("extras")).toBe("extras");
  });

  it("is nobody's on the tabs without results", () => {
    expect(galleryTabOf("pnginfo")).toBeNull();
    expect(galleryTabOf("settings")).toBeNull();
  });
});

group("when the keystroke belongs to something else", () => {
  it("lets a plain arrow on the page through", () => {
    expect(arrowsBlocked(target())).toBe(false);
    expect(arrowsBlocked(target({ tag: "button" }))).toBe(false);
  });

  it("leaves a box being typed in alone", () => {
    expect(arrowsBlocked(target({ tag: "input" }))).toBe(true);
    expect(arrowsBlocked(target({ tag: "textarea" }))).toBe(true);
    expect(arrowsBlocked(target({ tag: "select" }))).toBe(true);
    expect(arrowsBlocked(target({ editable: true }))).toBe(true);
  });

  it("leaves the mask canvas and the source box alone", () => {
    expect(arrowsBlocked(target({ tag: "canvas", inSource: true }))).toBe(true);
    expect(arrowsBlocked(target({ tag: "button", inSource: true }))).toBe(true);
  });

  it("never steals a shortcut from a modifier", () => {
    expect(arrowsBlocked(target(), { ctrlKey: true })).toBe(true);
    expect(arrowsBlocked(target(), { metaKey: true })).toBe(true);
    expect(arrowsBlocked(target(), { altKey: true })).toBe(true);
    expect(arrowsBlocked(target(), { shiftKey: true })).toBe(true);
  });
});

group("where the selection lands", () => {
  it("walks one image at a time", () => {
    expect(nextSelection(0, 4, 1)).toBe(1);
    expect(nextSelection(2, 4, -1)).toBe(1);
  });

  it("does not wrap at either end", () => {
    expect(nextSelection(3, 4, 1)).toBeNull();
    expect(nextSelection(0, 4, -1)).toBeNull();
  });

  it("has nowhere to go with one image or none", () => {
    expect(nextSelection(0, 1, 1)).toBeNull();
    expect(nextSelection(0, 0, -1)).toBeNull();
  });

  it("starts from the clamped selection when the stored one is stale", () => {
    expect(nextSelection(9, 4, -1)).toBe(2);
    expect(nextSelection(-3, 4, 1)).toBe(1);
  });
});

group("what the open lightbox does with a key", () => {
  it("steps forward and back through the images", () => {
    expect(lightboxAction("ArrowRight", 0, 4, target())).toEqual({ kind: "step", index: 1 });
    expect(lightboxAction("ArrowLeft", 2, 4, target())).toEqual({ kind: "step", index: 1 });
  });

  it("clamps at both ends rather than wrapping", () => {
    expect(lightboxAction("ArrowRight", 3, 4, target())).toBeNull();
    expect(lightboxAction("ArrowLeft", 0, 4, target())).toBeNull();
    expect(lightboxAction("ArrowRight", 0, 1, target())).toBeNull();
  });

  it("takes S for the save, with no modifier on it", () => {
    expect(lightboxAction("s", 0, 3, target())).toEqual({ kind: "save" });
    expect(lightboxAction("s", 0, 0, target())).toBeNull();
    expect(lightboxAction("s", 0, 3, target(), { ctrlKey: true })).toBeNull();
    expect(lightboxAction("s", 0, 3, target(), { shiftKey: true })).toBeNull();
  });

  it("leaves every other key alone", () => {
    expect(lightboxAction("ArrowUp", 0, 4, target())).toBeNull();
    expect(lightboxAction("a", 0, 4, target())).toBeNull();
  });

  it("keeps its hands off while something is being typed in", () => {
    expect(lightboxAction("ArrowRight", 0, 4, target({ tag: "textarea" }))).toBeNull();
    expect(lightboxAction("s", 0, 4, target({ tag: "input" }))).toBeNull();
    expect(lightboxAction("s", 0, 4, target({ editable: true }))).toBeNull();
  });
});
