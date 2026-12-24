import { describe, expect, it } from "vitest";
import { centeredFrame, clampFrame, coverScale, frameBox, moveRect, rectFromPoints, resizeRect, zoomFrame, type Handle } from "./cropbox";

describe("fixed crop frame", () => {
  it("centers a landscape image under a square output frame", () => {
    const view = centeredFrame(1600, 800, 512, 512);
    expect(view).toEqual({ scale: .64, x: -256, y: 0 });
    expect(frameBox(view, 1600, 800, 512, 512)).toEqual({ left: 400, top: 0, right: 1200, bottom: 800 });
  });
  it("upscales even a very small image to cover the bucket", () => {
    expect(coverScale(64, 48, 2048, 1024)).toBe(32);
    expect(frameBox(centeredFrame(64, 48, 2048, 1024), 64, 48, 2048, 1024))
      .toEqual({ left: 0, top: 8, right: 64, bottom: 40 });
  });
  it("keeps the same source center while zooming", () => {
    const home = centeredFrame(1200, 800, 600, 600);
    const zoomed = zoomFrame(home, home.scale * 2, 1200, 800, 600, 600);
    const box = frameBox(zoomed, 1200, 800, 600, 600);
    expect((box.left + box.right) / 2).toBe(600);
    expect((box.top + box.bottom) / 2).toBe(400);
    expect(box.right - box.left).toBe(400);
  });
  it("limits zoom to four times source size, while allowing larger minimums", () => {
    const home = centeredFrame(1000, 1000, 500, 500);
    expect(zoomFrame(home, .01, 1000, 1000, 500, 500).scale).toBe(.5);
    expect(zoomFrame(home, 100, 1000, 1000, 500, 500).scale).toBe(4);
    const tiny = centeredFrame(32, 32, 1024, 1024);
    expect(zoomFrame(tiny, 1, 32, 32, 1024, 1024).scale).toBe(32);
  });
  it.each([[1600, 800, 512, 768], [400, 1200, 1024, 512], [48, 32, 4096, 8192], [2048, 2048, 832, 1216]])(
    "clamps drags and zooms inside %ix%i for %ix%i", (iw, ih, fw, fh) => {
      for (const scale of [.01, 1, 2, 4, 1000]) for (const x of [-1e6, 0, 1e6]) for (const y of [-1e6, 0, 1e6]) {
        const view = clampFrame({ scale, x, y }, iw, ih, fw, fh);
        const box = frameBox(view, iw, ih, fw, fh);
        expect(box.left).toBeGreaterThanOrEqual(0); expect(box.top).toBeGreaterThanOrEqual(0);
        expect(box.right).toBeLessThanOrEqual(iw); expect(box.bottom).toBeLessThanOrEqual(ih);
        expect((box.right - box.left) / (box.bottom - box.top)).toBeCloseTo(fw / fh);
      }
    });
});

describe("free crop rectangle", () => {
  const box = { left: 20, top: 30, right: 80, bottom: 70 };
  it("normalizes a backwards drag and clamps it to the image", () => {
    expect(rectFromPoints(90, 80, -10, -20, 100, 100)).toEqual({ left: 0, top: 0, right: 90, bottom: 80 });
  });
  it("keeps fractional rectangles at image edges inside the image", () => {
    const tiny = { left: 99.8, top: 99.9, right: 100, bottom: 100 };
    for (const handle of ["n", "s", "e", "w"] as Handle[]) {
      const next = resizeRect(tiny, handle, 200, 200, 100, 100);
      expect(next.right).toBeLessThanOrEqual(100);
      expect(next.bottom).toBeLessThanOrEqual(100);
    }
  });
  it("moves the rectangle without changing its size at the edge", () => {
    expect(moveRect(box, 1000, -1000, 100, 100)).toEqual({ left: 40, top: 0, right: 100, bottom: 40 });
  });
  it("keeps an aspect-locked drag inside the image", () => {
    expect(rectFromPoints(20, 20, 200, 100, 100, 100, 2)).toEqual({ left: 20, top: 20, right: 100, bottom: 60 });
  });
  it.each(["nw", "n", "ne", "e", "se", "s", "sw", "w"] as Handle[])("resizes the %s handle within bounds", (handle) => {
    for (const x of [-100, 50, 200]) for (const y of [-100, 50, 200]) {
      const next = resizeRect(box, handle, x, y, 100, 100);
      expect(next.left).toBeGreaterThanOrEqual(0); expect(next.top).toBeGreaterThanOrEqual(0);
      expect(next.right).toBeLessThanOrEqual(100); expect(next.bottom).toBeLessThanOrEqual(100);
      expect(next.right).toBeGreaterThanOrEqual(next.left); expect(next.bottom).toBeGreaterThanOrEqual(next.top);
    }
  });
  it.each(["nw", "n", "ne", "e", "se", "s", "sw", "w"] as Handle[])("preserves aspect using the %s handle", (handle) => {
    const next = resizeRect(box, handle, 95, 95, 100, 100, 1.5);
    expect((next.right - next.left) / (next.bottom - next.top)).toBeCloseTo(1.5);
    expect(next.right).toBeLessThanOrEqual(100); expect(next.bottom).toBeLessThanOrEqual(100);
  });
});
