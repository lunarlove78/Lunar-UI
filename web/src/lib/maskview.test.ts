import { describe, expect, it } from "vitest";
import {
  clamp,
  clampView,
  LOOSE_KEEP,
  fitScale,
  HOME_VIEW,
  imageToScreen,
  insideImage,
  MAX_ZOOM,
  MIN_ZOOM,
  originOf,
  panBy,
  scaleOf,
  screenToImage,
  zoomAbout,
  type Size,
  type View,
} from "./maskview";

/** A 400x200 picture in a 200x200 box: it fits on width, at half size. */
const IMAGE: Size = { width: 400, height: 200 };
const BOX: Size = { width: 200, height: 200 };

const close = (a: number, b: number) => expect(a).toBeCloseTo(b, 6);

describe("clamp", () => {
  it("holds a value between the bounds", () => {
    expect(clamp(5, 0, 10)).toBe(5);
    expect(clamp(-3, 0, 10)).toBe(0);
    expect(clamp(99, 0, 10)).toBe(10);
  });

  it("falls back to the minimum for NaN, so a bad read cannot poison the view", () => {
    expect(clamp(Number.NaN, 2, 10)).toBe(2);
  });
});

describe("fitScale", () => {
  it("fits on the tighter axis", () => {
    expect(fitScale(IMAGE, BOX)).toBe(0.5);
    expect(fitScale({ width: 200, height: 400 }, BOX)).toBe(0.5);
  });

  it("scales up a picture smaller than the box", () => {
    expect(fitScale({ width: 100, height: 100 }, BOX)).toBe(2);
  });

  it("refuses to divide by a zero dimension", () => {
    expect(fitScale({ width: 0, height: 0 }, BOX)).toBe(1);
    expect(fitScale(IMAGE, { width: 0, height: 0 })).toBe(1);
  });
});

describe("imageToScreen / screenToImage", () => {
  it("centres the fitted image at home", () => {
    // 400x200 at 0.5 is 200x100, so it is centred with 50px of box above it
    expect(imageToScreen({ x: 0, y: 0 }, IMAGE, BOX, HOME_VIEW)).toEqual({ x: 0, y: 50 });
    expect(imageToScreen({ x: 400, y: 200 }, IMAGE, BOX, HOME_VIEW)).toEqual({ x: 200, y: 150 });
  });

  it("round-trips any point under any view", () => {
    const views: View[] = [
      HOME_VIEW,
      { zoom: 2, panX: 30, panY: -12 },
      { zoom: 6.5, panX: -140, panY: 80 },
    ];
    for (const view of views) {
      for (const point of [
        { x: 0, y: 0 },
        { x: 137, y: 61 },
        { x: 400, y: 200 },
      ]) {
        const back = screenToImage(imageToScreen(point, IMAGE, BOX, view), IMAGE, BOX, view);
        close(back.x, point.x);
        close(back.y, point.y);
      }
    }
  });

  it("maps the box centre to the image centre at home", () => {
    const middle = screenToImage({ x: 100, y: 100 }, IMAGE, BOX, HOME_VIEW);
    expect(middle).toEqual({ x: 200, y: 100 });
  });
});

describe("scaleOf", () => {
  it("multiplies the fit by the zoom", () => {
    expect(scaleOf(IMAGE, BOX, { zoom: 4, panX: 0, panY: 0 })).toBe(2);
  });
});

describe("zoomAbout", () => {
  it("keeps the point under the cursor still", () => {
    // zoom 4 puts the picture at 800x400 in a 200x200 box, so both axes have
    // room to pan and the anchor is free to be honoured on both
    const at = { x: 160, y: 130 };
    const before = screenToImage(at, IMAGE, BOX, HOME_VIEW);
    const view = zoomAbout(at, 4, IMAGE, BOX, HOME_VIEW);
    expect(view.zoom).toBe(4);
    const after = screenToImage(at, IMAGE, BOX, view);
    close(after.x, before.x);
    close(after.y, before.y);
  });

  it("lets the clamp win over the anchor when an axis cannot move", () => {
    // at zoom 2 the picture is exactly as tall as the box, so y stays centred
    const view = zoomAbout({ x: 160, y: 130 }, 2, IMAGE, BOX, HOME_VIEW);
    expect(view.panY).toBe(0);
    expect(view.panX).toBeCloseTo(-60, 6);
  });

  it("stays inside the zoom range however hard it is pushed", () => {
    let view = HOME_VIEW;
    for (let i = 0; i < 20; i += 1) view = zoomAbout({ x: 100, y: 100 }, 2, IMAGE, BOX, view);
    expect(view.zoom).toBe(MAX_ZOOM);
    for (let i = 0; i < 20; i += 1) view = zoomAbout({ x: 100, y: 100 }, 0.5, IMAGE, BOX, view);
    expect(view.zoom).toBe(MIN_ZOOM);
  });

  it("comes back to a centred view when it zooms all the way out", () => {
    let view = zoomAbout({ x: 10, y: 10 }, 4, IMAGE, BOX, HOME_VIEW);
    view = zoomAbout({ x: 10, y: 10 }, 0.25, IMAGE, BOX, view);
    expect(view).toEqual(HOME_VIEW);
  });
});

describe("clampView", () => {
  it("pins an axis that still fits to centred", () => {
    const view = clampView(IMAGE, BOX, { zoom: 1, panX: 400, panY: -400 });
    expect(view).toEqual({ zoom: 1, panX: 0, panY: 0 });
  });

  it("lets a zoomed axis pan only as far as its own edge", () => {
    // zoom 2: the picture is 400x200 in a 200x200 box, so x may move 100px
    const view = clampView(IMAGE, BOX, { zoom: 2, panX: 999, panY: 999 });
    expect(view.panX).toBe(100);
    expect(view.panY).toBe(0);
    expect(clampView(IMAGE, BOX, { zoom: 2, panX: -999, panY: 0 }).panX).toBe(-100);
  });

  it("clamps the zoom itself", () => {
    expect(clampView(IMAGE, BOX, { zoom: 99, panX: 0, panY: 0 }).zoom).toBe(MAX_ZOOM);
    expect(clampView(IMAGE, BOX, { zoom: 0.1, panX: 0, panY: 0 }).zoom).toBe(MIN_ZOOM);
  });
});

describe("panBy", () => {
  it("adds the delta and clamps in one step", () => {
    const view = panBy({ x: 40, y: 40 }, IMAGE, BOX, { zoom: 2, panX: 0, panY: 0 });
    expect(view).toEqual({ zoom: 2, panX: 40, panY: 0 });
    expect(panBy({ x: 500, y: 0 }, IMAGE, BOX, view).panX).toBe(100);
  });

  it("cannot move a fitted picture at all", () => {
    expect(panBy({ x: 25, y: 25 }, IMAGE, BOX, HOME_VIEW)).toEqual(HOME_VIEW);
  });
});

describe("insideImage", () => {
  it("accepts the picture and rejects everything past its edges", () => {
    expect(insideImage({ x: 0, y: 0 }, IMAGE)).toBe(true);
    expect(insideImage({ x: 399.9, y: 199.9 }, IMAGE)).toBe(true);
    expect(insideImage({ x: 400, y: 100 }, IMAGE)).toBe(false);
    expect(insideImage({ x: -0.1, y: 100 }, IMAGE)).toBe(false);
    expect(insideImage({ x: 10, y: 200 }, IMAGE)).toBe(false);
  });
});

describe("loose panning", () => {
  it("brings any edge of the picture to the far side, leaving a sliver", () => {
    const right = clampView(IMAGE, BOX, { zoom: 1, panX: 99999, panY: 0 }, true);
    // the picture's left edge sits LOOSE_KEEP pixels inside the box's right edge
    const origin = originOf(IMAGE, BOX, right);
    expect(origin.x).toBeCloseTo(BOX.width - LOOSE_KEEP);
    const left = clampView(IMAGE, BOX, { zoom: 1, panX: -99999, panY: 0 }, true);
    const scale = scaleOf(IMAGE, BOX, left);
    expect(originOf(IMAGE, BOX, left).x + IMAGE.width * scale).toBeCloseTo(LOOSE_KEEP);
  });

  it("can centre an edge of the picture on the screen", () => {
    const scale = scaleOf(IMAGE, BOX, { zoom: 2, panX: 0, panY: 0 });
    const want = (IMAGE.width * scale) / 2;
    const view = panBy({ x: want, y: 0 }, IMAGE, BOX, { zoom: 2, panX: 0, panY: 0 }, true);
    expect(view.panX).toBeCloseTo(want);
    expect(originOf(IMAGE, BOX, view).x).toBeCloseTo(BOX.width / 2);
  });

  it("leaves the strict clamp alone when not asked", () => {
    expect(panBy({ x: 500, y: 0 }, IMAGE, BOX, HOME_VIEW).panX).toBe(0);
  });

  it("zoomAbout stays within the loose limit", () => {
    const view = zoomAbout({ x: 10, y: 10 }, 2, IMAGE, BOX, HOME_VIEW, true);
    expect(Math.abs(view.panX)).toBeLessThanOrEqual((IMAGE.width * 2 * fitScale(IMAGE, BOX) + BOX.width) / 2);
  });
});
