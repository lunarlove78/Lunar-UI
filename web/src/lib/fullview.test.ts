import { describe, expect, it } from "vitest";
import { fullClamp, fullOrigin, fullPan, fullZoom } from "./fullview";
import { HOME_VIEW } from "./maskview";

// a portrait picture fitted into a landscape window
const shown = { width: 400, height: 800 };
const stage = { width: 1600, height: 800 };

describe("fullview", () => {
  it("centres the fitted picture at zoom 1", () => {
    expect(fullOrigin(shown, stage, HOME_VIEW)).toEqual({ x: 600, y: 0 });
  });

  it("lets a zoomed picture grow past the shape it was fitted to", () => {
    const view = fullZoom({ x: 800, y: 400 }, 3, shown, stage, HOME_VIEW);
    expect(view.zoom).toBe(3);
    // 1200 wide now: wider than the 400 it was fitted to, inside the 1600 stage
    expect(fullOrigin(shown, stage, view).x).toBe(200);
  });

  it("holds the point under the pointer still while zooming", () => {
    const at = { x: 700, y: 200 };
    const view = fullZoom(at, 2, shown, stage, HOME_VIEW);
    const before = { x: (at.x - 600) / 1, y: (at.y - 0) / 1 };
    const origin = fullOrigin(shown, stage, view);
    expect((at.y - origin.y) / view.zoom).toBeCloseTo(before.y);
    // the picture is still narrower than the stage, so it stays centred across
    expect(origin.x).toBe(400);
  });

  it("only pans as far as the picture overhangs the stage", () => {
    const zoomed = { zoom: 2, panX: 0, panY: 0 };
    // 800 wide in a 1600 stage: no room to pan across. 1600 tall in 800: 400 each way.
    expect(fullPan({ x: 500, y: 900 }, shown, stage, zoomed)).toEqual({
      zoom: 2,
      panX: 0,
      panY: 400,
    });
  });

  it("never zooms out past the fit or in past the limit", () => {
    expect(fullZoom({ x: 0, y: 0 }, 0.1, shown, stage, HOME_VIEW).zoom).toBe(1);
    expect(fullZoom({ x: 0, y: 0 }, 100, shown, stage, HOME_VIEW).zoom).toBe(8);
    expect(fullClamp(shown, stage, { zoom: 1, panX: 50, panY: 50 })).toEqual(HOME_VIEW);
  });
});
