import { describe, expect, it } from "vitest";
import {
  HISTORY_BYTE_LIMIT,
  HARDNESS_MIN,
  HISTORY_LIMIT,
  MIN_SPACING,
  SPACING_RATIO,
  applyLayerStep,
  compositeAlpha,
  containedPoint,
  dabSpacing,
  dropStackIndex,
  falloffAlpha,
  fitHistory,
  flattenPixel,
  gradientStops,
  overlayAlpha,
  smudgeBlend,
  smudgeCarry,
  walkSegment,
  type Layer,
  type LayerPixel,
  type LayerStack,
  type Step,
} from "./sketch";

describe("dabSpacing", () => {
  it("is a fixed fraction of the brush", () => {
    expect(dabSpacing(100)).toBeCloseTo(100 * SPACING_RATIO);
    expect(dabSpacing(48)).toBeCloseTo(7.2);
  });

  it("never falls under the floor", () => {
    expect(dabSpacing(1)).toBe(MIN_SPACING);
    expect(dabSpacing(0)).toBe(MIN_SPACING);
  });
});

describe("walkSegment", () => {
  it("places dabs one spacing apart along the line", () => {
    const walk = walkSegment({ x: 0, y: 0 }, { x: 10, y: 0 }, 2);
    expect(walk.points.map((p) => p.x)).toEqual([2, 4, 6, 8, 10]);
    expect(walk.points.every((p) => p.y === 0)).toBe(true);
    expect(walk.carry).toBeCloseTo(0);
  });

  it("keeps the spacing even across segments through the carry", () => {
    const first = walkSegment({ x: 0, y: 0 }, { x: 3, y: 0 }, 2);
    expect(first.points.map((p) => p.x)).toEqual([2]);
    expect(first.carry).toBeCloseTo(1);
    const second = walkSegment({ x: 3, y: 0 }, { x: 9, y: 0 }, 2, first.carry);
    expect(second.points.map((p) => p.x)).toEqual([4, 6, 8]);
    expect(second.carry).toBeCloseTo(1);
  });

  it("banks a move too short for a dab", () => {
    const walk = walkSegment({ x: 0, y: 0 }, { x: 1, y: 0 }, 4, 0.5);
    expect(walk.points).toEqual([]);
    expect(walk.carry).toBeCloseTo(1.5);
  });

  it("does nothing when the pointer has not moved", () => {
    const walk = walkSegment({ x: 5, y: 5 }, { x: 5, y: 5 }, 2, 0.75);
    expect(walk.points).toEqual([]);
    expect(walk.carry).toBe(0.75);
  });

  it("walks a diagonal at the same spacing", () => {
    const walk = walkSegment({ x: 0, y: 0 }, { x: 6, y: 8 }, 5);
    expect(walk.points).toHaveLength(2);
    expect(walk.points[0].x).toBeCloseTo(3);
    expect(walk.points[0].y).toBeCloseTo(4);
    expect(walk.points[1].x).toBeCloseTo(6);
    expect(walk.points[1].y).toBeCloseTo(8);
  });
});

describe("falloffAlpha", () => {
  it("is solid at the centre and nothing at the rim", () => {
    expect(falloffAlpha(0, 10, 0.5)).toBe(1);
    expect(falloffAlpha(10, 10, 0.5)).toBe(0);
    expect(falloffAlpha(11, 10, 0.5)).toBe(0);
  });

  it("holds full strength out to the hardness, then falls", () => {
    expect(falloffAlpha(5, 10, 0.5)).toBe(1);
    expect(falloffAlpha(7.5, 10, 0.5)).toBeCloseTo(0.5);
    expect(falloffAlpha(9, 10, 0.5)).toBeLessThan(0.5);
  });

  it("is a hard disc at hardness 1 and soft all the way in at 0", () => {
    expect(falloffAlpha(9.99, 10, 1)).toBe(1);
    expect(falloffAlpha(10, 10, 1)).toBe(0);
    expect(falloffAlpha(0.01, 10, 0)).toBeLessThan(1);
    expect(falloffAlpha(5, 10, 0)).toBeCloseTo(0.5);
  });

  it("never rises as the distance grows, at any hardness", () => {
    for (const hardness of [0, 0.25, 0.5, 0.75, 1]) {
      let previous = Infinity;
      for (let d = 0; d <= 10; d += 0.25) {
        const alpha = falloffAlpha(d, 10, hardness);
        expect(alpha).toBeLessThanOrEqual(previous + 1e-9);
        expect(alpha).toBeGreaterThanOrEqual(0);
        expect(alpha).toBeLessThanOrEqual(1);
        previous = alpha;
      }
    }
  });

  it("has no brush at all without a radius", () => {
    expect(falloffAlpha(0, 0, 1)).toBe(0);
  });
});

describe("gradientStops", () => {
  it("runs from solid at the centre to nothing at the rim", () => {
    const stops = gradientStops(0.5);
    expect(stops[0]).toEqual({ offset: 0, alpha: 1 });
    expect(stops[stops.length - 1].offset).toBe(1);
    expect(stops[stops.length - 1].alpha).toBe(0);
  });

  it("is solid to the rim when the brush is fully hard", () => {
    expect(gradientStops(1)).toEqual([
      { offset: 0, alpha: 1 },
      { offset: 1, alpha: 1 },
    ]);
  });

  it("keeps the offsets and the alphas in step with the profile", () => {
    for (const hardness of [0, 0.4, 0.8]) {
      const stops = gradientStops(hardness);
      let lastOffset = -1;
      let lastAlpha = Infinity;
      for (const stop of stops) {
        expect(stop.offset).toBeGreaterThanOrEqual(lastOffset);
        expect(stop.alpha).toBeLessThanOrEqual(lastAlpha + 1e-9);
        expect(stop.alpha).toBeCloseTo(falloffAlpha(stop.offset, 1, hardness), 6);
        lastOffset = stop.offset;
        lastAlpha = stop.alpha;
      }
    }
  });

  it("marks where a hard edge begins", () => {
    expect(gradientStops(0.8).some((stop) => stop.offset === 0.8 && stop.alpha === 1)).toBe(true);
  });
});

describe("the opacity cap", () => {
  it("never passes the chosen opacity however many dabs overlap", () => {
    for (const opacity of [0.1, 0.35, 1]) {
      let buffered = 0;
      for (let dab = 0; dab < 50; dab += 1) {
        buffered = overlayAlpha(buffered, 0.6);
        expect(buffered).toBeLessThanOrEqual(1);
        expect(compositeAlpha(buffered, opacity)).toBeLessThanOrEqual(opacity + 1e-12);
      }
      // a stroke that piled up to full strength lands exactly on the opacity
      expect(compositeAlpha(buffered, opacity)).toBeCloseTo(opacity, 6);
    }
  });

  it("scales a partial dab by the opacity", () => {
    expect(compositeAlpha(0.5, 0.4)).toBeCloseTo(0.2);
    expect(compositeAlpha(0, 1)).toBe(0);
  });

  it("clamps rather than trusting its caller", () => {
    expect(compositeAlpha(2, 2)).toBe(1);
    expect(compositeAlpha(-1, 0.5)).toBe(0);
  });
});

describe("the smudge", () => {
  it("presses the held colour in by alpha times strength", () => {
    expect(smudgeBlend(0, 100, 1, 1)).toBeCloseTo(100);
    expect(smudgeBlend(0, 100, 0.5, 1)).toBeCloseTo(50);
    expect(smudgeBlend(0, 100, 1, 0.5)).toBeCloseTo(50);
    expect(smudgeBlend(40, 100, 0, 1)).toBe(40);
  });

  it("holds the picked-up colour longer at a high strength", () => {
    expect(smudgeCarry(100, 0, 1)).toBeCloseTo(100);
    expect(smudgeCarry(100, 0, 0)).toBeCloseTo(0);
    expect(smudgeCarry(100, 0, 0.5)).toBeCloseTo(50);
  });

  it("lets the rim of the brush pick up less than its centre", () => {
    expect(smudgeCarry(100, 0, 0.5, 0.25)).toBeCloseTo(87.5);
    expect(smudgeCarry(100, 0, 0.5, 0)).toBe(100);
  });

  it("fades a drag out over a run of steps rather than repeating a block", () => {
    let held = 255;
    const seen: number[] = [];
    for (let step = 0; step < 6; step += 1) {
      seen.push(smudgeBlend(0, held, 1, 0.5));
      held = smudgeCarry(held, 0, 0.5);
    }
    for (let i = 1; i < seen.length; i += 1) expect(seen[i]).toBeLessThan(seen[i - 1]);
    expect(seen[seen.length - 1]).toBeLessThan(seen[0] / 4);
  });
});

describe("the softest hardness", () => {
  it("starts falling at the centre, with no flat core", () => {
    expect(falloffAlpha(0, 10, HARDNESS_MIN)).toBe(1);
    expect(falloffAlpha(1, 10, HARDNESS_MIN)).toBeLessThan(0.95);
    expect(falloffAlpha(1, 10, HARDNESS_MIN)).toBeLessThan(falloffAlpha(1, 10, 0));
  });

  it("fades as a long tail, far below the plain ramp at mid radius", () => {
    expect(falloffAlpha(5, 10, HARDNESS_MIN)).toBeLessThan(0.1);
    expect(falloffAlpha(5, 10, HARDNESS_MIN)).toBeGreaterThan(0);
    expect(falloffAlpha(8, 10, HARDNESS_MIN)).toBeLessThan(0.001);
  });

  it("reaches nothing at the rim smoothly, with no step to see", () => {
    expect(falloffAlpha(10, 10, HARDNESS_MIN)).toBe(0);
    // the last tenth of the radius moves the alpha by almost nothing
    expect(falloffAlpha(9, 10, HARDNESS_MIN)).toBeLessThan(1e-4);
  });

  it("never rises, and gets softer the further below 0 it goes", () => {
    for (const hardness of [HARDNESS_MIN, -0.5, -0.1]) {
      let previous = Infinity;
      for (let d = 0; d <= 10; d += 0.25) {
        const alpha = falloffAlpha(d, 10, hardness);
        expect(alpha).toBeLessThanOrEqual(previous + 1e-9);
        expect(alpha).toBeGreaterThanOrEqual(0);
        previous = alpha;
      }
    }
    expect(falloffAlpha(4, 10, -0.5)).toBeLessThan(falloffAlpha(4, 10, 0));
    expect(falloffAlpha(4, 10, HARDNESS_MIN)).toBeLessThan(falloffAlpha(4, 10, -0.5));
  });

  it("joins the plain ramp at 0 and clamps below the minimum", () => {
    expect(falloffAlpha(3, 10, -1e-9)).toBeCloseTo(falloffAlpha(3, 10, 0), 6);
    expect(falloffAlpha(3, 10, -5)).toBe(falloffAlpha(3, 10, HARDNESS_MIN));
  });

  it("is sampled finely enough by the gradient stops", () => {
    const stops = gradientStops(HARDNESS_MIN);
    expect(stops.length).toBeGreaterThanOrEqual(17);
    expect(stops[0]).toEqual({ offset: 0, alpha: 1 });
    expect(stops[1].alpha).toBeLessThan(1);
    expect(stops[stops.length - 1]).toEqual({ offset: 1, alpha: 0 });
    for (const stop of stops) {
      expect(stop.alpha).toBeCloseTo(falloffAlpha(stop.offset, 1, HARDNESS_MIN), 6);
    }
  });
});

describe("flattenPixel", () => {
  const px = (r: number, g: number, b: number, a: number, opacity = 1): LayerPixel => ({
    r,
    g,
    b,
    a,
    opacity,
  });

  it("lets an opaque top layer hide everything under it", () => {
    expect(flattenPixel([px(10, 20, 30, 255), px(200, 100, 50, 255)])).toEqual({
      r: 200,
      g: 100,
      b: 50,
      a: 255,
    });
  });

  it("stacks in order, bottom first", () => {
    const under = flattenPixel([px(255, 0, 0, 255), px(0, 0, 255, 255)]);
    const over = flattenPixel([px(0, 0, 255, 255), px(255, 0, 0, 255)]);
    expect(under.b).toBe(255);
    expect(over.r).toBe(255);
  });

  it("weighs a layer by its opacity", () => {
    const seen = flattenPixel([px(0, 0, 0, 255), px(200, 200, 200, 255, 0.25)]);
    expect(seen.r).toBeCloseTo(50);
    expect(seen.a).toBeCloseTo(255);
  });

  it("multiplies a pixel's own alpha by its layer's opacity", () => {
    const seen = flattenPixel([px(100, 100, 100, 128, 0.5)]);
    expect(seen.a).toBeCloseTo(255 * (128 / 255) * 0.5);
    // colour is not darkened by being faint
    expect(seen.r).toBeCloseTo(100);
  });

  it("shows the paper through empty and hidden layers", () => {
    const paper = { r: 255, g: 255, b: 255 };
    expect(flattenPixel([px(0, 0, 0, 0), px(0, 0, 0, 255, 0)], paper)).toEqual({
      r: 255,
      g: 255,
      b: 255,
      a: 255,
    });
    const half = flattenPixel([px(0, 0, 0, 255, 0.5)], paper);
    expect(half.r).toBeCloseTo(127.5);
  });

  it("is nothing at all with no paper and no paint", () => {
    expect(flattenPixel([])).toEqual({ r: 0, g: 0, b: 0, a: 0 });
  });
});

describe("containedPoint", () => {
  it("maps a click through a letterboxed picture", () => {
    // 200x100 shown in a 100x100 box: scale 0.5, 25px bands above and below
    const box = { width: 100, height: 100 };
    const natural = { width: 200, height: 100 };
    expect(containedPoint({ x: 50, y: 50 }, box, natural)).toEqual({ x: 100, y: 50 });
    expect(containedPoint({ x: 0, y: 25 }, box, natural)).toEqual({ x: 0, y: 0 });
  });

  it("is nothing in the letterbox or with nothing to show", () => {
    const box = { width: 100, height: 100 };
    expect(containedPoint({ x: 50, y: 10 }, box, { width: 200, height: 100 })).toBeNull();
    expect(containedPoint({ x: 50, y: 50 }, box, { width: 0, height: 0 })).toBeNull();
  });
});

describe("applyLayerStep", () => {
  type Fake = Layer<string>;
  const layer = (id: number, name: string): Fake => ({ id, name, opacity: 1, canvas: name });
  const bytes = () => 400;
  const make = (): LayerStack<string> => ({
    layers: [layer(1, "Background"), layer(2, "Layer 1"), layer(3, "Layer 2")],
    active: 3,
  });

  it("removes a layer, selects the one under it, and hands back its return", () => {
    const stack = make();
    const back = applyLayerStep(stack, { kind: "remove", layer: 3, bytes: 0 }, bytes);
    expect(stack.layers.map((one) => one.id)).toEqual([1, 2]);
    expect(stack.active).toBe(2);
    expect(back).toMatchObject({ kind: "insert", index: 2, bytes: 400 });

    // and putting it back is the exact inverse
    const again = applyLayerStep(stack, back!, bytes);
    expect(stack.layers.map((one) => one.id)).toEqual([1, 2, 3]);
    expect(stack.active).toBe(3);
    expect(again).toEqual({ kind: "remove", layer: 3, bytes: 0 });
  });

  it("keeps the layer whole, so a removed layer comes back as it was", () => {
    const stack = make();
    stack.layers[1].opacity = 0.3;
    const back = applyLayerStep(stack, { kind: "remove", layer: 2, bytes: 0 }, bytes);
    applyLayerStep(stack, back!, bytes);
    expect(stack.layers[1]).toEqual({ id: 2, name: "Layer 1", opacity: 0.3, canvas: "Layer 1" });
  });

  it("never removes the Background, or a layer that is not there", () => {
    const stack = make();
    expect(applyLayerStep(stack, { kind: "remove", layer: 1, bytes: 0 }, bytes)).toBeNull();
    expect(applyLayerStep(stack, { kind: "remove", layer: 99, bytes: 0 }, bytes)).toBeNull();
    expect(stack.layers).toHaveLength(3);
  });

  it("never inserts under the Background, nor the same layer twice", () => {
    const stack = make();
    const extra = layer(4, "Layer 3");
    applyLayerStep(stack, { kind: "insert", entry: extra, index: 0, bytes: 0 }, bytes);
    expect(stack.layers.map((one) => one.id)).toEqual([1, 4, 2, 3]);
    expect(applyLayerStep(stack, { kind: "insert", entry: extra, index: 2, bytes: 0 }, bytes)).toBeNull();
  });

  it("swaps an opacity for the one it replaces", () => {
    const stack = make();
    const back = applyLayerStep(stack, { kind: "opacity", layer: 2, opacity: 0.4, bytes: 0 }, bytes);
    expect(stack.layers[1].opacity).toBe(0.4);
    expect(back).toEqual({ kind: "opacity", layer: 2, opacity: 1, bytes: 0 });
    applyLayerStep(stack, back!, bytes);
    expect(stack.layers[1].opacity).toBe(1);
  });

  it("moves a layer and hands back the place it left", () => {
    const stack = make();
    const back = applyLayerStep(stack, { kind: "move", layer: 3, index: 1, bytes: 0 }, bytes);
    expect(stack.layers.map((one) => one.id)).toEqual([1, 3, 2]);
    expect(back).toEqual({ kind: "move", layer: 3, index: 2, bytes: 0 });
    applyLayerStep(stack, back!, bytes);
    expect(stack.layers.map((one) => one.id)).toEqual([1, 2, 3]);
  });

  it("never moves the Background, nor drops a layer under it", () => {
    const stack = make();
    expect(applyLayerStep(stack, { kind: "move", layer: 1, index: 2, bytes: 0 }, bytes)).toBeNull();
    expect(applyLayerStep(stack, { kind: "move", layer: 99, index: 1, bytes: 0 }, bytes)).toBeNull();
    applyLayerStep(stack, { kind: "move", layer: 3, index: 0, bytes: 0 }, bytes);
    expect(stack.layers.map((one) => one.id)).toEqual([1, 3, 2]);
    applyLayerStep(stack, { kind: "move", layer: 3, index: 99, bytes: 0 }, bytes);
    expect(stack.layers.map((one) => one.id)).toEqual([1, 2, 3]);
  });

  it("leaves pixels to the canvas, and steps for a missing layer alone", () => {
    const stack = make();
    const pixels: Step<string> = { kind: "pixels", layer: 2, x: 0, y: 0, data: null, bytes: 4 };
    expect(applyLayerStep(stack, pixels, bytes)).toBeNull();
    expect(applyLayerStep(stack, { kind: "opacity", layer: 9, opacity: 0, bytes: 0 }, bytes)).toBeNull();
  });

  it("charges a layer held whole to the history's byte budget", () => {
    const stack = make();
    const back = applyLayerStep(stack, { kind: "remove", layer: 2, bytes: 0 }, () => HISTORY_BYTE_LIMIT);
    const kept = fitHistory<string>([
      { kind: "pixels", layer: 3, x: 0, y: 0, data: null, bytes: 10 },
      back!,
    ]);
    // the older patch makes way for the layer it would push over the cap
    expect(kept).toEqual([back]);
  });
});

describe("fitHistory", () => {
  const step = (bytes: number): Step => ({ kind: "pixels", layer: 1, x: 0, y: 0, data: null, bytes });

  it("keeps at most the step limit", () => {
    const steps = Array.from({ length: HISTORY_LIMIT + 8 }, (_, i) => step(i + 1));
    const kept = fitHistory(steps);
    expect(kept).toHaveLength(HISTORY_LIMIT);
    expect(kept[kept.length - 1].bytes).toBe(HISTORY_LIMIT + 8);
  });

  it("drops the oldest steps when the byte cap is passed", () => {
    const big = HISTORY_BYTE_LIMIT / 4;
    const kept = fitHistory([step(big), step(big), step(big), step(big), step(big)]);
    expect(kept).toHaveLength(4);
    expect(kept.reduce((sum, one) => sum + one.bytes, 0)).toBeLessThanOrEqual(HISTORY_BYTE_LIMIT);
  });

  it("always keeps the newest step, even alone over the cap", () => {
    const kept = fitHistory([step(10), step(HISTORY_BYTE_LIMIT * 2)]);
    expect(kept).toHaveLength(1);
    expect(kept[0].bytes).toBe(HISTORY_BYTE_LIMIT * 2);
  });

  it("leaves a short history alone", () => {
    const steps = [step(1), step(2)];
    expect(fitHistory(steps)).toEqual(steps);
  });
});

describe("dropStackIndex", () => {
  // four layers, bottom first: 0 Background, 1, 2, 3 on top. Rows read 3, 2, 1, 0.
  it("puts a layer above the row it was dropped on", () => {
    // layer 1 (row 2) dropped on the line above the top row
    expect(dropStackIndex(1, 0, 4)).toBe(3);
    // layer 3 (row 0) dropped above row 2, which holds layer 1
    expect(dropStackIndex(3, 2, 4)).toBe(2);
  });

  it("is a no-op on the lines either side of the layer's own row", () => {
    expect(dropStackIndex(2, 1, 4)).toBe(2);
    expect(dropStackIndex(2, 2, 4)).toBe(2);
  });

  it("never goes under the Background", () => {
    expect(dropStackIndex(3, 3, 4)).toBe(1);
    expect(dropStackIndex(3, 99, 4)).toBe(1);
    expect(dropStackIndex(1, -5, 4)).toBe(3);
  });
});
