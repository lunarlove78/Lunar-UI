import { describe, expect, it } from "vitest";
import {
  easeEnds,
  easeEndsInverse,
  logitPositionOf,
  logitValueAt,
  positionOf,
  valueAt,
} from "./slidercurve";

describe("easeEnds", () => {
  it("keeps both ends and the middle fixed", () => {
    expect(easeEnds(0)).toBe(0);
    expect(easeEnds(1)).toBe(1);
    expect(easeEnds(0.5)).toBeCloseTo(0.5);
  });

  it("moves less per step near the ends than in the middle", () => {
    const end = easeEnds(0.05) - easeEnds(0);
    const middle = easeEnds(0.55) - easeEnds(0.5);
    expect(end).toBeLessThan(middle);
    expect(easeEnds(1) - easeEnds(0.95)).toBeLessThan(middle);
  });

  it("only ever goes up, so the whole range is reachable", () => {
    let last = -1;
    for (let i = 0; i <= 200; i += 1) {
      const v = easeEnds(i / 200);
      expect(v).toBeGreaterThan(last);
      last = v;
    }
  });
});

describe("easeEndsInverse", () => {
  it("undoes easeEnds", () => {
    for (const t of [0, 0.03, 0.2, 0.5, 0.77, 0.99, 1]) {
      expect(easeEndsInverse(easeEnds(t))).toBeCloseTo(t, 6);
    }
  });
});

describe("valueAt and positionOf", () => {
  it("reach both ends of the range exactly", () => {
    expect(valueAt(0, -1, 1, 0.01)).toBe(-1);
    expect(valueAt(1, -1, 1, 0.01)).toBe(1);
    expect(valueAt(0.5, -1, 1, 0.01)).toBe(0);
  });

  it("snap to the step without float dust", () => {
    const v = valueAt(0.3, 0.05, 1, 0.01);
    expect(v).toBe(Number(v.toFixed(2)));
  });

  it("round-trips a value through the track", () => {
    for (const value of [-1, -0.75, -0.1, 0, 0.05, 0.4, 0.99, 1]) {
      expect(valueAt(positionOf(value, -1, 1), -1, 1, 0.01)).toBeCloseTo(value, 6);
    }
  });

  it("places the thumb at a clamped, finite position", () => {
    expect(positionOf(5, 0, 1)).toBeCloseTo(1, 6);
    expect(positionOf(-5, 0, 1)).toBeCloseTo(0, 6);
    expect(positionOf(1, 1, 1)).toBe(0);
  });
});

describe("logit track", () => {
  it("keeps both ends exact and puts 0.5 in the middle", () => {
    expect(logitValueAt(0, 0, 1, 0.001)).toBe(0);
    expect(logitValueAt(1, 0, 1, 0.001)).toBe(1);
    expect(logitValueAt(0.5, 0, 1, 0.001)).toBe(0.5);
    expect(logitPositionOf(0.5, 0, 1)).toBeCloseTo(0.5);
    expect(logitPositionOf(0, 0, 1)).toBe(0);
    expect(logitPositionOf(1, 0, 1)).toBe(1);
  });

  it("gives the ends more travel than a straight track", () => {
    // 0.9 sits well short of the 90% mark, 0.99 still has room after it
    expect(logitPositionOf(0.9, 0, 1)).toBeLessThan(0.7);
    expect(logitPositionOf(0.99, 0, 1)).toBeLessThan(0.9);
    expect(logitPositionOf(0.01, 0, 1)).toBeGreaterThan(0.1);
  });

  it("round-trips a stored probability to within a step", () => {
    for (const value of [0.01, 0.05, 0.15, 0.4, 0.75, 0.95, 0.995]) {
      const back = logitValueAt(logitPositionOf(value, 0, 1), 0, 1, 0.001);
      expect(Math.abs(back - value)).toBeLessThanOrEqual(0.001);
    }
  });

  it("only ever goes up", () => {
    let last = -1;
    for (let i = 0; i <= 1000; i += 1) {
      const value = logitValueAt(i / 1000, 0, 1, 0.001);
      expect(value).toBeGreaterThanOrEqual(last);
      last = value;
    }
  });
});
