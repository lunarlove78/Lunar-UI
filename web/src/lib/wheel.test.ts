import { describe as group, expect, it } from "vitest";
import { decimalsOf, shouldWheelStep, stepValue, WHEEL_QUIET_MS } from "./wheel";

group("whether a notch belongs to the box under the pointer", () => {
  it("takes it when the page has never moved", () => {
    expect(shouldWheelStep({ focused: false, now: 1000, lastPageScroll: null })).toBe(true);
  });

  it("lets it through while the page is still settling", () => {
    expect(shouldWheelStep({ focused: false, now: 1000, lastPageScroll: 900 })).toBe(false);
    expect(shouldWheelStep({ focused: false, now: 1000, lastPageScroll: 1000 })).toBe(false);
  });

  it("takes it again once the quiet window has passed", () => {
    expect(
      shouldWheelStep({ focused: false, now: 1000 + WHEEL_QUIET_MS, lastPageScroll: 1000 }),
    ).toBe(true);
  });

  it("answers a focused box whatever the page just did", () => {
    expect(shouldWheelStep({ focused: true, now: 1000, lastPageScroll: 999 })).toBe(true);
  });

  it("takes the window it is given", () => {
    expect(shouldWheelStep({ focused: false, now: 1000, lastPageScroll: 900 }, 50)).toBe(true);
  });
});

group("how precisely a number is written", () => {
  it("counts the decimals it actually has", () => {
    expect(decimalsOf(1)).toBe(0);
    expect(decimalsOf(0.1)).toBe(1);
    expect(decimalsOf(0.05)).toBe(2);
    expect(decimalsOf(-0.125)).toBe(3);
  });

  it("reads an exponent as precision", () => {
    expect(decimalsOf(1e-3)).toBe(3);
    expect(decimalsOf(1.5e-3)).toBe(4);
  });

  it("stops where floats stop being honest", () => {
    expect(decimalsOf(0.30000000000000004)).toBe(8);
  });
});

group("one notch of the wheel", () => {
  it("adds a step upwards and subtracts one downwards", () => {
    expect(stepValue(20, 1, { step: 1 })).toBe(21);
    expect(stepValue(20, -1, { step: 1 })).toBe(19);
  });

  it("assumes a step of 1 when the box declares none", () => {
    expect(stepValue(4, 1)).toBe(5);
  });

  it("leaves no float noise behind", () => {
    expect(stepValue(0.2, 1, { step: 0.1 })).toBe(0.3);
    expect(stepValue(7, -1, { step: 0.05 })).toBe(6.95);
    expect(stepValue(1.1, 1, { step: 0.2 })).toBe(1.3);
  });

  it("keeps a precision the value already had", () => {
    expect(stepValue(7.5, 1, { step: 1 })).toBe(8.5);
  });

  it("stops at the box's own bounds", () => {
    expect(stepValue(1, 1, { min: 0, max: 1, step: 0.1 })).toBe(1);
    expect(stepValue(0.05, -1, { min: 0, max: 1, step: 0.1 })).toBe(0);
    expect(stepValue(12, 1, { min: 1, max: 12, step: 1 })).toBe(12);
  });

  it("holds a random seed at -1 rather than walking past it", () => {
    expect(stepValue(-1, -1, { min: -1, step: 1 })).toBe(-1);
    expect(stepValue(-1, 1, { min: -1, step: 1 })).toBe(0);
  });

  it("steps up from an unbounded box in both directions", () => {
    expect(stepValue(0, -1, { step: 8 })).toBe(-8);
  });

  it("treats a negative step as a size, not a direction", () => {
    expect(stepValue(10, 1, { step: -2 })).toBe(12);
  });

  it("falls back to the floor when the box holds nothing readable", () => {
    expect(stepValue(Number.NaN, 1, { min: 2, step: 1 })).toBe(3);
  });
});
