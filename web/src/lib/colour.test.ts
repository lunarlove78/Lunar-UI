import { describe, expect, it } from "vitest";
import {
  hexToHsv,
  hexToRgb,
  hsvToHex,
  hsvToRgb,
  normalizeHex,
  rgbToHex,
  rgbToHsv,
  wrapHue,
  withHsvField,
} from "./colour";

describe("hexToRgb", () => {
  it("reads six digits with or without the hash, in either case", () => {
    expect(hexToRgb("#1A2B3C")).toEqual({ r: 0x1a, g: 0x2b, b: 0x3c });
    expect(hexToRgb("1a2b3c")).toEqual({ r: 0x1a, g: 0x2b, b: 0x3c });
    expect(hexToRgb("  #1a2b3c  ")).toEqual({ r: 0x1a, g: 0x2b, b: 0x3c });
  });

  it("expands three digits", () => {
    expect(hexToRgb("#f0c")).toEqual({ r: 255, g: 0, b: 204 });
  });

  it("refuses anything that is not a colour", () => {
    for (const bad of ["", "#", "#12", "#12345", "#1234567", "xyzxyz", "#12g45f", "rgb(1,2,3)"]) {
      expect(hexToRgb(bad)).toBeNull();
    }
  });
});

describe("normalizeHex", () => {
  it("canonicalises what it accepts and rejects the rest", () => {
    expect(normalizeHex("F0C")).toBe("#ff00cc");
    expect(normalizeHex("#AABBCC")).toBe("#aabbcc");
    expect(normalizeHex("nope")).toBeNull();
  });
});

describe("wrapHue", () => {
  it("folds a hue into 0..360", () => {
    expect(wrapHue(0)).toBe(0);
    expect(wrapHue(360)).toBe(0);
    expect(wrapHue(-30)).toBe(330);
    expect(wrapHue(400)).toBe(40);
  });
});

describe("hsv and rgb", () => {
  it("lands the primaries where they belong", () => {
    expect(hsvToRgb({ h: 0, s: 1, v: 1 })).toEqual({ r: 255, g: 0, b: 0 });
    expect(hsvToRgb({ h: 120, s: 1, v: 1 })).toEqual({ r: 0, g: 255, b: 0 });
    expect(hsvToRgb({ h: 240, s: 1, v: 1 })).toEqual({ r: 0, g: 0, b: 255 });
    expect(hsvToRgb({ h: 0, s: 0, v: 1 })).toEqual({ r: 255, g: 255, b: 255 });
    expect(hsvToRgb({ h: 200, s: 0.5, v: 0 })).toEqual({ r: 0, g: 0, b: 0 });
  });

  it("reads a colour's hue, saturation and value back", () => {
    expect(rgbToHsv({ r: 255, g: 0, b: 0 })).toEqual({ h: 0, s: 1, v: 1 });
    expect(rgbToHsv({ r: 0, g: 255, b: 0 })).toEqual({ h: 120, s: 1, v: 1 });
    expect(rgbToHsv({ r: 0, g: 0, b: 255 })).toEqual({ h: 240, s: 1, v: 1 });
    const grey = rgbToHsv({ r: 128, g: 128, b: 128 });
    expect(grey.s).toBe(0);
    expect(grey.h).toBe(0);
  });

  it("clamps out-of-range input instead of wrapping it", () => {
    expect(hsvToRgb({ h: 0, s: 2, v: 2 })).toEqual({ r: 255, g: 0, b: 0 });
    expect(hsvToRgb({ h: 0, s: -1, v: -1 })).toEqual({ r: 0, g: 0, b: 0 });
  });
});

describe("round trips", () => {
  const colours = [
    "#000000",
    "#ffffff",
    "#ff0000",
    "#00ff80",
    "#123456",
    "#abcdef",
    "#7f7f7f",
    "#e9e3d4",
    "#2d2945",
  ];

  it("hex -> rgb -> hex is the same colour", () => {
    for (const hex of colours) expect(rgbToHex(hexToRgb(hex)!)).toBe(hex);
  });

  it("hex -> hsv -> hex is the same colour", () => {
    for (const hex of colours) expect(hsvToHex(hexToHsv(hex)!)).toBe(hex);
  });

  it("rgb -> hsv -> rgb is the same colour for every channel step", () => {
    for (let step = 0; step <= 255; step += 17) {
      const rgb = { r: step, g: 255 - step, b: (step * 3) % 256 };
      expect(hsvToRgb(rgbToHsv(rgb))).toEqual(rgb);
    }
  });
});


describe("HSV number fields", () => {
  it("converts percentages and updates only the selected channel", () => {
    const hsv = { h: 240, s: 0.5, v: 0.8 };
    expect(withHsvField(hsv, "s", 25)).toEqual({ h: 240, s: 0.25, v: 0.8 });
    expect(withHsvField(hsv, "v", 50)).toEqual({ h: 240, s: 0.5, v: 0.5 });
    expect(hsvToHex(withHsvField(hsv, "h", 120))).toBe("#66cc66");
  });

  it("clamps degrees and percentages and keeps the strip's 360 endpoint", () => {
    const hsv = { h: 120, s: 1, v: 1 };
    expect(withHsvField(hsv, "h", 400).h).toBe(360);
    expect(hsvToHex(withHsvField(hsv, "h", 360))).toBe("#ff0000");
    expect(withHsvField(hsv, "s", -10).s).toBe(0);
    expect(withHsvField(hsv, "v", 101).v).toBe(1);
    expect(withHsvField(hsv, "h", -1).h).toBe(0);
  });

  it("retains hue at black and saturation zero, and ignores non-finite input", () => {
    const hsv = { h: 210, s: 0.6, v: 1 };
    const black = withHsvField(hsv, "v", 0);
    expect(hsvToHex(black)).toBe("#000000");
    expect(withHsvField(black, "v", 100)).toEqual(hsv);
    expect(withHsvField(hsv, "s", 0).h).toBe(210);
    expect(withHsvField(hsv, "h", NaN)).toBe(hsv);
    expect(withHsvField(hsv, "s", Infinity)).toBe(hsv);
  });
});
