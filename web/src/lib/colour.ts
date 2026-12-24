/**
 * Colour maths for the Sketch tab's picker: HSV for the
 * sliders, hex for the text field, RGB for the eyedropper.
 *
 * Hue is degrees 0..360 (360 folds back to 0), saturation and value are 0..1,
 * and every channel is a byte 0..255. Nothing here touches the DOM, so the
 * round trips are testable on their own.
 */

export interface RGB {
  r: number;
  g: number;
  b: number;
}

export interface HSV {
  /** degrees, 0..360 */
  h: number;
  /** 0..1 */
  s: number;
  /** 0..1 */
  v: number;
}

/** Number fields use degrees and percentages, while the picker keeps fractions. */
export function withHsvField(hsv: HSV, channel: keyof HSV, value: number): HSV {
  if (!Number.isFinite(value)) return hsv;
  const limit = channel === "h" ? 360 : 100;
  const bounded = Math.min(limit, Math.max(0, value));
  return { ...hsv, [channel]: channel === "h" ? bounded : bounded / 100 };
}

export function clamp01(value: number): number {
  if (Number.isNaN(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

/** Fold a hue into 0..360, so -30 reads as 330 and 400 as 40. */
export function wrapHue(value: number): number {
  if (!Number.isFinite(value)) return 0;
  const turned = value % 360;
  return turned < 0 ? turned + 360 : turned;
}

function byte(value: number): number {
  if (Number.isNaN(value)) return 0;
  return Math.min(255, Math.max(0, Math.round(value)));
}

export function hsvToRgb({ h, s, v }: HSV): RGB {
  const hue = wrapHue(h) / 60;
  const sat = clamp01(s);
  const val = clamp01(v);
  const sector = Math.floor(hue) % 6;
  const rest = hue - Math.floor(hue);
  const p = val * (1 - sat);
  const q = val * (1 - sat * rest);
  const t = val * (1 - sat * (1 - rest));

  let r = val;
  let g = t;
  let b = p;
  if (sector === 1) {
    r = q;
    g = val;
    b = p;
  } else if (sector === 2) {
    r = p;
    g = val;
    b = t;
  } else if (sector === 3) {
    r = p;
    g = q;
    b = val;
  } else if (sector === 4) {
    r = t;
    g = p;
    b = val;
  } else if (sector === 5) {
    r = val;
    g = p;
    b = q;
  }
  return { r: byte(r * 255), g: byte(g * 255), b: byte(b * 255) };
}

export function rgbToHsv({ r, g, b }: RGB): HSV {
  const red = byte(r) / 255;
  const green = byte(g) / 255;
  const blue = byte(b) / 255;
  const max = Math.max(red, green, blue);
  const min = Math.min(red, green, blue);
  const span = max - min;

  let h = 0;
  if (span > 0) {
    if (max === red) h = 60 * (((green - blue) / span) % 6);
    else if (max === green) h = 60 * ((blue - red) / span + 2);
    else h = 60 * ((red - green) / span + 4);
  }
  return { h: wrapHue(h), s: max === 0 ? 0 : span / max, v: max };
}

function pair(value: number): string {
  return byte(value).toString(16).padStart(2, "0");
}

export function rgbToHex({ r, g, b }: RGB): string {
  return `#${pair(r)}${pair(g)}${pair(b)}`;
}

/**
 * Read a hex colour the way a text field hands it over: with or without the
 * hash, in either case, three digits or six. Anything else is null, so the
 * field can keep a half-typed draft without the canvas following it.
 */
export function hexToRgb(text: string): RGB | null {
  const body = String(text ?? "").trim().replace(/^#/, "");
  if (!/^[0-9a-fA-F]+$/.test(body)) return null;
  if (body.length === 3) {
    return {
      r: parseInt(body[0] + body[0], 16),
      g: parseInt(body[1] + body[1], 16),
      b: parseInt(body[2] + body[2], 16),
    };
  }
  if (body.length === 6) {
    return {
      r: parseInt(body.slice(0, 2), 16),
      g: parseInt(body.slice(2, 4), 16),
      b: parseInt(body.slice(4, 6), 16),
    };
  }
  return null;
}

/** The same text as a canonical `#rrggbb`, or null when it is not a colour. */
export function normalizeHex(text: string): string | null {
  const rgb = hexToRgb(text);
  return rgb ? rgbToHex(rgb) : null;
}

export function hsvToHex(hsv: HSV): string {
  return rgbToHex(hsvToRgb(hsv));
}

export function hexToHsv(text: string): HSV | null {
  const rgb = hexToRgb(text);
  return rgb ? rgbToHsv(rgb) : null;
}
