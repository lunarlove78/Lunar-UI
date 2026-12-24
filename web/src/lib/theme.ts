/**
 * The palette.
 *
 * A theme used to be one of three names that re-tinted four surfaces. It is
 * now the whole colour set: eighteen editable values plus three optional
 * overrides, each a plain `#rrggbb`, written straight onto
 * `document.documentElement` as the custom properties
 * `styles.css` already reads. Everything downstream — edges, the scrim, the
 * selection tint — is a `color-mix()` over one of these, so nothing has to be
 * recomputed here.
 *
 * The set is cached in localStorage and re-applied before the first render, so
 * a reload does not flash the defaults on the way to the user's colours.
 */

/** Every editable token, in the order the editor lists them. */
export const THEME_KEYS = [
  "ink",
  "panel",
  "panel-hi",
  "panel-lift",
  "bone",
  "dim",
  "quiet",
  "faint",
  "work",
  "calm",
  "alert",
  "line",
  "btn-bg",
  "btn-fg",
  "btn-hover",
  "scrim-color",
  "select",
  "brush",
] as const;

export type ThemeKey = (typeof THEME_KEYS)[number];

/**
 * Tokens a theme MAY carry and usually does not.
 *
 * The eighteen above are the palette: every one of them has to have a value,
 * because something on screen is painted with it. These are overrides -- the
 * Generate button reads `--bone` and `--ink`, and Stop & Unload `--alert`,
 * until a theme says otherwise -- so
 * "absent" is a state they have to be able to be in. A set that does not name
 * them is complete, a preset saved before they existed is still valid, and the
 * button looks exactly as it always did.
 */
export const OPTIONAL_THEME_KEYS = ["gen-bg", "gen-fg", "halt-bg"] as const;

export type OptionalThemeKey = (typeof OPTIONAL_THEME_KEYS)[number];

/** Either kind of token, which is what the editor's rows are keyed by. */
export type AnyThemeKey = ThemeKey | OptionalThemeKey;

export type ThemeColors = Record<ThemeKey, string> &
  Partial<Record<OptionalThemeKey, string>>;

const KEY_SET: ReadonlySet<string> = new Set(THEME_KEYS);
const OPTIONAL_SET: ReadonlySet<string> = new Set(OPTIONAL_THEME_KEYS);

/** Whether a token may simply be missing, in which case the CSS default wins. */
export function isOptionalKey(key: string): key is OptionalThemeKey {
  return OPTIONAL_SET.has(key);
}

/** The editor's blocks. Every key appears in exactly one of them. */
export const THEME_GROUPS: readonly {
  id: string;
  label: string;
  rows: readonly { key: AnyThemeKey; label: string; text?: boolean }[];
}[] = [
  {
    id: "surfaces",
    label: "Backgrounds",
    rows: [
      { key: "ink", label: "Page" },
      { key: "panel", label: "Panel" },
      { key: "panel-hi", label: "Raised panel" },
      { key: "panel-lift", label: "Highest surface" },
    ],
  },
  {
    id: "text",
    label: "Text",
    rows: [
      { key: "bone", label: "Primary", text: true },
      { key: "dim", label: "Secondary", text: true },
      { key: "quiet", label: "Quiet", text: true },
      { key: "faint", label: "Marks and rules" },
    ],
  },
  {
    id: "accent",
    label: "Accent and status",
    rows: [
      { key: "work", label: "Accent / busy", text: true },
      { key: "calm", label: "OK", text: true },
      { key: "alert", label: "Error", text: true },
    ],
  },
  {
    id: "borders",
    label: "Borders",
    rows: [{ key: "line", label: "Stroke" }],
  },
  {
    id: "buttons",
    label: "Buttons",
    rows: [
      { key: "gen-bg", label: "Generate fill" },
      { key: "gen-fg", label: "Generate text" },
      { key: "btn-bg", label: "Generate lit" },
      { key: "btn-fg", label: "Stop label" },
      { key: "btn-hover", label: "Stop lit" },
      { key: "halt-bg", label: "Stop & Unload fill" },
    ],
  },
  {
    id: "overlays",
    label: "Overlays",
    rows: [
      { key: "scrim-color", label: "Lightbox backdrop" },
      { key: "select", label: "Selection tint" },
      { key: "brush", label: "Inpaint brush" },
    ],
  },
];

/** Warm: the original world, and the base every other built-in is a diff on. */
const WARM: ThemeColors = {
  ink: "#100e0b",
  panel: "#17150f",
  "panel-hi": "#1f1c15",
  "panel-lift": "#26221a",
  bone: "#e9e3d4",
  dim: "#b3ac9c",
  quiet: "#9a9384",
  faint: "#4c473d",
  work: "#c2a25d",
  calm: "#9dab8c",
  alert: "#bb6a4c",
  line: "#e9e3d4",
  "btn-bg": "#fffaf0",
  "btn-fg": "#180d07",
  "btn-hover": "#c8785a",
  "scrim-color": "#0a0907",
  select: "#c2a25d",
  brush: "#e9e3d4",
};

/**
 * Lunar: the palette the UI ships on, and the values `:root` carries as its
 * defaults. Warm's accents over violet-slate surfaces, with the three text
 * tiers lifted so they clear the lighter panels. Editing a colour is a diff
 * against this, so it must stay in step with the top of `styles.css`.
 */
const LUNAR: ThemeColors = {
  ...WARM,
  ink: "#151423",
  panel: "#2d2945",
  "panel-hi": "#353254",
  "panel-lift": "#473d74",
  bone: "#e0e0e0",
  dim: "#d2cec4",
  quiet: "#aea99d",
  "scrim-color": "#12101d",
};

/** The two old tints: warm, with its four surfaces and its scrim re-coloured. */
const BLUE: ThemeColors = {
  ...WARM,
  ink: "#10141f",
  panel: "#1a1e27",
  "panel-hi": "#202938",
  "panel-lift": "#263449",
  "scrim-color": "#10141f",
};

const VIOLET: ThemeColors = {
  ...WARM,
  ink: "#12101d",
  panel: "#1c1a27",
  "panel-hi": "#242037",
  "panel-lift": "#2c2647",
  "scrim-color": "#12101d",
};

/** The presets that ship with Lunar. Never overwritten, never deleted. */
export const BUILTIN_PRESETS: Readonly<Record<string, ThemeColors>> = {
  Lunar: LUNAR,
  Warm: WARM,
  Blue: BLUE,
  Violet: VIOLET,
};

/** The name each legacy `ui.theme` value now stands for. */
const LEGACY_PRESETS: Record<string, string> = {
  lunar: "Lunar",
  warm: "Warm",
  blue: "Blue",
  violet: "Violet",
  dark: "Warm", // the name the one original theme used to carry
};

export const DEFAULT_PRESET = "Lunar";

export function defaultColors(): ThemeColors {
  return { ...LUNAR };
}

export function isBuiltin(name: string): boolean {
  return Object.prototype.hasOwnProperty.call(BUILTIN_PRESETS, name);
}

/** The built-in a legacy theme name means, or Lunar for anything unrecognised. */
export function presetForLegacyTheme(value: unknown): string {
  if (typeof value !== "string") return DEFAULT_PRESET;
  return LEGACY_PRESETS[value.trim().toLowerCase()] ?? DEFAULT_PRESET;
}

const HEX = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i;

/**
 * `#rrggbb` in lower case, or null if the text is not a colour we will write.
 * `#abc` expands; case and surrounding space do not matter. Nothing else is
 * accepted: a named colour or an `rgb()` would land in the swatch as a blank.
 */
export function normaliseHex(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const text = value.trim().toLowerCase();
  if (!HEX.test(text)) return null;
  if (text.length === 4) {
    return `#${text[1]}${text[1]}${text[2]}${text[2]}${text[3]}${text[3]}`;
  }
  return text;
}

/** `#rrggbb` -> `[r, g, b]`, each 0-255. The text must already be legal. */
function channels(hex: string): [number, number, number] {
  return [
    parseInt(hex.slice(1, 3), 16),
    parseInt(hex.slice(3, 5), 16),
    parseInt(hex.slice(5, 7), 16),
  ];
}

/** WCAG relative luminance. */
export function luminance(hex: string): number {
  const normal = normaliseHex(hex);
  if (!normal) return 0;
  const [r, g, b] = channels(normal).map((raw) => {
    const channel = raw / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG contrast ratio, 1 to 21, whichever way round the pair is given. */
export function contrastRatio(a: string, b: string): number {
  const first = luminance(a);
  const second = luminance(b);
  const light = Math.max(first, second);
  const dark = Math.min(first, second);
  return (light + 0.05) / (dark + 0.05);
}

/**
 * A complete colour set from whatever a caller has: unknown keys are dropped,
 * unreadable values are dropped, and every hole is filled from Lunar. The
 * result is always safe to write to the document.
 */
export function mergeColors(partial: unknown, base: ThemeColors = LUNAR): ThemeColors {
  const out: ThemeColors = { ...base };
  if (partial && typeof partial === "object") {
    for (const [key, value] of Object.entries(partial as Record<string, unknown>)) {
      const optional = isOptionalKey(key);
      if (!KEY_SET.has(key) && !optional) continue;
      const hex = normaliseHex(value);
      // An optional token the caller did not name stays missing: no hole to
      // fill, because the CSS already has a default for it.
      if (hex) out[key as AnyThemeKey] = hex;
    }
  }
  return out;
}

/**
 * What an optional token falls back to when nothing is set: the very tokens the
 * CSS names in its `var()` default, so the editor can show the colour the
 * button is actually wearing rather than a blank swatch.
 */
export function optionalFallback(key: OptionalThemeKey, colors: ThemeColors): string {
  if (key === "halt-bg") return colors.alert;
  return key === "gen-bg" ? colors.bone : colors.ink;
}

/** The same set with one optional token dropped, back to the CSS default. */
export function clearOptional(colors: ThemeColors, key: OptionalThemeKey): ThemeColors {
  const out = { ...colors };
  delete out[key];
  return out;
}

/** Only the presets a user saved: the built-in names can never be shadowed. */
export function userPresets(stored: unknown): Record<string, ThemeColors> {
  const out: Record<string, ThemeColors> = {};
  if (!stored || typeof stored !== "object") return out;
  for (const [name, value] of Object.entries(stored as Record<string, unknown>)) {
    const clean = name.trim();
    if (!clean || isBuiltin(clean)) continue;
    out[clean] = mergeColors(value);
  }
  return out;
}

/**
 * What the colours should be given what the server holds. `ui.theme_colors`
 * wins; with nothing saved there, the old `ui.theme` name picks its built-in,
 * so an existing install keeps the tint it was using.
 */
export function colorsFromSettings(saved: unknown, legacyTheme: unknown): ThemeColors {
  const hasSaved =
    saved !== null &&
    typeof saved === "object" &&
    Object.keys(saved as Record<string, unknown>).length > 0;
  if (hasSaved) return mergeColors(saved);
  return { ...BUILTIN_PRESETS[presetForLegacyTheme(legacyTheme)] };
}

const STORAGE_KEY = "lunar.theme.colors";
const LEGACY_STORAGE_KEY = "lunar.theme";

/**
 * The colours this browser last saw, for the paint before the server answers.
 * A browser that only ever knew the old named themes is migrated here, so the
 * first frame after an upgrade is still the tint the user chose.
 */
export function cachedColors(): ThemeColors {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return mergeColors(JSON.parse(raw));
  } catch {
    /* absent, sealed, or half-written: the defaults are a fine first frame */
  }
  try {
    const legacy = localStorage.getItem(LEGACY_STORAGE_KEY);
    if (legacy) return { ...BUILTIN_PRESETS[presetForLegacyTheme(legacy)] };
  } catch {
    /* as above */
  }
  return { ...LUNAR };
}

/**
 * Put a colour set on the document and remember it. Safe to call as often as
 * a drag fires: eighteen custom property writes, no reload, no reflow beyond
 * the repaint the new colours cause.
 */
export function applyColors(colors: unknown): ThemeColors {
  const full = mergeColors(colors);
  const root = typeof document === "undefined" ? null : document.documentElement;
  if (root) {
    for (const key of THEME_KEYS) root.style.setProperty(`--${key}`, full[key]);
    // An optional token is REMOVED rather than written empty: the CSS reads it
    // through a var() default, and an empty value is not the same as absent.
    for (const key of OPTIONAL_THEME_KEYS) {
      const value = full[key];
      if (value) root.style.setProperty(`--${key}`, value);
      else root.style.removeProperty(`--${key}`);
    }
    // The old themes were an attribute on :root, and the blocks that read it
    // are gone. Left behind it would do nothing, but it would still lie.
    delete root.dataset.theme;
  }
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(full));
  } catch {
    /* private mode, or storage full: the colours still apply for this page */
  }
  return full;
}

/** The colour a token currently resolves to, for code that paints a canvas. */
export function readToken(key: ThemeKey): string {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return LUNAR[key];
  }
  const raw = getComputedStyle(document.documentElement).getPropertyValue(`--${key}`).trim();
  return normaliseHex(raw) || raw || LUNAR[key];
}
