import { afterAll, beforeEach, describe, expect, it } from "vitest";
import {
  applyColors,
  BUILTIN_PRESETS,
  cachedColors,
  clearOptional,
  colorsFromSettings,
  contrastRatio,
  defaultColors,
  DEFAULT_PRESET,
  isBuiltin,
  mergeColors,
  normaliseHex,
  OPTIONAL_THEME_KEYS,
  optionalFallback,
  presetForLegacyTheme,
  THEME_GROUPS,
  THEME_KEYS,
  userPresets,
} from "./theme";

// The suite runs on the `node` environment, so the two bits of DOM this module
// touches are stood up by hand rather than by pulling in a whole document.
const globals = globalThis as Record<string, unknown>;
const had = { document: "document" in globals, localStorage: "localStorage" in globals };
const before = { document: globals.document, localStorage: globals.localStorage };

const dataset: Record<string, string> = {};
const properties: Record<string, string> = {};
let store: Record<string, string> = {};

/** Set to true to make storage throw, as it does in a locked-down browser. */
let storageSealed = false;

globals.document = {
  documentElement: {
    dataset,
    style: {
      setProperty: (name: string, value: string) => {
        properties[name] = value;
      },
      removeProperty: (name: string) => {
        delete properties[name];
      },
    },
  },
};
globals.localStorage = {
  getItem: (key: string) => {
    if (storageSealed) throw new Error("storage is unavailable");
    return key in store ? store[key] : null;
  },
  setItem: (key: string, value: string) => {
    if (storageSealed) throw new Error("storage is unavailable");
    store[key] = value;
  },
};

afterAll(() => {
  if (had.document) globals.document = before.document;
  else delete globals.document;
  if (had.localStorage) globals.localStorage = before.localStorage;
  else delete globals.localStorage;
});

beforeEach(() => {
  store = {};
  storageSealed = false;
  for (const key of Object.keys(dataset)) delete dataset[key];
  for (const key of Object.keys(properties)) delete properties[key];
});

describe("the token set", () => {
  it("lists every key exactly once", () => {
    expect(new Set(THEME_KEYS).size).toBe(THEME_KEYS.length);
  });

  it("puts every key in exactly one editor group", () => {
    const grouped = THEME_GROUPS.flatMap((group) => group.rows.map((row) => row.key));
    const every = [...THEME_KEYS, ...OPTIONAL_THEME_KEYS];
    expect(grouped.slice().sort()).toEqual(every.slice().sort());
    expect(new Set(grouped).size).toBe(grouped.length);
  });

  it("keeps the optional overrides out of the palette proper", () => {
    for (const key of OPTIONAL_THEME_KEYS) {
      expect(THEME_KEYS).not.toContain(key);
    }
  });

  it("gives every built-in a complete, legal set", () => {
    for (const [name, colors] of Object.entries(BUILTIN_PRESETS)) {
      expect(Object.keys(colors).slice().sort(), name).toEqual(THEME_KEYS.slice().sort());
      for (const key of THEME_KEYS) expect(normaliseHex(colors[key]), `${name}.${key}`).toBe(colors[key]);
    }
  });

  it("changes only the surfaces and the scrim between built-ins", () => {
    const tinted = new Set(["ink", "panel", "panel-hi", "panel-lift", "scrim-color"]);
    for (const key of THEME_KEYS) {
      if (tinted.has(key)) continue;
      expect(BUILTIN_PRESETS.Blue[key], key).toBe(BUILTIN_PRESETS.Warm[key]);
      expect(BUILTIN_PRESETS.Violet[key], key).toBe(BUILTIN_PRESETS.Warm[key]);
    }
  });

  it("is Lunar by default, and Lunar is warm re-tinted with lifted text", () => {
    expect(DEFAULT_PRESET).toBe("Lunar");
    expect(defaultColors()).toEqual(BUILTIN_PRESETS.Lunar);
    expect(Object.keys(BUILTIN_PRESETS)).toEqual(["Lunar", "Warm", "Blue", "Violet"]);

    const changed: Record<string, string> = {
      ink: "#151423",
      panel: "#2d2945",
      "panel-hi": "#353254",
      "panel-lift": "#473d74",
      bone: "#e0e0e0",
      dim: "#d2cec4",
      quiet: "#aea99d",
      "scrim-color": "#12101d",
    };
    for (const key of THEME_KEYS) {
      expect(BUILTIN_PRESETS.Lunar[key], key).toBe(changed[key] ?? BUILTIN_PRESETS.Warm[key]);
    }
  });
});

describe("normaliseHex", () => {
  it("keeps a six-digit hex, lower-cased", () => {
    expect(normaliseHex("#E9E3D4")).toBe("#e9e3d4");
    expect(normaliseHex("  #100e0b ")).toBe("#100e0b");
  });

  it("expands a three-digit hex", () => {
    expect(normaliseHex("#abc")).toBe("#aabbcc");
    expect(normaliseHex("#FFF")).toBe("#ffffff");
  });

  it("refuses anything that is not a hex colour", () => {
    for (const value of ["", "#", "#12", "#1234", "#12345", "#1234567", "red", "rgb(1,2,3)",
      "e9e3d4", "#gggggg", null, undefined, 7, {}]) {
      expect(normaliseHex(value), String(value)).toBeNull();
    }
  });
});

describe("contrastRatio", () => {
  it("is 21 for black against white, either way round", () => {
    expect(contrastRatio("#000000", "#ffffff")).toBeCloseTo(21, 5);
    expect(contrastRatio("#ffffff", "#000000")).toBeCloseTo(21, 5);
  });

  it("is 1 for a colour against itself", () => {
    expect(contrastRatio("#c2a25d", "#c2a25d")).toBeCloseTo(1, 10);
  });

  it("clears 4.5:1 for every text tier of every built-in", () => {
    for (const [name, colors] of Object.entries(BUILTIN_PRESETS)) {
      for (const key of ["bone", "dim", "quiet"] as const) {
        expect(contrastRatio(colors[key], colors.panel), `${name}.${key}`).toBeGreaterThan(4.5);
      }
    }
  });
});

describe("mergeColors", () => {
  it("fills every hole from the default", () => {
    expect(mergeColors({})).toEqual(defaultColors());
    expect(mergeColors(null)).toEqual(defaultColors());
  });

  it("takes the keys it knows and normalises them", () => {
    expect(mergeColors({ ink: "#ABC" }).ink).toBe("#aabbcc");
  });

  it("drops keys it does not know and values it cannot read", () => {
    const merged = mergeColors({ nonsense: "#000000", panel: "not a colour" });
    expect(merged).toEqual(defaultColors());
    expect("nonsense" in merged).toBe(false);
  });

  it("leaves an optional token out rather than filling it", () => {
    for (const key of OPTIONAL_THEME_KEYS) {
      expect(key in mergeColors({})).toBe(false);
    }
  });

  it("keeps an optional token when one is given", () => {
    const merged = mergeColors({ "gen-bg": "#ABCDEF" });
    expect(merged["gen-bg"]).toBe("#abcdef");
    expect("gen-fg" in merged).toBe(false);
  });

  it("clears one back to the CSS default without touching the rest", () => {
    const set = mergeColors({ "gen-bg": "#112233", "gen-fg": "#445566" });
    const cleared = clearOptional(set, "gen-bg");
    expect("gen-bg" in cleared).toBe(false);
    expect(cleared["gen-fg"]).toBe("#445566");
  });

  it("names the colour the button wears while a token is unset", () => {
    const set = defaultColors();
    expect(optionalFallback("gen-bg", set)).toBe(set.bone);
    expect(optionalFallback("gen-fg", set)).toBe(set.ink);
    expect(optionalFallback("halt-bg", set)).toBe(set.alert);
  });
});

describe("presets", () => {
  it("knows its built-ins by name", () => {
    expect(isBuiltin("Lunar")).toBe(true);
    expect(isBuiltin("Warm")).toBe(true);
    expect(isBuiltin("warm")).toBe(false);
    expect(isBuiltin("Mine")).toBe(false);
  });

  it("refuses to let a stored preset shadow a built-in", () => {
    const kept = userPresets({
      Lunar: { ink: "#ffffff" },
      Warm: { ink: "#ffffff" },
      Mine: { ink: "#010203" },
    });
    expect(Object.keys(kept)).toEqual(["Mine"]);
    expect(kept.Mine.ink).toBe("#010203");
    expect(kept.Mine.panel).toBe(defaultColors().panel);
  });

  it("drops a nameless or unreadable preset", () => {
    expect(userPresets({ "   ": { ink: "#000000" } })).toEqual({});
    expect(userPresets(null)).toEqual({});
  });
});

describe("migration", () => {
  it("maps every legacy theme name to its built-in", () => {
    expect(presetForLegacyTheme("lunar")).toBe("Lunar");
    expect(presetForLegacyTheme("warm")).toBe("Warm");
    expect(presetForLegacyTheme("  BLUE ")).toBe("Blue");
    expect(presetForLegacyTheme("violet")).toBe("Violet");
    expect(presetForLegacyTheme("dark")).toBe("Warm");
    expect(presetForLegacyTheme("teal")).toBe("Lunar");
    expect(presetForLegacyTheme(undefined)).toBe("Lunar");
  });

  it("derives the colours from ui.theme when none are saved", () => {
    expect(colorsFromSettings(undefined, "violet")).toEqual(BUILTIN_PRESETS.Violet);
    expect(colorsFromSettings({}, "blue")).toEqual(BUILTIN_PRESETS.Blue);
    expect(colorsFromSettings(null, "dark")).toEqual(BUILTIN_PRESETS.Warm);
  });

  it("prefers a saved set over the legacy name", () => {
    expect(colorsFromSettings({ ink: "#010203" }, "blue").ink).toBe("#010203");
  });

  it("migrates a browser that only ever cached a theme name", () => {
    store["lunar.theme"] = "violet";
    expect(cachedColors()).toEqual(BUILTIN_PRESETS.Violet);
    store["lunar.theme"] = "dark";
    expect(cachedColors()).toEqual(BUILTIN_PRESETS.Warm);
  });
});

describe("applyColors", () => {
  it("writes every token onto the document", () => {
    applyColors({ ink: "#010203" });
    expect(properties["--ink"]).toBe("#010203");
    for (const key of THEME_KEYS) expect(properties[`--${key}`], key).toBeTruthy();
  });

  it("clears the attribute the old named themes used", () => {
    dataset.theme = "blue";
    applyColors(defaultColors());
    expect(dataset.theme).toBeUndefined();
  });

  it("caches what it applied, and reads it back", () => {
    applyColors({ panel: "#123456" });
    expect(cachedColors().panel).toBe("#123456");
  });

  it("prefers the cached set over a stale legacy name", () => {
    store["lunar.theme"] = "violet";
    applyColors({ panel: "#123456" });
    expect(cachedColors().panel).toBe("#123456");
  });

  it("still applies the colours when storage refuses", () => {
    storageSealed = true;
    expect(applyColors({ ink: "#040506" }).ink).toBe("#040506");
    expect(properties["--ink"]).toBe("#040506");
  });

  it("is the defaults when nothing has been cached", () => {
    expect(cachedColors()).toEqual(defaultColors());
  });

  it("is the defaults when the cache is corrupt", () => {
    store["lunar.theme.colors"] = "{not json";
    expect(cachedColors()).toEqual(defaultColors());
  });

  it("does not write an optional token that is unset", () => {
    applyColors(defaultColors());
    for (const key of OPTIONAL_THEME_KEYS) {
      expect(`--${key}` in properties, key).toBe(false);
    }
  });

  it("writes one when it is set, and removes it again when it is not", () => {
    applyColors({ ...defaultColors(), "gen-bg": "#0a0b0c" });
    expect(properties["--gen-bg"]).toBe("#0a0b0c");
    applyColors(defaultColors());
    expect("--gen-bg" in properties).toBe(false);
  });
});
