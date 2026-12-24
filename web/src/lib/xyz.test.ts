import { describe as group, expect, it } from "vitest";
import type { LoraEntry } from "./fields";
import {
  applyLoraWeights,
  AXES,
  axesFor,
  axisById,
  buildXyzBody,
  freeLoras,
  cellCount,
  DEFAULT_XYZ,
  describe,
  joinValues,
  LORA_WEIGHT_NEEDS_SR,
  LORA_WEIGHT_TAB_NEEDS,
  overlapLoras,
  MAX_CELLS,
  normalizeXyz,
  parseValues,
  quoteValue,
  splitValues,
  validate,
  xyzFromInfotext,
  type XyzContext,
  type XyzState,
} from "./xyz";

const ENUMS: XyzContext["enums"] = {
  samplers: [
    { id: "euler", label: "Euler" },
    { id: "dpmpp_2m", label: "DPM++ 2M" },
  ],
  schedulers: [
    { id: "normal", label: "Normal" },
    { id: "karras", label: "Karras" },
  ],
  checkpoints: [
    { id: "sd_xl.safetensors", label: "sd_xl.safetensors" },
    { id: "pony, v6.safetensors", label: "pony, v6.safetensors" },
  ],
  vaes: [{ id: "Automatic", label: "Automatic" }],
  upscalers: [
    { id: "Latent", label: "Latent" },
    { id: "ESRGAN_4x", label: "ESRGAN_4x" },
  ],
  // as the store builds them: the file's own name, labelled by its stem
  loras: [
    { id: "style/one.safetensors", label: "one" },
    { id: "two.safetensors", label: "two" },
  ],
};

function context(patch: Partial<XyzContext> = {}): XyzContext {
  return {
    mode: "txt2img",
    prompt: "a cat on a roof",
    negative: "blurry",
    enums: ENUMS,
    ...patch,
  };
}

/**
 * A plot with every axis idle, so each test says which axes it is about. The
 * form's own starting axes are `DEFAULT_XYZ`, checked on their own below.
 */
function state(patch: Partial<XyzState> = {}): XyzState {
  return {
    ...normalizeXyz(null),
    x: { type: "none", values: "" },
    y: { type: "none", values: "" },
    z: { type: "none", values: "" },
    ...patch,
  };
}

const values = (type: string, raw: string, ctx = context()) => {
  const parsed = parseValues(type, raw, ctx);
  if (!parsed.ok) throw new Error(`expected values, got: ${parsed.error}`);
  return parsed.values;
};

const failure = (type: string, raw: string, ctx = context()) => {
  const parsed = parseValues(type, raw, ctx);
  if (parsed.ok) throw new Error(`expected an error, got ${JSON.stringify(parsed.values)}`);
  return parsed.error;
};

group("the axis table", () => {
  it("has no duplicate ids", () => {
    expect(new Set(AXES.map((axis) => axis.id)).size).toBe(AXES.length);
  });

  it("offers the hires axes on txt2img only", () => {
    const ids = axesFor("txt2img").map((axis) => axis.id);
    expect(ids).toContain("hr_scale");
    expect(ids).not.toContain("denoising_strength");
  });

  it("offers denoising on img2img only", () => {
    const ids = axesFor("img2img").map((axis) => axis.id);
    expect(ids).toContain("denoising_strength");
    expect(ids).not.toContain("hr_upscaler");
  });

  it("looks an axis up by id", () => {
    expect(axisById("cfg_scale")?.label).toBe("CFG scale");
    expect(axisById("nonsense")).toBeUndefined();
  });
});

group("splitting the value box", () => {
  it("splits on commas and trims", () => {
    expect(splitValues(" a , b ,c ")).toEqual(["a", "b", "c"]);
  });

  it("drops empties, so a trailing comma is not a cell", () => {
    expect(splitValues("a,,b,")).toEqual(["a", "b"]);
  });

  it("keeps a comma that is inside quotes", () => {
    expect(splitValues('"a, b", c')).toEqual(["a, b", "c"]);
  });

  it("reads a doubled quote as one literal quote", () => {
    expect(splitValues('"say ""hi""", b')).toEqual(['say "hi"', "b"]);
  });

  it("round-trips through the quoting helper", () => {
    const list = ["a, b", 'say "hi"', "plain"];
    expect(splitValues(joinValues(list))).toEqual(list);
    expect(quoteValue("plain")).toBe("plain");
  });
});

group("numbers", () => {
  it("takes a plain list", () => {
    expect(values("steps", "10, 20, 30")).toEqual([10, 20, 30]);
  });

  it("expands an inclusive range", () => {
    expect(values("steps", "4-8")).toEqual([4, 5, 6, 7, 8]);
  });

  it("counts down when the range runs backwards", () => {
    expect(values("steps", "8-5")).toEqual([8, 7, 6, 5]);
  });

  it("takes an explicit step up and down", () => {
    expect(values("steps", "10-30 (+10)")).toEqual([10, 20, 30]);
    expect(values("steps", "30-10 (-10)")).toEqual([30, 20, 10]);
  });

  it("refuses a step that never reaches the end", () => {
    expect(failure("steps", "10-30 (-5)")).toMatch(/counts down/);
    expect(failure("steps", "30-10 (+5)")).toMatch(/counts up/);
  });

  it("spaces [n] values evenly and includes both ends", () => {
    expect(values("cfg_scale", "1-3 [5]")).toEqual([1, 1.5, 2, 2.5, 3]);
    expect(values("steps", "1-10 [4]")).toEqual([1, 4, 7, 10]);
  });

  it("rounds an evenly spaced range on a whole-number axis", () => {
    expect(values("steps", "1-4 [3]")).toEqual([1, 3, 4]);
  });

  it("keeps floats clean", () => {
    expect(values("cfg_scale", "1-2 (+0.1)")).toEqual([1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2]);
  });

  it("reads a lone -1 as a value, not a range", () => {
    expect(values("seed", "-1")).toEqual([-1]);
    expect(values("seed", "-1, 42")).toEqual([-1, 42]);
  });

  it("still reads a range between negative numbers", () => {
    expect(values("subseed_strength", "-3--1")).toEqual([-3, -2, -1]);
  });

  it("refuses something that is not a number", () => {
    expect(failure("steps", "10, twenty")).toMatch(/"twenty"/);
  });

  it("refuses a range longer than the cap", () => {
    expect(failure("steps", "1-5000")).toMatch(new RegExp(String(MAX_CELLS)));
    expect(failure("steps", `1-2 [${MAX_CELLS + 1}]`)).toMatch(new RegExp(String(MAX_CELLS)));
  });
});

group("enums", () => {
  it("matches by id or label, ignoring case", () => {
    expect(values("sampler", "euler, DPM++ 2M")).toEqual(["Euler", "DPM++ 2M"]);
    expect(values("sampler", "EULER")).toEqual(["Euler"]);
  });

  it("names the value it could not find", () => {
    expect(failure("scheduler", "karras, sgm")).toMatch(/"sgm"/);
  });

  it("matches a quoted name that contains a comma", () => {
    expect(values("checkpoint", '"pony, v6.safetensors"')).toEqual(["pony, v6.safetensors"]);
  });

  it("judges nothing while the catalogue is still empty", () => {
    const ctx = context({ enums: {} });
    expect(values("sampler", "whatever", ctx)).toEqual(["whatever"]);
  });
});

group("prompt S/R", () => {
  it("takes the words as typed", () => {
    expect(values("prompt_sr", "cat, dog, fox")).toEqual(["cat", "dog", "fox"]);
  });

  it("wants the search term in one of the prompts", () => {
    const result = validate(
      state({ script: "xyz", x: { type: "prompt_sr", values: "horse, dog" } }),
      context(),
    );
    expect(result.errors.x).toMatch(/"horse" is not in either prompt/);
  });

  it("accepts a term that is only in the negative prompt", () => {
    const result = validate(
      state({ script: "xyz", x: { type: "prompt_sr", values: "blurry, sharp" } }),
      context(),
    );
    expect(result.errors.x).toBeNull();
    expect(result.cells).toBe(2);
  });
});

group("an empty axis", () => {
  it("parses to nothing and stays quiet", () => {
    expect(values("none", "")).toEqual([]);
    const result = validate(state({ script: "xyz" }), context());
    expect(result.active).toBe(false);
    expect(result.summary).toBeNull();
    expect(result.cells).toBe(0);
  });

  it("asks for values once a type is picked", () => {
    const result = validate(
      state({ script: "xyz", x: { type: "steps", values: "  " } }),
      context(),
    );
    expect(result.errors.x).toBe("add at least one value");
    expect(result.summary).toMatch(/^Horizontal: /);
  });
});

group("validation", () => {
  it("multiplies the axes out", () => {
    const result = validate(
      state({
        script: "xyz",
        x: { type: "steps", values: "10, 20, 30" },
        y: { type: "cfg_scale", values: "4-7" },
        z: { type: "sampler", values: "euler, dpmpp_2m" },
      }),
      context(),
    );
    expect(result.errors).toEqual({ x: null, y: null, z: null });
    expect(result.counts).toEqual({ x: 3, y: 4, z: 2 });
    expect(result.cells).toBe(24);
    expect(describe(result)).toBe("X/Y/Z plot · 3×4×2 = 24 images");
  });

  it("describes one axis without a shape", () => {
    const result = validate(
      state({ script: "xyz", x: { type: "steps", values: "10, 20" } }),
      context(),
    );
    expect(describe(result)).toBe("X/Y/Z plot · 2 images");
  });

  it("refuses the same axis twice", () => {
    const result = validate(
      state({
        script: "xyz",
        x: { type: "steps", values: "10" },
        y: { type: "steps", values: "20" },
      }),
      context(),
    );
    expect(result.errors.x).toBeNull();
    expect(result.errors.y).toMatch(/already on Horizontal/);
  });

  it("refuses an axis the current tab does not have", () => {
    const result = validate(
      state({ script: "xyz", x: { type: "hr_scale", values: "1.5, 2" } }),
      context({ mode: "img2img" }),
    );
    expect(result.errors.x).toMatch(/txt2img axis/);
  });

  it("allows that same axis on its own tab", () => {
    const result = validate(
      state({ script: "xyz", x: { type: "hr_scale", values: "1.5, 2" } }),
      context({ mode: "txt2img" }),
    );
    expect(result.errors.x).toBeNull();
  });

  it("refuses a plot over the cell cap", () => {
    const result = validate(
      state({
        script: "xyz",
        x: { type: "steps", values: "1-21" },
        y: { type: "cfg_scale", values: "1-21" },
      }),
      context(),
    );
    expect(result.cells).toBe(441);
    expect(result.summary).toMatch(/over the 400 limit/);
  });

  it("allows a plot exactly at the cap", () => {
    const result = validate(
      state({
        script: "xyz",
        x: { type: "steps", values: "1-20" },
        y: { type: "cfg_scale", values: "1-20" },
      }),
      context(),
    );
    expect(result.cells).toBe(MAX_CELLS);
    expect(result.summary).toBeNull();
  });

  it("reports the first bad axis in X, Y, Z order", () => {
    const result = validate(
      state({
        script: "xyz",
        y: { type: "steps", values: "nope" },
        z: { type: "sampler", values: "also nope" },
      }),
      context(),
    );
    expect(result.summary).toMatch(/^Vertical: /);
  });

  it("counts idle axes once", () => {
    expect(cellCount({ x: 3, y: 0, z: 0 })).toBe(3);
    expect(cellCount({ x: 3, y: 2, z: 0 })).toBe(6);
  });
});

group("the saved state", () => {
  it("falls back to the defaults", () => {
    expect(normalizeXyz(null)).toEqual(DEFAULT_XYZ);
    expect(normalizeXyz("nonsense")).toEqual(DEFAULT_XYZ);
  });

  it("defaults to one shared seed, a legend and saved cells", () => {
    expect(DEFAULT_XYZ.options).toEqual({
      draw_legend: true,
      keep_random_seeds: false,
      save_cells: true,
      include_subgrids: false,
    });
  });

  it("drops an axis type this build no longer has", () => {
    const restored = normalizeXyz({ script: "xyz", x: { type: "gone", values: "1,2" } });
    expect(restored.x).toEqual({ type: "none", values: "1,2" });
    expect(restored.script).toBe("xyz");
  });

  it("keeps only booleans in the options", () => {
    const restored = normalizeXyz({ options: { draw_legend: false, save_cells: "yes" } });
    expect(restored.options.draw_legend).toBe(false);
    expect(restored.options.save_cells).toBe(true);
  });

  it("does not share the default object", () => {
    const restored = normalizeXyz(null);
    restored.options.draw_legend = false;
    expect(DEFAULT_XYZ.options.draw_legend).toBe(true);
  });
});

group("the request body", () => {
  it("wraps the request the tab would have posted, untouched", () => {
    const request = { prompt: "a cat", steps: 20, seed: -1 };
    const body = buildXyzBody(
      "txt2img",
      request,
      state({
        script: "xyz",
        x: { type: "steps", values: "10, 20" },
        z: { type: "none", values: "leftovers" },
      }),
    );
    expect(body).toEqual({
      mode: "txt2img",
      request,
      x: { type: "steps", values: "10, 20" },
      y: { type: "none", values: "" },
      z: { type: "none", values: "" },
      options: DEFAULT_XYZ.options,
    });
    expect(body.request).toBe(request);
  });

  it("carries the img2img mode through", () => {
    const body = buildXyzBody("img2img", { init_image: "x" }, state({ script: "xyz" }));
    expect(body.mode).toBe("img2img");
  });

  it("copies the options rather than aliasing them", () => {
    const source = state({ script: "xyz" });
    const body = buildXyzBody("txt2img", {}, source);
    expect(body.options).not.toBe(source.options);
  });
});

group("the LoRA weight axis", () => {
  it("is offered on both tabs", () => {
    expect(axesFor("txt2img").map((axis) => axis.id)).toContain("lora_weight");
    expect(axesFor("img2img").map((axis) => axis.id)).toContain("lora_weight");
  });

  it("is a float axis, so it takes ranges", () => {
    expect(axisById("lora_weight")?.kind).toBe("float");
    expect(values("lora_weight", "0.2-0.8 [4]")).toEqual([0.2, 0.4, 0.6, 0.8]);
  });

  const withSr = (sr: string, weights = "0.2, 0.8") =>
    state({
      script: "xyz",
      x: { type: "prompt_sr", values: sr },
      y: { type: "lora_weight", values: weights },
      z: { type: "none", values: "" },
    });

  it("passes when a Prompt S/R axis carries a lora tag", () => {
    const result = validate(
      withSr("<lora:detail:1>, <lora:detail:1>"),
      context({ prompt: "a cat <lora:detail:1>" }),
    );
    expect(result.errors.y).toBeNull();
    expect(result.cells).toBe(4);
  });

  it("refuses when there is no Prompt S/R axis at all", () => {
    const result = validate(
      state({
        script: "xyz",
        x: { type: "steps", values: "10, 20" },
        y: { type: "lora_weight", values: "0.2, 0.8" },
        z: { type: "none", values: "" },
      }),
      context(),
    );
    expect(result.errors.y).toBe(LORA_WEIGHT_NEEDS_SR);
    expect(result.summary).toBe(`Vertical: ${LORA_WEIGHT_NEEDS_SR}`);
  });

  it("no longer falls back to the one LoRA in the bar or the prompt", () => {
    const plot = state({
      script: "xyz",
      x: { type: "steps", values: "10, 20" },
      y: { type: "lora_weight", values: "0.2, 0.8" },
    });
    expect(validate(plot, context({ loras: ["one"] })).errors.y).toBe(LORA_WEIGHT_NEEDS_SR);
    expect(validate(plot, context({ prompt: "a cat <lora:one:0.7>" })).errors.y).toBe(
      LORA_WEIGHT_NEEDS_SR,
    );
    expect(validate(plot, context()).errors.y).toBe(LORA_WEIGHT_NEEDS_SR);
  });

  it("LoRA weight (tab) takes any number of tab LoRAs", () => {
    const plot = state({
      script: "xyz",
      x: { type: "steps", values: "10, 20" },
      y: { type: "lora_weight_tab", values: "0.2, 0.8" },
    });
    expect(validate(plot, context({ loras: ["one"] })).errors.y).toBeNull();
    expect(validate(plot, context({ loras: ["one", "two"] })).errors.y).toBeNull();
    expect(validate(plot, context({ prompt: "a cat <lora:one:0.7>" })).errors.y).toBeNull();
    expect(validate(plot, context()).errors.y).toBe(LORA_WEIGHT_TAB_NEEDS);
  });

  it("LoRA weight (tab) refuses when the plot names every tab LoRA", () => {
    const plot = state({
      script: "xyz",
      x: { type: "lora", values: "one" },
      y: { type: "lora_weight_tab", values: "0.2, 0.8" },
    });
    expect(validate(plot, context({ loras: ["one"] })).errors.y).toBe(LORA_WEIGHT_TAB_NEEDS);
    expect(validate(plot, context({ loras: ["one", "two"] })).errors.y).toBeNull();
  });

  it("runs both weight axes side by side", () => {
    const plot = state({
      script: "xyz",
      x: { type: "lora", values: "one" },
      y: { type: "lora_weight", values: "0.2, 0.8" },
      z: { type: "lora_weight_tab", values: "0.5, 1" },
    });
    const result = validate(plot, context({ loras: ["two"] }));
    expect(result.summary).toBeNull();
    expect(result.cells).toBe(4);
  });

  it("refuses when the Prompt S/R axis names no lora", () => {
    const result = validate(withSr("cat, dog"), context({ prompt: "a cat on a roof" }));
    expect(result.errors.y).toBe(LORA_WEIGHT_NEEDS_SR);
  });

  it("accepts a lyco tag and a tag with two weights", () => {
    const both = validate(
      withSr("<lyco:style:0.5:0.5>, <lyco:style:0.5:0.5>"),
      context({ prompt: "x <lyco:style:0.5:0.5>" }),
    );
    expect(both.errors.y).toBeNull();
  });

  it("leaves the other axes' errors alone", () => {
    const result = validate(
      state({
        script: "xyz",
        x: { type: "steps", values: "nonsense" },
        y: { type: "lora_weight", values: "0.2" },
        z: { type: "none", values: "" },
      }),
      context(),
    );
    expect(result.errors.x).toBeTruthy();
    expect(result.errors.y).toBe(LORA_WEIGHT_NEEDS_SR);
  });
});

group("the fresh defaults", () => {
  it("start on Prompt S/R over Seed with nothing typed", () => {
    expect(DEFAULT_XYZ.x).toEqual({ type: "prompt_sr", values: "" });
    expect(DEFAULT_XYZ.y).toEqual({ type: "seed", values: "" });
    expect(DEFAULT_XYZ.z).toEqual({ type: "none", values: "" });
    expect(DEFAULT_XYZ.script).toBe("none");
  });

  it("do not overwrite a saved state that chose otherwise", () => {
    const saved = normalizeXyz({
      script: "xyz",
      x: { type: "steps", values: "10, 20" },
      y: { type: "none", values: "" },
      z: { type: "none", values: "" },
    });
    expect(saved.x).toEqual({ type: "steps", values: "10, 20" });
    expect(saved.y.type).toBe("none");
  });
});

group("the LoRA axis", () => {
  it("is offered on both tabs", () => {
    expect(axesFor("txt2img").some((axis) => axis.id === "lora")).toBe(true);
    expect(axesFor("img2img").some((axis) => axis.id === "lora")).toBe(true);
  });

  it("matches a stem, a path and an extension to the same file", () => {
    expect(values("lora", "one, TWO.safetensors")).toEqual(["one", "two"]);
  });

  it("takes None as a value of its own", () => {
    expect(values("lora", "none, one")).toEqual(["None", "one"]);
  });

  it("refuses a file that is not installed", () => {
    const parsed = parseValues("lora", "missing", context());
    expect(parsed.ok).toBe(false);
  });

  it("takes anything on trust before the list has arrived", () => {
    expect(values("lora", "one", context({ enums: {} }))).toEqual(["one"]);
  });

  it("is reason enough for a LoRA weight axis on its own", () => {
    const result = validate(
      state({
        script: "xyz",
        x: { type: "lora", values: "one, two" },
        y: { type: "lora_weight", values: "0.2, 0.8" },
      }),
      context(),
    );
    expect(result.errors.x).toBeNull();
    expect(result.errors.y).toBeNull();
    expect(result.cells).toBe(4);
  });
});

group("the bar's LoRAs inside the plot", () => {
  const bar: LoraEntry[] = [
    { name: "style/one.safetensors", stem: "one", weight: 0.8 },
    { name: "two.safetensors", stem: "two", weight: 1 },
  ];

  it("leaves every LoRA free when no axis mentions one", () => {
    const free = freeLoras(bar, state({ script: "xyz", x: { type: "steps", values: "10" } }));
    expect(free.map((entry) => entry.stem)).toEqual(["one", "two"]);
  });

  it("drops the ones a LoRA axis names, by stem, path or extension", () => {
    const free = freeLoras(
      bar,
      state({ script: "xyz", z: { type: "lora", values: "style/one.safetensors" } }),
    );
    expect(free.map((entry) => entry.stem)).toEqual(["two"]);
  });

  it("drops the ones a Prompt S/R axis carries as a tag", () => {
    const free = freeLoras(
      bar,
      state({ script: "xyz", y: { type: "prompt_sr", values: "<lora:two:0.4>, <lora:two:0.9>" } }),
    );
    expect(free.map((entry) => entry.stem)).toEqual(["one"]);
  });

  it("does not count the No LoRA cell as naming anything", () => {
    const free = freeLoras(bar, state({ script: "xyz", x: { type: "lora", values: "None" } }));
    expect(free.map((entry) => entry.stem)).toEqual(["one", "two"]);
  });

  it("overrides a free LoRA's weight and nothing else", () => {
    const plot = {
      ...state({ script: "xyz", x: { type: "lora", values: "one" } }),
      loraWeights: { one: 0.1, two: 0.25 },
    };
    expect(applyLoraWeights(bar, plot)).toEqual([
      { name: "style/one.safetensors", stem: "one", weight: 0.8 },
      { name: "two.safetensors", stem: "two", weight: 0.25 },
    ]);
  });

  it("leaves nothing free while LoRA weight (tab) varies the bar", () => {
    const plot = state({ script: "xyz", x: { type: "lora_weight_tab", values: "0.5" } });
    expect(freeLoras(bar, plot)).toEqual([]);
    expect(applyLoraWeights(bar, { ...plot, loraWeights: { one: 0.1 } })).toEqual(bar);
  });

  it("names the bar LoRAs the plot also names", () => {
    const plot = state({ script: "xyz", x: { type: "lora", values: "one, None" } });
    expect(overlapLoras(bar, plot).map((entry) => entry.stem)).toEqual(["one"]);
    expect(overlapLoras(bar, state({ script: "xyz" }))).toEqual([]);
  });

  it("hands back the bar's own weight where no override is set", () => {
    const plot = { ...state({ script: "xyz" }), loraWeights: {} };
    expect(applyLoraWeights(bar, plot)).toEqual(bar);
  });

  it("loads a state saved before plot weights existed", () => {
    expect(normalizeXyz({ script: "xyz" }).loraWeights).toEqual({});
    expect(normalizeXyz({ loraWeights: { one: 0.5, two: "heavy" } }).loraWeights).toEqual({
      one: 0.5,
    });
  });
});

group("reading a grid's infotext back", () => {
  it("restores each axis from its id, with the values as written", () => {
    const got = xyzFromInfotext({
      Script: "X/Y/Z plot",
      "X Type": "Steps",
      "X Values": "10, 20",
      "X Type Id": "steps",
      "Y Type": "Schedule type",
      "Y Values": 'a "b", c',
      "Y Type Id": "scheduler",
    });
    expect(got?.x).toEqual({ type: "steps", values: "10, 20" });
    expect(got?.y).toEqual({ type: "scheduler", values: 'a "b", c' });
    expect(got?.z).toEqual({ type: "none", values: "" });
    expect(got?.warnings).toEqual([]);
  });

  it("falls back to the label, picker or server spelling", () => {
    const got = xyzFromInfotext({
      Script: "X/Y/Z plot",
      "X Type": "cfg scale",
      "X Values": "5, 6",
      "Y Type": "Variation seed",
      "Y Values": "1",
    });
    expect(got?.x.type).toBe("cfg_scale");
    expect(got?.y.type).toBe("subseed");
  });

  it("leaves an unknown axis idle with a warning", () => {
    const got = xyzFromInfotext({
      Script: "X/Y/Z plot",
      "X Type": "Mystery",
      "X Values": "1",
      "Y Type": "Steps",
      "Y Values": "10",
    });
    expect(got?.x).toEqual({ type: "none", values: "" });
    expect(got?.y.type).toBe("steps");
    expect(got?.warnings).toHaveLength(1);
  });

  it("refuses an axis the target tab does not have", () => {
    const got = xyzFromInfotext(
      { Script: "X/Y/Z plot", "X Type": "Hires steps", "X Values": "5" },
      "img2img",
    );
    expect(got?.x.type).toBe("none");
    expect(got?.warnings).toHaveLength(1);
  });

  it("is null without the Script key", () => {
    expect(xyzFromInfotext({ "X Type": "Steps" })).toBeNull();
    expect(xyzFromInfotext(undefined)).toBeNull();
  });
});


group("LoRA axis weight", () => {
  it("defaults older state to 1 and preserves zero and negative weights", () => {
    expect(normalizeXyz({}).loraAxisWeight).toBe(1);
    expect(normalizeXyz({ loraAxisWeight: 0 }).loraAxisWeight).toBe(0);
    expect(normalizeXyz({ loraAxisWeight: -0.25 }).loraAxisWeight).toBe(-0.25);
    expect(normalizeXyz({ loraAxisWeight: Infinity }).loraAxisWeight).toBe(1);
    expect(normalizeXyz({ loraAxisWeight: "0.5" }).loraAxisWeight).toBe(1);
    expect(normalizeXyz({ loraAxisWeight: 10 }).loraAxisWeight).toBe(5);
  });

  it("sends the axis weight with script options whenever any axis selects LoRAs", () => {
    for (const name of ["x", "y", "z"] as const) {
      const plot = state({ [name]: { type: "lora", values: "one, two" }, loraAxisWeight: 0.35 });
      expect(buildXyzBody("txt2img", {}, plot).options).toEqual({ ...plot.options, lora_axis_weight: 0.35 });
    }
  });

  it("imports the suffix and resets to 1 when an older suffix has none", () => {
    const extra = { Script: "X/Y/Z plot", "X Type Id": "lora", "X Values": "one" };
    expect(xyzFromInfotext(extra)?.loraAxisWeight).toBe(1);
    expect(xyzFromInfotext({ ...extra, "LoRA axis weight": "-0.35" })?.loraAxisWeight).toBe(-0.35);
    expect(xyzFromInfotext({ ...extra, "LoRA axis weight": "0" })?.loraAxisWeight).toBe(0);
    expect(xyzFromInfotext({ ...extra, "LoRA axis weight": "junk" })?.loraAxisWeight).toBe(1);
  });
});
