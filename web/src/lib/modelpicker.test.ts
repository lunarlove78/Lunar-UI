/**
 * The model picker's arithmetic: which rows exist, in what order, which of
 * them the arrows can land on, and what mark each model wears.
 *
 * No DOM. `persist` is wrapped in try/catch, so with no localStorage under
 * vitest's node environment the favourites list simply starts empty and
 * nothing is saved -- which is exactly what these need.
 */

import { beforeEach, describe, expect, it } from "vitest";
import {
  ALL_HEADING,
  FAVOURITES_HEADING,
  favourites,
  isFavourite,
  nextActive,
  pickerRows,
  rowOf,
  toggleFavourite,
  typeMark,
} from "./modelpicker";
import type { ModelOption } from "./modelref";

const OPTIONS: ModelOption[] = [
  { id: "a.safetensors", label: "a.safetensors" },
  { id: "b.safetensors", label: "b.safetensors" },
  { id: "c.safetensors", label: "c.safetensors" },
  { id: "diffusion_models/anima.safetensors", label: "anima.safetensors · diffusion model" },
];

beforeEach(() => {
  favourites.value = [];
});

describe("the rows", () => {
  it("is one flat list with no headings when nothing is starred", () => {
    const rows = pickerRows(OPTIONS, []);
    expect(rows.every((row) => row.kind === "model")).toBe(true);
    expect(rows.map((row) => row.option!.id)).toEqual(OPTIONS.map((o) => o.id));
  });

  it("puts the starred models first, under their own heading", () => {
    const rows = pickerRows(OPTIONS, ["c.safetensors", "a.safetensors"]);
    expect(rows.map((row) => (row.kind === "heading" ? row.label : row.option!.id))).toEqual([
      FAVOURITES_HEADING,
      // catalogue order inside the section, not the order they were starred
      "a.safetensors",
      "c.safetensors",
      ALL_HEADING,
      "b.safetensors",
      "diffusion_models/anima.safetensors",
    ]);
  });

  it("never lists the same model twice", () => {
    const rows = pickerRows(OPTIONS, ["b.safetensors"]);
    const ids = rows.filter((row) => row.kind === "model").map((row) => row.option!.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids).toHaveLength(OPTIONS.length);
  });

  it("drops a favourite the catalogue no longer offers", () => {
    const rows = pickerRows(OPTIONS, ["gone.safetensors", "a.safetensors"]);
    const labels = rows.map((row) => (row.kind === "heading" ? row.label : row.option!.id));
    expect(labels).not.toContain("gone.safetensors");
    expect(labels[1]).toBe("a.safetensors");
  });

  it("leaves out the second heading when everything is starred", () => {
    const rows = pickerRows(OPTIONS, OPTIONS.map((o) => o.id));
    expect(rows.filter((row) => row.kind === "heading")).toHaveLength(1);
  });

  it("finds the row one ref sits on", () => {
    const rows = pickerRows(OPTIONS, ["c.safetensors"]);
    expect(rowOf(rows, "c.safetensors")).toBe(1);
    expect(rowOf(rows, "nothing")).toBe(-1);
  });
});

describe("starring one", () => {
  it("adds it, then takes it away again", () => {
    toggleFavourite("a.safetensors");
    expect(favourites.value).toEqual(["a.safetensors"]);
    expect(isFavourite("a.safetensors")).toBe(true);

    toggleFavourite("a.safetensors");
    expect(favourites.value).toEqual([]);
    expect(isFavourite("a.safetensors")).toBe(false);
  });

  it("keeps the ones already there", () => {
    toggleFavourite("a.safetensors");
    toggleFavourite("b.safetensors");
    expect(favourites.value).toEqual(["a.safetensors", "b.safetensors"]);
    toggleFavourite("a.safetensors");
    expect(favourites.value).toEqual(["b.safetensors"]);
  });

  it("ignores an empty ref", () => {
    toggleFavourite("");
    expect(favourites.value).toEqual([]);
  });
});

describe("the type mark", () => {
  const arch = {
    "a.safetensors": "sdxl",
    "b.safetensors": "sdxl-vpred",
    "diffusion_models/anima.safetensors": "anima",
    "c.safetensors": "something-new",
  };

  it("names the three the server recognises", () => {
    expect(typeMark(arch, "a.safetensors")).toBe("XL");
    expect(typeMark(arch, "b.safetensors")).toBe("XL-V");
    expect(typeMark(arch, "diffusion_models/anima.safetensors")).toBe("Anima");
  });

  it("marks nothing it does not know, and nothing that is not listed", () => {
    expect(typeMark(arch, "c.safetensors")).toBe("");
    expect(typeMark(arch, "missing.safetensors")).toBe("");
    expect(typeMark(undefined, "a.safetensors")).toBe("");
  });
});

describe("the arrow keys", () => {
  const rows = pickerRows(OPTIONS, ["a.safetensors"]);
  // [heading, a, heading, b, c, anima]

  it("lands on the first model from nothing active", () => {
    expect(nextActive(rows, -1, 1)).toBe(1);
  });

  it("steps over a heading", () => {
    expect(nextActive(rows, 1, 1)).toBe(3);
    expect(nextActive(rows, 3, -1)).toBe(1);
  });

  it("wraps at both ends, onto a model and not a heading", () => {
    expect(nextActive(rows, rows.length - 1, 1)).toBe(1);
    expect(nextActive(rows, 1, -1)).toBe(rows.length - 1);
  });

  it("has nowhere to go in an empty list", () => {
    expect(nextActive([], -1, 1)).toBe(-1);
  });

  it("has nowhere to go in a list of nothing but headings", () => {
    expect(nextActive([{ kind: "heading", label: "x" }], -1, 1)).toBe(-1);
  });
});
