import { describe, expect, it } from "vitest";
import { buildValidationBody, DEFAULT_VALIDATION, loraParts, middleTrim, neighbour, randomSeeds, seedsForRun, selectCells, validationError, validationPlot, validationResult, type ValidationState } from "./validation";
import { DEFAULT_XYZ, type XyzContext } from "./xyz";

const context: XyzContext = { mode: "txt2img", prompt: "portrait", negative: "", enums: { loras: [{ id: "style.safetensors", label: "style" }] } };
function state(patch: Partial<ValidationState> = {}): ValidationState {
  return { ...DEFAULT_VALIDATION, y: { ...DEFAULT_VALIDATION.y }, seeds: [10, 20], seedCount: 2, ...patch };
}
const image = (i: number) => ({ path: `${i}.png`, relative: `${i}.png`, name: `${i}.png`, url: `/${i}.png` });
const result = () => validationResult({
  images: [image(0), image(1), image(2), image(3), image(4)],
  grid_count: 1, cell_positions: [{ x: 0, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }, { x: 1, y: 0, z: 0 }, { x: 1, y: 1, z: 0 }],
  infotexts: ["grid", "baseline10", "baseline20", "style10", "style20"], seeds: [0, 10, 20, 10, 20], elapsed: 1, preload_note: "Kept in RAM",
}, state(), ["style"], context);

describe("validation runs", () => {
  it("draws the requested number of unsigned 32-bit seeds", () => {
    expect(randomSeeds(2, () => 0)).toEqual([0, 0]);
    expect(randomSeeds(1, () => 1 - Number.EPSILON)).toEqual([0xffffffff]);
    expect(randomSeeds(100).length).toBe(64);
  });
  it("only reuses a complete seed list when Keep seeds is on", () => {
    expect(seedsForRun(state({ keepSeeds: true }), () => 0)).toEqual([10, 20]);
    expect(seedsForRun(state(), () => 0)).toEqual([0, 0]);
    expect(seedsForRun(state({ keepSeeds: true, seeds: [10] }), () => 0)).toEqual([0, 0]);
  });
  it("builds an independent XYZ payload with baseline first and all validation options", () => {
    const before = JSON.stringify(DEFAULT_XYZ);
    const run = state({ folder: "C:/loras", folderLoras: ["C:/loras/a,b.safetensors"], preload: "vram", weight: -0.5 });
    const request = { prompt: "portrait", steps: 20 };
    const body = buildValidationBody(request, run, ["style"], [42, 43]);
    expect(body.mode).toBe("txt2img"); expect(body.request).toBe(request);
    expect(body.x).toEqual({ type: "lora", values: 'None, style, "C:/loras/a,b.safetensors"' });
    expect(body.y).toEqual({ type: "seed", values: "42, 43" });
    expect(body.options).toMatchObject({ lora_axis_weight: -0.5, lora_major: true, save_cells: true, preload: "vram", lora_folder: "C:/loras" });
    expect(JSON.stringify(DEFAULT_XYZ)).toBe(before);
  });
  it("omits the folder option when only normal cards are used", () => {
    expect(buildValidationBody({}, state(), ["style"], [1]).options).not.toHaveProperty("lora_folder");
  });
  it("can omit the baseline and use another Y axis", () => {
    const plot = validationPlot(state({ baseline: false, y: { type: "cfg_scale", values: "1-3 [3]" } }), ["style"]);
    expect(plot.x.values).toBe("style"); expect(plot.y).toEqual({ type: "cfg_scale", values: "1-3 [3]" });
  });
  it("accepts scanned absolute paths alongside the normal catalogue", () => {
    expect(validationError(state({ folder: "C:/loras", folderLoras: ["C:/loras/new.pt"] }), ["style"], context)).toBeNull();
  });
  it("requires a LoRA and enforces the plot cell cap", () => {
    expect(validationError(state(), [], context)).toBe("Pick at least one LoRA");
    expect(validationError(state({ seedCount: 64, seeds: [] }), Array(7).fill("style"), context)).toContain("400");
  });
  it("rejects conflicting axes and invalid numeric ranges", () => {
    expect(validationError(state({ y: { type: "lora", values: "style" } }), ["style"], context)).toContain("already");
    expect(validationError(state({ y: { type: "steps", values: "oops" } }), ["style"], context)).toContain("whole number");
  });
});

describe("validation cells", () => {
  it.each([
    ["foo-000010", { name: "foo-", epoch: "000010" }],
    ["foo_e12", { name: "foo_e", epoch: "12" }],
    ["foo", { name: "foo", epoch: null }],
    ["C:\\loras\\foo-000010.safetensors", { name: "foo-", epoch: "000010" }],
    ["foo12-bar.pt", { name: "foo12-bar", epoch: null }],
    ["None", { name: "Baseline", epoch: null }],
  ])("splits LoRA label %s into name and trailing epoch", (lora, parts) => {
    expect(loraParts(lora)).toEqual(parts);
  });
  it("shortens the middle while retaining the start and last twelve characters", () => {
    const label = "a-very-long-model-name-epoch-000010";
    expect(middleTrim(label, 25)).toBe(`${label.slice(0, 12)}…${label.slice(-12)}`);
    expect(middleTrim(label, 25)).toHaveLength(25);
    expect(middleTrim("foo-000010", 25)).toBe("foo-000010");
    expect(middleTrim(label, 2)).toBe("…0");
    expect(middleTrim(label, 1)).toBe("…");
    expect(middleTrim(label, 0)).toBe("");
    expect(middleTrim("", 2)).toBe("");
  });
  it("pairs each image with its position despite LoRA-major ordering", () => {
    const read = result();
    expect(read.grids).toEqual([image(0)]);
    expect(read.cells[2]).toMatchObject({ image: image(3), position: { x: 1, y: 0, z: 0 }, infotext: "style10", seed: 10 });
    expect(read.columns).toEqual(["Baseline", "style"]); expect(read.rows).toEqual(["10", "20"]);
    expect(read.preloadNote).toBe("Kept in RAM");
  });
  it("navigates spatially rather than through worker order", () => {
    const { cells } = result();
    expect(neighbour(cells, 0, "ArrowRight")).toBe(2);
    expect(neighbour(cells, 0, "ArrowDown")).toBe(1);
    expect(neighbour(cells, 3, "ArrowLeft")).toBe(1);
    expect(neighbour(cells, 3, "ArrowUp")).toBe(2);
    expect(neighbour(cells, 0, "ArrowLeft")).toBe(0);
  });
  it("selects ranges in displayed row order and toggles individual cells", () => {
    const order = [0, 2, 1, 3];
    expect(selectCells([0], 1, 0, order, false, true)).toEqual([0, 2, 1]);
    expect(selectCells([0, 2], 2, 0, order, true, false)).toEqual([0]);
    expect(selectCells([0], 3, 0, order, true, false)).toEqual([0, 3]);
    expect(selectCells([0, 3], 2, 0, order, false, false)).toEqual([2]);
  });
});
