import { describe, expect, it } from "vitest";
import type { JobResult } from "./api";
import {
  cellKey, emptySession, fillBatch, keptCells, loadSession, nextRunLoras,
  removeBatch, saveSession, SESSION_KEY, sessionLoras, sessionResult, toggleCell, toggleColumn,
  DEFAULT_VALIDATION, zoomScroll, type Batch, type Session,
} from "./validation";

const image = (name: string) => ({ name, url: `/${name}`, path: name, relative: name });
const block = (id = "one", loras = ["None", "a", "b"]): Batch => ({
  id, prompt: "portrait", weight: 0.7, seeds: [10, 20], status: "pending", loras, cells: {}, crossed: [],
});
const result: JobResult = {
  images: [image("grid"), image("b20"), image("none10"), image("b10"), image("none20")],
  grid_count: 1, cell_positions: [{ x: 1, y: 1, z: 0 }, { x: 0, y: 0, z: 0 }, { x: 1, y: 0, z: 0 }, { x: 0, y: 1, z: 0 }],
  seeds: [0, 20, 10, 10, 20], infotexts: ["grid", "b 20", "none 10", "b 10", "none 20"], elapsed: 1,
};
const session = (): Session => ({ loras: ["None", "a", "b"], crossedLoras: ["a"], batches: [fillBatch(block("one", ["None", "b"]), result)] });
function storage(initial?: string) {
  const values: Record<string, string> = initial === undefined ? {} : { [SESSION_KEY]: initial };
  return { getItem: (key: string) => values[key] ?? null, setItem: (key: string, value: string) => { values[key] = value; } };
}

describe("Validation sessions", () => {
  it("removes a block with its cells and crosses without changing the other block", () => {
    const original = toggleCell(session(), "one", "b|10");
    const other = fillBatch(block("two", ["None", "b"]), result);
    original.batches.push(other);
    const next = removeBatch(original, "one");
    expect(next.batches).toEqual([other]);
    expect(next.batches[0]).toBe(other);
    expect(sessionResult(next)?.cells.every((cell) => cell.batchId === "two")).toBe(true);
    expect(next.crossedLoras).toEqual(["a"]);
    expect(original.batches).toHaveLength(2);
    expect(original.batches[0].crossed).toEqual(["b|10"]);
    expect(removeBatch(original, "missing")).toBe(original);
  });
  it("empties column identities and crosses when the final block is removed", () => {
    expect(removeBatch(session(), "one")).toEqual(emptySession());
  });
  it("fixes unique columns with None first when baseline is on", () => {
    expect(sessionLoras({ ...DEFAULT_VALIDATION, folderLoras: ["C:/a.pt"] }, ["a", "a"])).toEqual(["None", "a", "C:/a.pt"]);
    expect(sessionLoras({ ...DEFAULT_VALIDATION, baseline: false }, ["a"])).toEqual(["a"]);
  });
  it("maps a skipped middle column using the batch's own identities and returned positions", () => {
    const b = session().batches[0];
    expect(b.cells["b|20"]).toMatchObject({ image: image("b20"), infotext: "b 20", seed: 20 });
    expect(b.cells["None|10"].image).toEqual(image("none10"));
    expect(b.cells["a|20"]).toBeUndefined();
    expect(b.status).toBe("done");
  });
  it("does not invent cells for missing or invalid positions", () => {
    expect(fillBatch(block(), { ...result, cell_positions: undefined }).cells).toEqual({});
    expect(fillBatch(block(), { ...result, cell_positions: [{ x: 9, y: 0, z: 0 }, { x: 0, y: 9, z: 0 }, { x: 0, y: 0, z: 1 }] }).cells).toEqual({});
  });
  it("crosses and restores columns immutably, leaving individual crosses intact", () => {
    const original = session();
    const crossed = toggleCell(original, "one", "b|10");
    const removed = toggleColumn(crossed, "b");
    expect(nextRunLoras(removed)).toEqual(["None"]);
    const restored = toggleColumn(removed, "b");
    expect(nextRunLoras(restored)).toEqual(["None", "b"]);
    expect(restored.batches[0].crossed).toEqual(["b|10"]);
    expect(original.batches[0].crossed).toEqual([]);
    expect(toggleColumn(original, "missing")).toBe(original);
  });
  it("toggles only existing cells in the addressed batch", () => {
    const s = session();
    s.batches.push(fillBatch(block("two", ["None", "b"]), result));
    const next = toggleCell(s, "two", "b|10");
    expect(next.batches[0].crossed).toEqual([]);
    expect(next.batches[1].crossed).toEqual(["b|10"]);
    expect(toggleCell(next, "two", "a|10").batches[1].crossed).toEqual(["b|10"]);
    expect(toggleCell(next, "two", "b|10").batches[1].crossed).toEqual([]);
  });
  it("keeps only real cells with neither a column nor a cell cross, in displayed order", () => {
    const s = toggleCell(toggleColumn(session(), "b"), "one", "None|20");
    expect(keptCells(s).map((cell) => cell.image.name)).toEqual(["none10"]);
  });
  it("adapts multiple blocks to fixed X positions and distinct global seed rows", () => {
    const s = session();
    s.batches.push(fillBatch(block("two", ["None", "b"]), result));
    const read = sessionResult(s)!;
    expect(read.columns).toEqual(["Baseline", "a", "b"]);
    expect(read.rows).toEqual(["10", "20", "10", "20"]);
    expect(read.cells[5]).toMatchObject({ batchId: "two", key: "b|10", position: { x: 2, y: 2, z: 0 } });
    expect(sessionResult(emptySession())).toBeNull();
  });
  it("keeps keys intact when LoRA identities contain a separator", () => {
    expect(cellKey("folder/a|b", 123)).toBe("folder/a|b|123");
  });
  it("keeps a zoomed image point under the pointer with fixed labels and headers", () => {
    for (const fixed of [84, 34 + 3 * 28]) {
      const scroll = 300, pointer = 200, ratio = 1.25;
      const next = zoomScroll(scroll, pointer, fixed, ratio);
      expect((next + pointer - fixed) / ratio).toBe(scroll + pointer - fixed);
      expect(zoomScroll(next, pointer, fixed, 1 / ratio)).toBe(scroll);
    }
    expect(zoomScroll(0, 0, 84, 2)).toBe(0);
  });
});

describe("Validation persistence", () => {
  it("restores cells containing just image and infotext and derives their viewer positions", () => {
    const s: Session = { loras: ["a"], crossedLoras: [], batches: [{ ...block("one", ["a"]), seeds: [10], status: "done",
      cells: { "a|10": { image: image("a10"), infotext: "a 10" } } }] };
    const restored = loadSession(storage(JSON.stringify(s)));
    expect(restored).toEqual(s);
    expect(sessionResult(restored)?.cells[0]).toMatchObject({ seed: 10, position: { x: 0, y: 0, z: 0 } });
  });
  it("round-trips images, metadata, cross marks and folder through the versioned key", () => {
    const saved = storage(), s = toggleCell({ ...session(), folder: "C:/loras" }, "one", "b|10");
    saveSession(s, saved);
    expect(saved.getItem(SESSION_KEY)).toBeTruthy();
    expect(loadSession(saved)).toEqual(s);
  });
  it("recovers unfinished batches as errors without losing completed cells", () => {
    const s = session();
    s.batches.push(block("two"), { ...block("three"), status: "running" });
    const read = loadSession(storage(JSON.stringify(s)));
    expect(read.batches.map((b) => b.status)).toEqual(["done", "error", "error"]);
    expect(read.batches[0].cells).toEqual(s.batches[0].cells);
  });
  it.each(["{bad", "null", '{"loras":[]}', JSON.stringify({ ...session(), crossedLoras: ["gone"] }),
    JSON.stringify({ ...session(), batches: [{ ...block(), cells: { bad: {} } }] }),
    JSON.stringify({ ...session(), batches: [{ ...block(), seeds: ["bad"] }] }),
    JSON.stringify({ ...session(), batches: [{ ...block(), crossed: ["missing"] }] }),
    JSON.stringify({ ...session(), loras: ["a", "None"] }),
  ])("ignores malformed stored data: %s", (raw) => {
    expect(loadSession(storage(raw))).toEqual(emptySession());
  });
  it("tolerates unavailable and full storage", () => {
    const denied = { getItem: () => { throw new Error("denied"); }, setItem: () => { throw new Error("full"); } };
    expect(loadSession(denied)).toEqual(emptySession());
    expect(() => saveSession(session(), denied)).not.toThrow();
  });
});
