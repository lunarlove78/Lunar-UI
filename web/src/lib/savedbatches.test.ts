import { afterEach, describe, expect, it, vi } from "vitest";
import { batchDrafts, batchRows, deleteSavedBatches, loadSavedBatches, saveBatches } from "./savedbatches";
import type { BatchDraft } from "./validation";

const drafts: BatchDraft[] = [{ id: "old", prompt: "portrait\nwith details", weight: 0.6, seedCount: 2, keepSeeds: true, seeds: [0, 4294967295] }];
afterEach(() => vi.unstubAllGlobals());

describe("Saved validation batches", () => {
  it("round trips every draft field with new ids and independent seed arrays", () => {
    const rows = batchRows(drafts);
    expect(rows[0]).toEqual({ prompt: drafts[0].prompt, weight: 0.6, seedCount: 2, keepSeeds: true, seeds: [0, 4294967295] });
    const loaded = batchDrafts(rows, () => "new");
    expect(loaded).toEqual([{ ...drafts[0], id: "new" }]);
    loaded[0].seeds.push(12);
    expect(rows[0].seeds).toEqual([0, 4294967295]);
    rows[0].seeds.push(42);
    expect(drafts[0].seeds).toEqual([0, 4294967295]);
  });
  it("assigns a separate identity to every loaded row", () => {
    let id = 0;
    expect(batchDrafts([...batchRows(drafts), ...batchRows(drafts)], () => String(++id)).map((row) => row.id)).toEqual(["1", "2"]);
  });
  it("uses the batch endpoints and never sends transient row ids", async () => {
    const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ sets: [] }) });
    vi.stubGlobal("fetch", fetcher);
    await loadSavedBatches();
    expect(fetcher.mock.calls[0][0]).toBe("/api/saved-batches");
    await saveBatches("Test", drafts);
    expect(fetcher.mock.calls[1][0]).toBe("/api/saved-batches");
    expect(fetcher.mock.calls[1][1].method).toBe("POST");
    expect(JSON.parse(fetcher.mock.calls[1][1].body)).toEqual({ name: "Test", rows: batchRows(drafts) });
    await deleteSavedBatches("Test");
    expect(fetcher.mock.calls[2][0]).toBe("/api/saved-batches/delete");
    expect(JSON.parse(fetcher.mock.calls[2][1].body)).toEqual({ name: "Test" });
  });
  it("surfaces server refusals instead of treating them as an empty list", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 422, json: async () => ({ detail: "Invalid batch" }) }));
    await expect(saveBatches("Test", drafts)).rejects.toThrow("Invalid batch");
  });
});
