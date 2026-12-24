import { describe, expect, it } from "vitest";
import {
  batchDetail,
  clockTime,
  LOG_LIMIT,
  makeEntry,
  normalizeLog,
  perBatch,
  perBatchLabel,
  planLabel,
  pushEntry,
  readBatchTimes,
  type GenLogEntry,
} from "./genlog";

function entry(patch: Partial<GenLogEntry> = {}): GenLogEntry {
  return {
    id: "job",
    at: 1_700_000_000_000,
    tab: "txt2img",
    size: 2,
    count: 3,
    elapsed: 30,
    batchTimes: [],
    images: 6,
    ...patch,
  };
}

describe("makeEntry", () => {
  it("reads the plan and the result", () => {
    const made = makeEntry(
      "j1",
      "img2img",
      5,
      { size: 4, count: 2 },
      {
        images: [
          { url: "a", name: "a" },
          { url: "b", name: "b" },
        ] as never,
        elapsed: 12.5,
        batch_times: [6, 6.5],
      },
    );
    expect(made).toMatchObject({
      id: "j1",
      tab: "img2img",
      at: 5,
      size: 4,
      count: 2,
      elapsed: 12.5,
      batchTimes: [6, 6.5],
      images: 2,
    });
  });

  it("copes with an older worker that sends no batch times", () => {
    const made = makeEntry("j", "txt2img", 1, { size: 1, count: 1 }, { elapsed: 3 });
    expect(made.batchTimes).toEqual([]);
    expect(made.images).toBe(0);
  });

  it("clamps a nonsense plan to one by one", () => {
    const made = makeEntry("j", "t", 1, { size: 0, count: Number.NaN }, {});
    expect([made.size, made.count, made.elapsed]).toEqual([1, 1, null]);
  });
});

describe("readBatchTimes", () => {
  it("keeps only times", () => {
    expect(readBatchTimes([1, "2", null, -1, 3.5, Number.NaN])).toEqual([1, 3.5]);
    expect(readBatchTimes(undefined)).toEqual([]);
  });
});

describe("pushEntry", () => {
  it("puts the newest first", () => {
    const next = pushEntry([entry({ id: "a" })], entry({ id: "b" }));
    expect(next.map((row) => row.id)).toEqual(["b", "a"]);
  });

  it("does not log one job twice", () => {
    const next = pushEntry(
      [entry({ id: "a" }), entry({ id: "b" })],
      entry({ id: "a", elapsed: 9 }),
    );
    expect(next.map((row) => row.id)).toEqual(["a", "b"]);
    expect(next[0].elapsed).toBe(9);
  });

  it("keeps the last 200", () => {
    let log: GenLogEntry[] = [];
    for (let index = 0; index < LOG_LIMIT + 25; index += 1) {
      log = pushEntry(log, entry({ id: `j${index}` }));
    }
    expect(log).toHaveLength(200);
    expect(log[0].id).toBe(`j${LOG_LIMIT + 24}`);
    expect(log[199].id).toBe("j25");
  });
});

describe("normalizeLog", () => {
  it("drops rows that are not rows and repairs the rest", () => {
    const rows = normalizeLog([
      null,
      { id: "", at: 1 },
      { id: "x", at: -1 },
      { id: "ok", at: 1000, size: "3", count: 2, elapsed: "bad", batchTimes: [1, "z"] },
    ]);
    expect(rows).toEqual([
      { id: "ok", at: 1000, tab: "", size: 3, count: 2, elapsed: null, batchTimes: [1], images: 0 },
    ]);
  });

  it("reads anything else as an empty log", () => {
    expect(normalizeLog("nope")).toEqual([]);
    expect(normalizeLog(null)).toEqual([]);
  });

  it("never returns more than the limit", () => {
    const many = Array.from({ length: 300 }, (_, index) => ({ id: `j${index}`, at: index + 1 }));
    expect(normalizeLog(many)).toHaveLength(LOG_LIMIT);
  });
});

describe("formatting", () => {
  it("writes the clock as two digits each", () => {
    const at = new Date(2024, 0, 2, 3, 4, 5).getTime();
    expect(clockTime(at)).toBe("03:04:05");
  });

  it("says size x count", () => {
    expect(planLabel(entry({ size: 4, count: 3 }))).toBe("4 x 3");
  });

  it("uses the real per-batch times when there are some", () => {
    const row = entry({ batchTimes: [8, 12], elapsed: 25 });
    expect(perBatch(row)).toBe(10);
    expect(perBatchLabel(row)).toBe("10.0s");
    expect(batchDetail(row)).toBe("1: 8.0s\n2: 12.0s");
  });

  it("falls back to elapsed over count, marked as an estimate", () => {
    const row = entry({ elapsed: 30, count: 3 });
    expect(perBatch(row)).toBe(10);
    expect(perBatchLabel(row)).toBe("~10.0s");
    expect(batchDetail(row)).toBe("");
  });

  it("does not call a single batch an estimate", () => {
    expect(perBatchLabel(entry({ elapsed: 7, count: 1 }))).toBe("7.0s");
  });

  it("has nothing to say without a time", () => {
    expect(perBatch(entry({ elapsed: null }))).toBeNull();
    expect(perBatchLabel(entry({ elapsed: null }))).toBe("—");
  });
});
