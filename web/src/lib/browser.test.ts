import { describe, expect, it } from "vitest";
import type { BrowserImage, BrowserItem, BrowserStatus } from "./api";
import {
  columnsFor,
  dropFromCache,
  filtersKey,
  itemAt,
  mergePage,
  moveSelection,
  PAGE,
  pagesFor,
  paramsLine,
  pollDelay,
  queryOf,
  statusLine,
  visibleRange,
  DEFAULT_PREFS,
  FAST_POLL,
  SLOW_POLL,
  type PageCache,
} from "./browser";

function item(id: number): BrowserItem {
  return {
    id,
    name: `a${id}.png`,
    relpath: `sub/a${id}.png`,
    root_id: 1,
    width: 512,
    height: 512,
    mtime: id,
    source: "a1111",
    model: "model",
  };
}

function page(from: number, count: number): BrowserItem[] {
  return Array.from({ length: count }, (_, index) => item(from + index));
}

describe("columnsFor", () => {
  it("fits as many tiles as the width allows, counting the gaps between them", () => {
    // 3 * 128 + 2 * 6 = 396, so 400 holds three and not four
    expect(columnsFor(400, 128, 6)).toBe(3);
    expect(columnsFor(402, 128, 6)).toBe(3);
    expect(columnsFor(536, 128, 6)).toBe(4);
  });

  it("never returns fewer than one column, even before the first measure", () => {
    expect(columnsFor(0, 128, 6)).toBe(1);
    expect(columnsFor(40, 128, 6)).toBe(1);
    expect(columnsFor(-10, 128, 6)).toBe(1);
  });
});

describe("visibleRange", () => {
  const base = { tile: 100, gap: 0, cols: 4, total: 400, overscanRows: 0 };

  it("paints nothing when there is nothing to paint", () => {
    expect(visibleRange({ ...base, total: 0, scrollTop: 0, viewportH: 500 })).toEqual({
      startIndex: 0,
      endIndex: 0,
      padTop: 0,
      padBottom: 0,
      rows: 0,
    });
  });

  it("covers the rows on screen and pads out the rest of the height", () => {
    const range = visibleRange({ ...base, scrollTop: 0, viewportH: 500 });
    expect(range.rows).toBe(100);
    expect(range.startIndex).toBe(0);
    // rows 0..5 are touched by a 500px window at the top
    expect(range.endIndex).toBe(24);
    expect(range.padTop).toBe(0);
    expect(range.padBottom).toBe(94 * 100);
  });

  it("moves the window with the scroll, and the pads with it", () => {
    const range = visibleRange({ ...base, scrollTop: 1000, viewportH: 500 });
    expect(range.startIndex).toBe(40);
    expect(range.endIndex).toBe(64);
    expect(range.padTop).toBe(1000);
    expect(range.padBottom).toBe(84 * 100);
  });

  it("keeps overscan rows alive above and below", () => {
    const range = visibleRange({ ...base, scrollTop: 1000, viewportH: 500, overscanRows: 2 });
    expect(range.startIndex).toBe(32);
    expect(range.endIndex).toBe(72);
    expect(range.padTop).toBe(800);
  });

  it("stops at the last item rather than at the end of its row", () => {
    const range = visibleRange({ ...base, total: 6, scrollTop: 0, viewportH: 500 });
    expect(range.rows).toBe(2);
    expect(range.startIndex).toBe(0);
    expect(range.endIndex).toBe(6);
    expect(range.padBottom).toBe(0);
  });

  it("counts the gap as part of a row's height", () => {
    const range = visibleRange({ ...base, gap: 6, scrollTop: 0, viewportH: 212 });
    expect(range.padBottom).toBe(97 * 106);
    expect(range.endIndex).toBe(12);
  });
});

describe("pagesFor", () => {
  it("asks for nothing when the range is empty", () => {
    expect(pagesFor(0, 0)).toEqual([]);
    expect(pagesFor(40, 12)).toEqual([]);
  });

  it("names every page the range touches, in reading order", () => {
    expect(pagesFor(0, 10)).toEqual([0]);
    expect(pagesFor(0, PAGE)).toEqual([0]);
    expect(pagesFor(PAGE - 1, PAGE + 1)).toEqual([0, 1]);
    expect(pagesFor(PAGE * 2, PAGE * 4)).toEqual([2, 3]);
  });
});

describe("mergePage", () => {
  it("folds an arrived page into the cache", () => {
    const next = mergePage({}, 3, 3, 1, page(0, 2));
    expect(Object.keys(next)).toEqual(["1"]);
    expect(next[1]).toHaveLength(2);
  });

  it("drops a reply for a search that is no longer the one on screen", () => {
    const cache: PageCache = { 0: page(0, 2) };
    expect(mergePage(cache, 3, 4, 1, page(9, 2))).toBe(cache);
  });
});

describe("dropFromCache", () => {
  it("takes the row out and leaves the cache otherwise alone", () => {
    const cache: PageCache = { 0: page(0, 3), 1: page(10, 2) };
    const next = dropFromCache(cache, 1);
    expect(next[0].map((entry) => entry.id)).toEqual([0, 2]);
    expect(next[1]).toHaveLength(2);
  });

  it("returns the same object when nothing matched", () => {
    const cache: PageCache = { 0: page(0, 3) };
    expect(dropFromCache(cache, 99)).toBe(cache);
  });
});

describe("itemAt", () => {
  it("reads a position out of the page that holds it", () => {
    const cache: PageCache = { 1: page(0, PAGE) };
    expect(itemAt(cache, PAGE)?.id).toBe(0);
    expect(itemAt(cache, PAGE + 5)?.id).toBe(5);
  });

  it("is null while the page is still out, and for a bad index", () => {
    expect(itemAt({}, 4)).toBeNull();
    expect(itemAt({ 0: page(0, 2) }, 7)).toBeNull();
    expect(itemAt({ 0: page(0, 2) }, -1)).toBeNull();
  });
});

describe("queryOf and filtersKey", () => {
  it("leaves out the parts that mean 'no filter'", () => {
    expect(queryOf(DEFAULT_PREFS)).toEqual({
      q: undefined,
      root: null,
      source: undefined,
      model: undefined,
      sort: "newest",
    });
  });

  it("trims the search and keeps the chosen root", () => {
    const query = queryOf({ ...DEFAULT_PREFS, query: "  cat  ", root: 4, source: "a1111" });
    expect(query.q).toBe("cat");
    expect(query.root).toBe(4);
    expect(query.source).toBe("a1111");
  });

  it("ignores the tile size, which changes no result", () => {
    expect(filtersKey({ ...DEFAULT_PREFS, tile: 200 })).toBe(filtersKey(DEFAULT_PREFS));
    expect(filtersKey({ ...DEFAULT_PREFS, sort: "name" })).not.toBe(filtersKey(DEFAULT_PREFS));
    expect(filtersKey({ ...DEFAULT_PREFS, query: " cat " })).toBe(
      filtersKey({ ...DEFAULT_PREFS, query: "cat" }),
    );
  });
});

describe("moveSelection", () => {
  it("steps by one across and by a row down", () => {
    expect(moveSelection(0, "ArrowRight", 4, 20)).toBe(1);
    expect(moveSelection(5, "ArrowLeft", 4, 20)).toBe(4);
    expect(moveSelection(5, "ArrowDown", 4, 20)).toBe(9);
    expect(moveSelection(5, "ArrowUp", 4, 20)).toBe(1);
  });

  it("stays put at the edges and for any other key", () => {
    expect(moveSelection(0, "ArrowLeft", 4, 20)).toBe(0);
    expect(moveSelection(19, "ArrowRight", 4, 20)).toBe(19);
    expect(moveSelection(1, "ArrowUp", 4, 20)).toBe(1);
    expect(moveSelection(18, "ArrowDown", 4, 20)).toBe(18);
    expect(moveSelection(4, "Enter", 4, 20)).toBe(4);
  });
});

function status(patch: Partial<BrowserStatus>): BrowserStatus {
  return {
    total: 0,
    scanning: false,
    current: null,
    seen: 0,
    parsed: 0,
    queued: 0,
    roots: [],
    ...patch,
  };
}

describe("statusLine", () => {
  it("names the folder being walked while a scan runs", () => {
    expect(statusLine(status({ scanning: true, current: "D:/pics", parsed: 40 }))).toBe(
      "Indexing D:/pics: parsed 40",
    );
  });

  it("counts the index when nothing is running", () => {
    expect(statusLine(status({ total: 1 }))).toBe("1 image");
    expect(statusLine(status({ total: 2 }))).toContain("images");
    expect(statusLine(null)).toBe("");
  });
});

describe("pollDelay", () => {
  it("is fast while there is something to watch and slow otherwise", () => {
    expect(pollDelay(status({ scanning: true }))).toBe(FAST_POLL);
    expect(pollDelay(status({ queued: 2 }))).toBe(FAST_POLL);
    expect(pollDelay(status({}))).toBe(SLOW_POLL);
    expect(pollDelay(null)).toBe(SLOW_POLL);
  });
});

describe("paramsLine", () => {
  const image: BrowserImage = {
    id: 1,
    path: "D:/pics/a.png",
    name: "a.png",
    root_id: 1,
    width: 512,
    height: 768,
    size: 10,
    mtime: 0,
    format: "PNG",
    source: "a1111",
    prompt: "cat",
    negative: "",
    model: "sdxl",
    sampler: "Euler a",
    scheduler: "karras",
    steps: 20,
    cfg: 7,
    seed: 12,
    params: null,
    infotext: null,
    tags: null,
    raw: {},
  };

  it("reads as one line of the settings that are known", () => {
    expect(paramsLine(image)).toBe("sdxl / Euler a / karras / 20 steps / CFG 7 / seed 12 / 512x768");
  });

  it("leaves out what the reader did not find", () => {
    expect(paramsLine({ ...image, model: null, sampler: null, scheduler: null, seed: null })).toBe(
      "20 steps / CFG 7 / 512x768",
    );
  });
});
