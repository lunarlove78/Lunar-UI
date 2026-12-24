import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, type BrowserItem, type BrowserStatus } from "./api";
import * as browser from "./browser";

const item = (id: number) => ({ id, name: `${id}.png`, relpath: `${id}.png`, mtime: id }) as BrowserItem;
const status = (part: Partial<BrowserStatus> = {}) =>
  ({ total: 2, scanning: false, current: null, seen: 0, parsed: 0, queued: 0, roots: [], ...part }) as BrowserStatus;
const gone = () => Promise.reject(new ApiError("that image is no longer there", 404));
const search = (...ids: number[]) => Promise.resolve({ total: ids.length, items: ids.map(item) });

describe("the browser's state when something fails", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.spyOn(api, "browserStatus").mockImplementation(() => Promise.resolve(status()));
    vi.spyOn(api, "browserSearch").mockImplementation(() => search(1, 2));
    vi.spyOn(api, "browserFacets").mockResolvedValue({ sources: [], models: [] });
    vi.spyOn(api, "browserTags").mockResolvedValue({ tags: [] });
  });
  afterEach(() => {
    browser.stopWatching();
    browser.unavailable.value = false;
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("drops one missing picture and keeps the rest", async () => {
    browser.startWatching();
    await browser.resetResults();
    vi.spyOn(api, "browserImage").mockImplementation(gone);
    vi.mocked(api.browserSearch).mockImplementation(() => search(2));
    await browser.openDetail(0);
    expect(browser.unavailable.value).toBe(false);
    expect(browser.detail.value).toBeNull();
    await vi.advanceTimersByTimeAsync(500);
    expect(browser.total.value).toBe(1);
    expect(browser.itemAt(browser.pages.value, 0)?.id).toBe(2);
  });

  it("comes back by itself after the status route was missing", async () => {
    vi.mocked(api.browserStatus).mockImplementationOnce(gone);
    await browser.pollOnce();
    expect(browser.unavailable.value).toBe(true);
    await browser.pollOnce();
    expect(browser.unavailable.value).toBe(false);
    expect(browser.total.value).toBe(2);
  });

  it("asks again for a page that failed", async () => {
    browser.startWatching();
    await vi.advanceTimersByTimeAsync(0);
    vi.mocked(api.browserSearch).mockRejectedValueOnce(new ApiError("server unreachable", 0));
    await browser.resetResults();
    expect(browser.pages.value[0]).toBeUndefined();
    await vi.advanceTimersByTimeAsync(browser.RETRY);
    expect(browser.pages.value[0]).toHaveLength(2);
  });

  it("keeps a picture whose thumbnail failed while the server was away", async () => {
    await browser.resetResults();
    vi.spyOn(api, "browserImage").mockRejectedValue(new ApiError("server unreachable", 0));
    expect(await browser.checkGone(1)).toBe(false);
    expect(browser.total.value).toBe(2);
  });

  it("polls once at a time however often the tab is left and opened", async () => {
    for (let i = 0; i < 5; i += 1) {
      browser.startWatching();
      browser.stopWatching();
    }
    browser.startWatching();
    await vi.advanceTimersByTimeAsync(0);
    vi.mocked(api.browserStatus).mockClear();
    await vi.advanceTimersByTimeAsync(browser.SLOW_POLL);
    expect(api.browserStatus).toHaveBeenCalledTimes(1);
  });

  it("does not count every tag again for each new picture", async () => {
    await browser.loadFacets();
    vi.mocked(api.browserTags).mockClear();
    for (let total = 3; total < 8; total += 1) {
      vi.mocked(api.browserStatus).mockResolvedValueOnce(status({ total }));
      await browser.pollOnce();
    }
    expect(api.browserTags).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(browser.FACETS_EVERY);
    await browser.pollOnce();
    await vi.advanceTimersByTimeAsync(0);
    expect(api.browserTags).toHaveBeenCalledTimes(1);
  });
});
