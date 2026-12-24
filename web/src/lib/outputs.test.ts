import { describe, expect, it } from "vitest";
import type { JobImage, JobResult } from "./api";
import {
  applyResult,
  batchItems,
  emptyOutput,
  emptyOutputs,
  HISTORY_LIMIT,
  patchOutput,
  pushHistory,
  routeResult,
  selectedIndex,
  viewedImage,
  viewedIndex,
  viewedInfotext,
  viewedList,
  viewedSeed,
  viewedSelectionPatch,
  viewedSource,
  type HistoryItem,
} from "./outputs";

function image(name: string): JobImage {
  return { path: `/out/${name}`, relative: name, url: `/img/${name}`, name };
}

function item(name: string): HistoryItem {
  return { image: image(name), infotext: name, seed: null };
}

const RESULT: JobResult = {
  images: [image("a.png"), image("b.png")],
  infotexts: ["first", "second"],
  seeds: [11, 12],
  elapsed: 4.5,
};

describe("applyResult", () => {
  it("takes the whole result and selects the first image", () => {
    const state = applyResult(emptyOutput(), RESULT);
    expect(state.images).toHaveLength(2);
    expect(state.infotexts).toEqual(["first", "second"]);
    expect(state.seeds).toEqual([11, 12]);
    expect(state.selected).toBe(0);
    expect(state.elapsed).toBe(4.5);
    expect(state.lastSeed).toBe(11);
    expect(state.preview).toBeNull();
  });

  it("leaves the gallery alone when a job came back with nothing", () => {
    const filled = applyResult(emptyOutput(), RESULT);
    const after = applyResult({ ...filled, preview: "data:live" }, null);
    expect(after.images).toHaveLength(2);
    expect(after.lastSeed).toBe(11);
    // the preview always goes: the job it belonged to is over
    expect(after.preview).toBeNull();
  });

  it("keeps the previous last seed when the result carried none", () => {
    const filled = applyResult(emptyOutput(), RESULT);
    const after = applyResult(filled, { ...RESULT, seeds: [] });
    expect(after.lastSeed).toBe(11);
  });
});

describe("history", () => {
  const SECOND: JobResult = {
    images: [image("c.png")],
    infotexts: ["third"],
    seeds: [99],
    elapsed: 1,
  };

  it("flattens the finished job into history as it lands", () => {
    const first = applyResult(emptyOutput(), RESULT);
    // batch order: image 0 first
    expect(first.history.map((entry) => entry.image.name)).toEqual(["a.png", "b.png"]);
    expect(first.history.map((entry) => entry.infotext)).toEqual(["first", "second"]);
    expect(first.history.map((entry) => entry.seed)).toEqual([11, 12]);

    const second = applyResult(first, SECOND);
    expect(second.images).toHaveLength(1);
    expect(second.history).toHaveLength(3);
    expect(second.history.map((entry) => entry.image.name)).toEqual([
      "c.png",
      "a.png",
      "b.png",
    ]);
  });

  it("reaches history on the very first single image", () => {
    const state = applyResult(emptyOutput(), SECOND);
    expect(state.history.map((entry) => entry.image.name)).toEqual(["c.png"]);
  });

  it("puts the newest images at the front", () => {
    let state = applyResult(emptyOutput(), RESULT);
    state = applyResult(state, SECOND);
    state = applyResult(state, RESULT);
    expect(state.history.map((entry) => entry.seed)).toEqual([11, 12, 99, 11, 12]);
  });

  it("does not grow on a job that came back with nothing", () => {
    const first = applyResult(emptyOutput(), RESULT);
    expect(applyResult(first, null).history).toBe(first.history);
  });

  it("drops the oldest images once the cap is passed", () => {
    const many = new Array(80).fill(null).map(() => item("x.png"));
    let history = pushHistory([], many);
    history = pushHistory(history, many);
    history = pushHistory(history, [item("newest.png"), ...many]);
    expect(history).toHaveLength(HISTORY_LIMIT);
    expect(history[0].image.name).toBe("newest.png");
  });

  it("keeps nothing when there is nothing to add", () => {
    const history = [item("a.png")];
    expect(pushHistory(history, [])).toBe(history);
  });

  it("flattens the batch with the blanks a short result left", () => {
    const state = { ...emptyOutput(), images: [image("a.png")], infotexts: [], seeds: [] };
    expect(batchItems(state)).toEqual([{ image: image("a.png"), infotext: "", seed: null }]);
  });

  it("goes back to the batch when a new result lands", () => {
    let state = applyResult(emptyOutput(), RESULT);
    state = applyResult(state, RESULT);
    state = { ...state, view: "history", historySelected: 1 };
    state = applyResult(state, RESULT);
    expect(state.view).toBe("batch");
    expect(state.historySelected).toBe(0);
    expect(state.selected).toBe(0);
  });
});

describe("routeResult", () => {
  it("puts the results on the tab that asked, and nowhere else", () => {
    const map = routeResult(emptyOutputs(), "img2img", RESULT);
    expect(map.img2img.images).toHaveLength(2);
    expect(map.txt2img.images).toHaveLength(0);
    expect(map.txt2img.lastSeed).toBeNull();
  });

  it("keeps Inpaint's results off img2img's gallery", () => {
    const map = routeResult(emptyOutputs(), "inpaint", RESULT);
    expect(map.inpaint.images).toHaveLength(2);
    expect(map.img2img.images).toHaveLength(0);
    expect(map.txt2img.images).toHaveLength(0);
  });

  it("never lets one tab's job overwrite the other's gallery", () => {
    let map = routeResult(emptyOutputs(), "txt2img", RESULT);
    const before = map.txt2img;
    map = routeResult(map, "img2img", {
      images: [image("c.png")],
      infotexts: ["third"],
      seeds: [99],
      elapsed: 1,
    });
    expect(map.txt2img).toBe(before);
    expect(map.img2img.seeds).toEqual([99]);
    expect(map.txt2img.seeds).toEqual([11, 12]);
  });
});

describe("patchOutput", () => {
  it("touches one tab only", () => {
    const map = patchOutput(emptyOutputs(), "img2img", { preview: "data:x" });
    expect(map.img2img.preview).toBe("data:x");
    expect(map.txt2img.preview).toBeNull();
  });
});

describe("selectedIndex", () => {
  it("clamps a selection that outlived its gallery", () => {
    const state = { ...applyResult(emptyOutput(), RESULT), selected: 7 };
    expect(selectedIndex(state)).toBe(1);
  });

  it("is zero when there is nothing to show", () => {
    expect(selectedIndex(emptyOutput())).toBe(0);
  });
});

describe("what is being looked at", () => {
  /** A batch of two, with one earlier image behind it. */
  function withHistory() {
    let state = applyResult(emptyOutput(), {
      images: [image("old.png")],
      infotexts: ["older"],
      seeds: [7],
      elapsed: 1,
    });
    state = applyResult(state, RESULT);
    return state;
  }

  it("reads the batch by default", () => {
    const state = withHistory();
    expect(viewedSource(state)).toBe("batch");
    expect(viewedList(state)).toHaveLength(2);
    expect(viewedImage(state)?.name).toBe("a.png");
    expect(viewedInfotext(state)).toBe("first");
    expect(viewedSeed(state)).toBe(11);
  });

  it("follows the batch selection", () => {
    const state = { ...withHistory(), selected: 1 };
    expect(viewedIndex(state)).toBe(1);
    expect(viewedInfotext(state)).toBe("second");
    expect(viewedSeed(state)).toBe(12);
  });

  it("reads the history image without touching the batch", () => {
    // the latest batch is at the front of history, so the earlier single is last
    const state = { ...withHistory(), view: "history" as const, historySelected: 2 };
    expect(viewedSource(state)).toBe("history");
    expect(viewedList(state).map((one) => one.name)).toEqual(["a.png", "b.png", "old.png"]);
    expect(viewedImage(state)?.name).toBe("old.png");
    expect(viewedInfotext(state)).toBe("older");
    expect(viewedSeed(state)).toBe(7);
    // the batch is exactly what it was
    expect(state.images.map((one) => one.name)).toEqual(["a.png", "b.png"]);
    expect(state.selected).toBe(0);
  });

  it("falls back to the batch when the history is empty", () => {
    const state = {
      ...emptyOutput(),
      images: RESULT.images,
      infotexts: RESULT.infotexts,
      seeds: RESULT.seeds,
      view: "history" as const,
    };
    expect(viewedSource(state)).toBe("batch");
    expect(viewedImage(state)?.name).toBe("a.png");
  });

  it("clamps a history selection past the end", () => {
    const state = { ...withHistory(), view: "history" as const, historySelected: 9 };
    expect(viewedIndex(state)).toBe(2);
  });

  it("has nothing to show on an empty tab", () => {
    expect(viewedImage(emptyOutput())).toBeUndefined();
    expect(viewedInfotext(emptyOutput())).toBe("");
    expect(viewedSeed(emptyOutput())).toBeNull();
  });

  it("falls back to the tab's last seed for a batch image that has none", () => {
    const state = { ...emptyOutput(), images: [image("a.png")], lastSeed: 5 };
    expect(viewedSeed(state)).toBe(5);
  });

  it("moves the selection of whichever source is on show", () => {
    const state = withHistory();
    expect(viewedSelectionPatch(state, 1)).toEqual({ selected: 1 });
    expect(viewedSelectionPatch({ ...state, view: "history" }, 0)).toEqual({
      historySelected: 0,
    });
  });
});
