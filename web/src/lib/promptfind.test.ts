import { describe, expect, it } from "vitest";
import { chunkPieces } from "./promptchunks";
import { findMatches, findSegments, stepMatch } from "./promptfind";

describe("findMatches", () => {
  it("finds every occurrence, ignoring case", () => {
    expect(findMatches("Cat, cat, CAT", "cat")).toEqual([
      { start: 0, end: 3 },
      { start: 5, end: 8 },
      { start: 10, end: 13 },
    ]);
  });

  it("does not overlap: the next search starts after the last hit", () => {
    expect(findMatches("aaaa", "aa")).toEqual([
      { start: 0, end: 2 },
      { start: 2, end: 4 },
    ]);
  });

  it("reads the query literally, not as a pattern", () => {
    expect(findMatches("(masterpiece:1.2)", "(master")).toEqual([{ start: 0, end: 7 }]);
    expect(findMatches("a.b", ".")).toEqual([{ start: 1, end: 2 }]);
    expect(findMatches("ab", ".")).toEqual([]);
  });

  it("has nothing to say about empty text or an empty query", () => {
    expect(findMatches("", "cat")).toEqual([]);
    expect(findMatches("cat", "")).toEqual([]);
  });
});

describe("stepMatch", () => {
  it("wraps forwards and backwards", () => {
    expect(stepMatch(0, 3, 1)).toBe(1);
    expect(stepMatch(2, 3, 1)).toBe(0);
    expect(stepMatch(0, 3, -1)).toBe(2);
  });

  it("stays at nothing when there is nothing to step through", () => {
    expect(stepMatch(0, 0, 1)).toBe(0);
  });
});

describe("findSegments", () => {
  it("paints nothing when there are neither chunks nor hits", () => {
    expect(findSegments("a cat", [], [], -1)).toEqual([]);
  });

  it("marks the hits when there are no chunk tints", () => {
    const out = findSegments("a cat sat", [], findMatches("a cat sat", "at"), 1);
    expect(out.map((one) => one.text).join("")).toBe("a cat sat");
    expect(out.filter((one) => one.hit).map((one) => one.text)).toEqual(["at", "at"]);
    expect(out.filter((one) => one.current).map((one) => one.text)).toEqual(["at"]);
    // the current one is the SECOND hit, so it is the later span
    expect(out.findIndex((one) => one.current)).toBe(out.length - 1);
    expect(out.every((one) => one.chunk === -1)).toBe(true);
  });

  it("keeps the chunk tints when nothing is searched for", () => {
    const text = "one two";
    const pieces = chunkPieces(text, [
      [0, 3],
      [3, 7],
    ]);
    expect(findSegments(text, pieces, [], -1)).toEqual([
      { text: "one", chunk: 0, hit: false, current: false },
      { text: " two", chunk: 1, hit: false, current: false },
    ]);
  });

  it("cuts a chunk where a hit crosses its boundary", () => {
    const text = "one two";
    const pieces = chunkPieces(text, [
      [0, 3],
      [3, 7],
    ]);
    // "e t" straddles the boundary at 3
    const out = findSegments(text, pieces, findMatches(text, "e t"), 0);
    expect(out).toEqual([
      { text: "on", chunk: 0, hit: false, current: false },
      { text: "e", chunk: 0, hit: true, current: true },
      { text: " t", chunk: 1, hit: true, current: true },
      { text: "wo", chunk: 1, hit: false, current: false },
    ]);
  });

  it("always reproduces the text exactly, so the backdrop still lines up", () => {
    const text = "a cat, a mat, a hat";
    const pieces = chunkPieces(text, [
      [0, 6],
      [6, 13],
      [13, 19],
    ]);
    const out = findSegments(text, pieces, findMatches(text, "a "), 2);
    expect(out.map((one) => one.text).join("")).toBe(text);
  });

  it("has nothing to paint over empty text", () => {
    expect(findSegments("", [], [{ start: 0, end: 1 }], 0)).toEqual([]);
  });
});
