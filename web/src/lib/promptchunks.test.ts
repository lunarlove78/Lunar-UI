import { describe, expect, it } from "vitest";

import { chunkPieces } from "./promptchunks";

describe("chunkPieces", () => {
  it("marks nothing when there is no boundary to draw", () => {
    expect(chunkPieces("a cat", [[0, 5]])).toEqual([]);
    expect(chunkPieces("a cat", [])).toEqual([]);
    expect(chunkPieces("a cat", null)).toEqual([]);
    expect(chunkPieces("a cat")).toEqual([]);
    expect(chunkPieces("", [[0, 5], [5, 9]])).toEqual([]);
  });

  it("splits the text where the chunks do", () => {
    const text = "a cat BREAK a dog";
    expect(
      chunkPieces(text, [
        [0, 11],
        [11, 17],
      ]),
    ).toEqual([
      { text: "a cat BREAK", chunk: 0 },
      { text: " a dog", chunk: 1 },
    ]);
  });

  it("keeps the tail a stale answer does not reach", () => {
    // the offsets were counted for "a cat BREAK a" and two letters landed since
    expect(
      chunkPieces("a cat BREAK a dog", [
        [0, 11],
        [11, 13],
      ]),
    ).toEqual([
      { text: "a cat BREAK", chunk: 0 },
      { text: " a", chunk: 1 },
      { text: " dog", chunk: -1 },
    ]);
  });

  it("clamps offsets past the end of shorter text", () => {
    // the offsets were counted before the text was cut down
    expect(
      chunkPieces("a cat", [
        [0, 11],
        [11, 17],
      ]),
    ).toEqual([{ text: "a cat", chunk: 0 }]);
  });

  it("covers every character exactly once, in order", () => {
    const text = "one two BREAK three BREAK four";
    const pieces = chunkPieces(text, [
      [0, 13],
      [13, 25],
      [25, 30],
    ]);
    expect(pieces.map((piece) => piece.text).join("")).toBe(text);
    expect(pieces.map((piece) => piece.chunk)).toEqual([0, 1, 2]);
  });

  it("never walks backwards on overlapping or reversed offsets", () => {
    const pieces = chunkPieces("a cat sits", [
      [0, 5],
      [2, 4],
      [5, 10],
    ]);
    expect(pieces.map((piece) => piece.text).join("")).toBe("a cat sits");
    expect(pieces).toEqual([
      { text: "a cat", chunk: 0 },
      { text: " sits", chunk: 2 },
    ]);
  });

  it("fills a gap the offsets leave with an untinted piece", () => {
    expect(
      chunkPieces("a cat sits", [
        [0, 5],
        [6, 10],
      ]),
    ).toEqual([
      { text: "a cat", chunk: 0 },
      { text: " ", chunk: -1 },
      { text: "sits", chunk: 1 },
    ]);
  });
});
