import { describe, expect, it } from "vitest";
import { cardSeedText, MAX_CARD_SEED, parseCardSeed } from "./wildcardseed";

describe("parseCardSeed", () => {
  it("reads blank and -1 as random", () => {
    expect(parseCardSeed("")).toBeNull();
    expect(parseCardSeed("   ")).toBeNull();
    expect(parseCardSeed("-1")).toBeNull();
  });

  it("reads a whole number, spaces trimmed", () => {
    expect(parseCardSeed("0")).toBe(0);
    expect(parseCardSeed(" 1234 ")).toBe(1234);
    expect(parseCardSeed(String(MAX_CARD_SEED))).toBe(MAX_CARD_SEED);
  });

  it("refuses anything else", () => {
    for (const text of ["1.5", "abc", "-2", "1e3", "12 34", "9007199254740992"]) {
      expect(parseCardSeed(text)).toBeUndefined();
    }
  });
});

describe("cardSeedText", () => {
  it("shows a seed and leaves a random card blank", () => {
    expect(cardSeedText(42)).toBe("42");
    expect(cardSeedText(0)).toBe("0");
    expect(cardSeedText(null)).toBe("");
    expect(cardSeedText(undefined)).toBe("");
  });
});
