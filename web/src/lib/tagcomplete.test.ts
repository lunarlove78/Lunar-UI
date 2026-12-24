import { describe, expect, it } from "vitest";
import {
  DEFAULT_TAG_SETTINGS,
  applyCompletion,
  escapeBrackets,
  insertionFor,
  isCompleteWord,
  matchedLength,
  shortCount,
  spaceUnderscores,
  tokenAt,
  type TagItem,
  type TagSettings,
} from "./tagcomplete";

const settings: TagSettings = {
  ...DEFAULT_TAG_SETTINGS,
  underscoreExclusions: "^_^, >_<, 0_0",
};

function tag(name: string, extra: Partial<TagItem> = {}): TagItem {
  return { name, category: 0, count: 10, source: "tag", ...extra };
}

describe("tokenAt", () => {
  it("takes the word the caret sits in", () => {
    expect(tokenAt("blue", 4)).toEqual({ text: "blue", start: 0, end: 4 });
  });

  it("stops at the comma and leaves the space after it alone", () => {
    const text = "1girl, blue e";
    expect(tokenAt(text, text.length)).toEqual({ text: "blue e", start: 7, end: 13 });
  });

  it("stops at every bracket kind and at the pipe", () => {
    for (const [text, word] of [
      ["(blue e", "blue e"],
      ["[blue e", "blue e"],
      ["{blue e", "blue e"],
      ["<blue e", "blue e"],
      ["a|blue e", "blue e"],
      ["a>blue e", "blue e"],
    ] as const) {
      expect(tokenAt(text, text.length)?.text).toBe(word);
    }
  });

  it("stops at a newline", () => {
    const text = "1girl\nblue";
    expect(tokenAt(text, text.length)).toEqual({ text: "blue", start: 6, end: 10 });
  });

  it("drops a weight tail from the span", () => {
    const text = "(blue eyes:1.2)";
    expect(tokenAt(text, 10)).toEqual({ text: "blue eyes", start: 1, end: 10 });
  });

  it("gives nothing when the caret is in the weight itself", () => {
    expect(tokenAt("(blue eyes:1.2)", 14)).toBeNull();
  });

  it("gives nothing for an empty token", () => {
    expect(tokenAt("1girl, ", 7)).toBeNull();
    expect(tokenAt("", 0)).toBeNull();
  });

  it("reads a caret in the middle of a word, not only at its end", () => {
    expect(tokenAt("blue_eyes", 4)).toEqual({ text: "blue_eyes", start: 0, end: 9 });
  });
});

describe("insertion text", () => {
  it("turns underscores into spaces", () => {
    expect(spaceUnderscores("blue_eyes", settings)).toBe("blue eyes");
  });

  it("leaves an excluded face alone", () => {
    expect(spaceUnderscores("^_^", settings)).toBe("^_^");
    expect(spaceUnderscores(">_<", settings)).toBe(">_<");
  });

  it("keeps underscores when the setting is off", () => {
    expect(spaceUnderscores("blue_eyes", { ...settings, replaceUnderscores: false })).toBe(
      "blue_eyes",
    );
  });

  it("escapes the brackets a tag carries", () => {
    expect(escapeBrackets("ex (series)", settings)).toBe("ex \\(series\\)");
    expect(escapeBrackets("ex (series)", { ...settings, escapeParentheses: false })).toBe(
      "ex (series)",
    );
  });

  it("appends the separator, and only the halves asked for", () => {
    expect(insertionFor(tag("blue_eyes"), settings)).toBe("blue eyes, ");
    expect(insertionFor(tag("blue_eyes"), { ...settings, appendSpace: false })).toBe(
      "blue eyes,",
    );
    expect(
      insertionFor(tag("blue_eyes"), { ...settings, appendComma: false, appendSpace: false }),
    ).toBe("blue eyes");
  });

  it("gives a dictionary word a space and nothing else", () => {
    const word = tag("that", { source: "dict" });
    expect(insertionFor(word, settings)).toBe("that ");
    // no underscore handling and no comma, even with both settings on
    expect(insertionFor(tag("a_word", { source: "dict" }), settings)).toBe("a_word ");
  });

  it("writes a replacement's right-hand side verbatim", () => {
    const row = tag("mq", { source: "user", replacement: "masterpiece, (best quality:1.2)" });
    expect(insertionFor(row, settings)).toBe("masterpiece, (best quality:1.2), ");
  });
});

describe("applyCompletion", () => {
  it("replaces the token and leaves the caret after the separator", () => {
    const edit = applyCompletion("1girl, blue e", 13, tag("blue_eyes"), settings);
    expect(edit).toEqual({ text: "1girl, blue eyes, ", start: 18, end: 18 });
  });

  it("keeps what follows the token", () => {
    const edit = applyCompletion("blue e, solo", 6, tag("blue_eyes"), settings);
    expect(edit?.text).toBe("blue eyes, , solo");
  });

  it("completes inside a weighted group without touching the weight", () => {
    const edit = applyCompletion("(blue e:1.2)", 7, tag("blue_eyes"), {
      ...settings,
      appendComma: false,
      appendSpace: false,
    });
    expect(edit?.text).toBe("(blue eyes:1.2)");
  });

  it("gives nothing when there is no token", () => {
    expect(applyCompletion("1girl, ", 7, tag("blue_eyes"), settings)).toBeNull();
  });
});

describe("row furniture", () => {
  it("shortens a count the way a reader would say it", () => {
    expect(shortCount(1_762_765)).toBe("1.8M");
    expect(shortCount(34_210)).toBe("34k");
    expect(shortCount(12_000_000)).toBe("12M");
    expect(shortCount(742)).toBe("742");
    expect(shortCount(0)).toBe("");
  });

  it("measures the matched head, for a name and for an alias", () => {
    expect(matchedLength(tag("blue_eyes"), "blue")).toBe(4);
    // the query is typed with spaces, the tag holds underscores
    expect(matchedLength(tag("blue_eyes"), "blue e")).toBe(6);
    expect(matchedLength(tag("1girl", { alias: "sole_female" }), "sole")).toBe(4);
    expect(matchedLength(tag("blue_eyes"), "zz")).toBe(0);
  });
});

describe("isCompleteWord", () => {
  it("matches a finished tag however it is spelled", () => {
    const rows = [tag("blue_eyes"), tag("blue_eyes_(color)")];
    expect(isCompleteWord("blue eyes", rows)).toBe(true);
    expect(isCompleteWord("Blue_Eyes", rows)).toBe(true);
    expect(isCompleteWord("  blue eyes ", rows)).toBe(true);
    expect(isCompleteWord("blue eyes \(color\)", rows)).toBe(true);
  });

  it("is false while the word is still a prefix", () => {
    expect(isCompleteWord("blue e", [tag("blue_eyes")])).toBe(false);
    expect(isCompleteWord("", [tag("blue_eyes")])).toBe(false);
    expect(isCompleteWord("blue eyes", [])).toBe(false);
  });
});
