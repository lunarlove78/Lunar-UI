import { describe, expect, it } from "vitest";
import {
  adjustWeight,
  appendToken,
  formatWeight,
  loraMatcher,
  loraToken,
  moveChunk,
  promptTags,
  removeToken,
  tidy,
  toggleToken,
  wordMatcher,
} from "./prompt";

describe("formatWeight", () => {
  it("keeps one decimal on whole numbers", () => {
    expect(formatWeight(2)).toBe("2.0");
    expect(formatWeight(1.15)).toBe("1.15");
    expect(formatWeight(0.9000000001)).toBe("0.9");
  });
});

describe("adjustWeight", () => {
  it("wraps a bare word under the caret", () => {
    const text = "a photo of a cat, detailed";
    const caret = text.indexOf("cat") + 1;
    const edit = adjustWeight(text, caret, caret, 1)!;
    expect(edit.text).toBe("a photo of a (cat:1.1), detailed");
    // the inner word, not the whole group: the next press has to land inside
    expect(edit.text.slice(edit.start, edit.end)).toBe("cat");
  });

  it("wraps an explicit selection, trimming the edges but keeping the gap", () => {
    const text = "a photo of a cat";
    // selection is "photo of a " -- the trailing space is not part of the
    // weighted phrase, but it must survive outside the parens.
    const edit = adjustWeight(text, 2, 13, -1)!;
    expect(edit.text).toBe("a (photo of a:0.9) cat");
  });

  it("steps an existing paren weight by 0.1", () => {
    const text = "(cat:1.1), dog";
    const edit = adjustWeight(text, 3, 3, 1)!;
    expect(edit.text).toBe("(cat:1.2), dog");
  });

  it("treats a bare paren group as 1.1", () => {
    const edit = adjustWeight("(cat), dog", 3, 3, 1)!;
    expect(edit.text).toBe("(cat:1.2), dog");
  });

  it("steps a lora weight by 0.05", () => {
    const text = "cat <lora:my-style:0.8> dog";
    const caret = text.indexOf("my-style") + 2;
    expect(adjustWeight(text, caret, caret, 1)!.text).toBe("cat <lora:my-style:0.85> dog");
    expect(adjustWeight(text, caret, caret, -1)!.text).toBe("cat <lora:my-style:0.75> dog");
  });

  it("handles nested parens from the innermost group out", () => {
    const text = "((cat:1.2) sitting:1.3)";
    const caret = text.indexOf("cat") + 1;
    expect(adjustWeight(text, caret, caret, 1)!.text).toBe("((cat:1.3) sitting:1.3)");
  });

  it("clamps rather than running away", () => {
    expect(adjustWeight("(cat:10.0)", 3, 3, 1)!.text).toBe("(cat:10.0)");
  });

  it("steps again on a repeated press instead of wrapping itself", () => {
    // Ctrl+Up three times on "pony", each press starting from what the last
    // one handed back. The bug this pins: (((pony:1.1):1.1):0.9).
    let edit = adjustWeight("pony, detailed", 2, 2, 1)!;
    expect(edit.text).toBe("(pony:1.1), detailed");

    edit = adjustWeight(edit.text, edit.start, edit.end, 1)!;
    expect(edit.text).toBe("(pony:1.2), detailed");

    edit = adjustWeight(edit.text, edit.start, edit.end, 1)!;
    expect(edit.text).toBe("(pony:1.3), detailed");
    expect(edit.text.slice(edit.start, edit.end)).toBe("pony");
  });

  it("unwraps when a step down lands back on 1.0", () => {
    const edit = adjustWeight("(pony:1.1), detailed", 3, 3, -1)!;
    expect(edit.text).toBe("pony, detailed");
    expect(edit.text.slice(edit.start, edit.end)).toBe("pony");

    // and down again from the bare word weights it the other way
    expect(adjustWeight(edit.text, edit.start, edit.end, -1)!.text).toBe(
      "(pony:0.9), detailed",
    );
  });

  it("goes back down the way it came up", () => {
    let edit = adjustWeight("pony", 2, 2, 1)!;
    expect(edit.text).toBe("(pony:1.1)");
    edit = adjustWeight(edit.text, edit.start, edit.end, 1)!;
    expect(edit.text).toBe("(pony:1.2)");
    edit = adjustWeight(edit.text, edit.start, edit.end, -1)!;
    expect(edit.text).toBe("(pony:1.1)");
    edit = adjustWeight(edit.text, edit.start, edit.end, -1)!;
    expect(edit.text).toBe("pony");
  });

  it("takes a selection that spans a whole group as that group", () => {
    const text = "(pony:1.1), detailed";
    const edit = adjustWeight(text, 0, 10, 1)!;
    expect(edit.text).toBe("(pony:1.2), detailed");
  });

  it("steps a lora repeatedly, keeping the caret inside the token", () => {
    const text = "cat <lora:my-style:0.8> dog";
    const caret = text.indexOf("my-style") + 2;
    let edit = adjustWeight(text, caret, caret, 1)!;
    expect(edit.text).toBe("cat <lora:my-style:0.85> dog");

    edit = adjustWeight(edit.text, edit.start, edit.end, 1)!;
    expect(edit.text).toBe("cat <lora:my-style:0.9> dog");

    edit = adjustWeight(edit.text, edit.start, edit.end, -1)!;
    expect(edit.text).toBe("cat <lora:my-style:0.85> dog");
  });

  it("takes a selection that spans a whole lora token as that token", () => {
    const text = "cat <lora:my-style:0.8> dog";
    const edit = adjustWeight(text, 4, 23, 1)!;
    expect(edit.text).toBe("cat <lora:my-style:0.85> dog");
    // and the caret it hands back is inside the token, so the next press works
    expect(adjustWeight(edit.text, edit.start, edit.end, 1)!.text).toBe(
      "cat <lora:my-style:0.9> dog",
    );
  });

  it("returns null on empty space", () => {
    expect(adjustWeight("   ", 1, 1, 1)).toBeNull();
    expect(adjustWeight("cat", 1, 1, 0)).toBeNull();
  });
});

describe("moveChunk", () => {
  it("moves the chunk under the caret to the right", () => {
    const text = "one, two, three";
    const caret = text.indexOf("two") + 1;
    const edit = moveChunk(text, caret, 1)!;
    expect(edit.text).toBe("one, three, two");
    expect(edit.text.slice(edit.start - 1, edit.start + 2)).toBe("two");
  });

  it("moves it left", () => {
    const text = "one, two, three";
    const caret = text.indexOf("three") + 2;
    expect(moveChunk(text, caret, -1)!.text).toBe("one, three, two");
  });

  it("normalises spacing while it moves", () => {
    expect(moveChunk("one ,two,   three", 6, 1)!.text).toBe("one, three, two");
  });

  it("refuses to run off either end", () => {
    expect(moveChunk("one, two", 1, -1)).toBeNull();
    expect(moveChunk("one, two", 7, 1)).toBeNull();
    expect(moveChunk("only one chunk", 3, 1)).toBeNull();
  });
});

describe("tidy", () => {
  it("collapses the gap a removal leaves", () => {
    expect(tidy("a, , b")).toBe("a, b");
    expect(tidy(", a, b ,")).toBe("a, b");
    expect(tidy("a,   b")).toBe("a, b");
  });
});

describe("network tokens", () => {
  it("adds a lora token with its activation text", () => {
    const next = toggleToken("a cat", loraMatcher("my-style"), loraToken("my-style", 1), "mystyle");
    expect(next).toBe("a cat, <lora:my-style:1.0>, mystyle");
  });

  it("removes the same card whatever weight it now carries", () => {
    const text = "a cat, <lora:my-style:0.35>, mystyle";
    expect(toggleToken(text, loraMatcher("my-style"), loraToken("my-style", 1), "mystyle")).toBe(
      "a cat",
    );
  });

  it("does not confuse a lora whose name prefixes another", () => {
    const text = "<lora:style:1.0>, <lora:style-two:1.0>";
    expect(removeToken(text, loraMatcher("style"))).toBe("<lora:style-two:1.0>");
  });

  it("toggles an embedding as a bare word", () => {
    const matcher = () => wordMatcher("badhands");
    const on = toggleToken("blurry", matcher(), "badhands");
    expect(on).toBe("blurry, badhands");
    expect(toggleToken(on, matcher(), "badhands")).toBe("blurry");
  });

  it("will not match an embedding inside a longer word", () => {
    expect(toggleToken("badhandsy art", wordMatcher("badhands"), "badhands")).toBe(
      "badhandsy art, badhands",
    );
  });

  it("appends to an empty box without a leading comma", () => {
    expect(appendToken("", "<lora:a:1.0>")).toBe("<lora:a:1.0>");
    expect(appendToken("  ", "<lora:a:1.0>")).toBe("<lora:a:1.0>");
  });

  it("escapes regex metacharacters in a file name", () => {
    const text = "<lora:v1.5 (final):0.7>";
    expect(removeToken(text, loraMatcher("v1.5 (final)"))).toBe("");
  });
});

describe("promptTags", () => {
  it("reads the tags a plain prompt names", () => {
    expect(promptTags("1girl, blue eyes,  long hair ")).toEqual([
      "1girl",
      "blue eyes",
      "long hair",
    ]);
  });

  it("splits on newlines as well as commas", () => {
    expect(promptTags("a cat\nb dog, c")).toEqual(["a cat", "b dog", "c"]);
  });

  it("drops lora and other angle tokens, and BREAK", () => {
    expect(promptTags("1girl, <lora:style:0.8>, BREAK, <lyco:x>, smile")).toEqual([
      "1girl",
      "smile",
    ]);
  });

  it("unwraps weight and emphasis syntax", () => {
    expect(promptTags("(cat:1.2), (dog), ((bird)), [fish], {frog}")).toEqual([
      "cat",
      "dog",
      "bird",
      "fish",
      "frog",
    ]);
  });

  it("unescapes brackets that are part of the name", () => {
    expect(promptTags("(char \(series\):1.1)")).toEqual(["char (series)"]);
  });

  it("collapses inner whitespace", () => {
    expect(promptTags("blue   eyes,\tlong\n")).toEqual(["blue eyes", "long"]);
  });

  it("drops empties and stray numbers", () => {
    expect(promptTags(", ,, 1.2, 0, cat")).toEqual(["cat"]);
  });

  it("dedupes case-insensitively, keeping the first spelling", () => {
    expect(promptTags("Blue Eyes, blue eyes, BLUE EYES, smile")).toEqual([
      "Blue Eyes",
      "smile",
    ]);
  });

  it("has nothing to say about an empty box", () => {
    expect(promptTags("")).toEqual([]);
    expect(promptTags("   \n ")).toEqual([]);
  });
});
