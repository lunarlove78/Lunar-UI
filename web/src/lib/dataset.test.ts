import { describe, expect, it } from "vitest";
import {
  baseName,
  buildEdit,
  countTags,
  datasetThumbUrl,
  dedupeTags,
  editConfirmation,
  editIsEmpty,
  editSummary,
  EMPTY_BULK,
  filterItems,
  listTags,
  parsePairs,
  splitTags,
  withText,
  type BulkEditResult,
  type DatasetItem,
} from "./dataset";

const items: DatasetItem[] = [
  { rel: "a.png", text: "red hat, 1girl", mtime: 5 },
  { rel: "sub/b.png", text: "blue hat", mtime: 5 },
  { rel: "c.png", text: null, mtime: 5 },
];

const result = (part: Partial<BulkEditResult>): BulkEditResult => ({
  ok: true,
  dry_run: true,
  images: 3,
  files: 2,
  missing: 0,
  changed: 1,
  samples: [],
  ...part,
});

describe("dataset", () => {
  it("escapes the folder and the file in a thumbnail address", () => {
    expect(datasetThumbUrl("C:\\my set", "sub/a b.png", 12.5)).toBe(
      "/api/tagger/dataset/thumb?dir=C%3A%5Cmy%20set&rel=sub%2Fa%20b.png&v=12.5",
    );
  });

  it("names a file without its folders", () => {
    expect(baseName("sub/deep/b.png")).toBe("b.png");
    expect(baseName("a.png")).toBe("a.png");
  });

  it("splits a tag file on commas and drops blanks", () => {
    expect(splitTags(" a , ,b,\n")).toEqual(["a", "b"]);
    expect(splitTags(null)).toEqual([]);
  });

  it("filters by tagged state", () => {
    expect(filterItems(items, "", "tagged").map((item) => item.rel)).toEqual([
      "a.png",
      "sub/b.png",
    ]);
    expect(filterItems(items, "", "untagged").map((item) => item.rel)).toEqual(["c.png"]);
  });

  it("needs every word of the query, in the name or the tags", () => {
    expect(filterItems(items, "hat RED", "all").map((item) => item.rel)).toEqual(["a.png"]);
    expect(filterItems(items, "sub", "all").map((item) => item.rel)).toEqual(["sub/b.png"]);
    expect(filterItems(items, "  ", "all")).toHaveLength(3);
  });

  it("reads replace pairs, with and without an arrow", () => {
    expect(parsePairs("hat => cap, scarf\n => x")).toEqual([
      { find: "hat", replace: "cap" },
      { find: "scarf", replace: "" },
    ]);
  });

  it("builds the edit the server expects", () => {
    const edit = buildEdit({ ...EMPTY_BULK, remove: "a, b\nc", prepend: "zz", inside: true });
    expect(edit.remove).toEqual(["a", "b", "c"]);
    expect(edit.prepend).toEqual(["zz"]);
    expect(edit.inside).toBe(true);
    expect(editIsEmpty(edit)).toBe(false);
    expect(editIsEmpty(buildEdit(EMPTY_BULK))).toBe(true);
  });

  it("counts dedupe alone as an edit", () => {
    const edit = buildEdit({ ...EMPTY_BULK, dedupe: true });
    expect(edit.dedupe).toBe(true);
    expect(editIsEmpty(edit)).toBe(false);
  });

  it("drops repeated tags, keeping the first spelling and place", () => {
    const out = dedupeTags(["Long_Hair", "solo", " long hair", "SOLO", "long  hair", "hat"]);
    expect(out.tags).toEqual(["Long_Hair", "solo", "long  hair", "hat"]);
    expect(out.removed).toBe(2);
    expect(dedupeTags([])).toEqual({ tags: [], removed: 0 });
    expect(dedupeTags(["a", "b"]).removed).toBe(0);
  });

  it("words the report for a dry run and for an applied edit", () => {
    expect(editSummary(result({}))).toBe("Would change 1 of 2 files.");
    expect(editSummary(result({ dry_run: false, files: 1, missing: 2 }))).toBe(
      "Changed 1 of 1 file. 2 images have no .txt and are left alone.",
    );
    expect(editSummary(result({ missing: 1 }))).toContain("1 image has no .txt");
  });

  it("asks before writing, naming the count and the place", () => {
    expect(editConfirmation(result({ changed: 4 }), "D:\\set")).toBe(
      "Rewrite 4 files in D:\\set? This cannot be undone.",
    );
  });

  it("replaces one file's text in the list", () => {
    const next = withText(items, "c.png", "new");
    expect(next[2]).toEqual({ rel: "c.png", text: "new", mtime: 5 });
    expect(next[0]).toBe(items[0]);
  });
});

describe("the dataset's tags", () => {
  const tags = countTags([
    { rel: "a.png", text: "long_hair, 1girl, hat", mtime: 5 },
    { rel: "b.png", text: "long hair, 1girl,", mtime: 5 },
    { rel: "c.png", text: "Long Hair, long hair, zebra", mtime: 5 },
    { rel: "d.png", text: null, mtime: 5 },
  ]);
  const names = (query: string, sort: Parameters<typeof listTags>[2]) =>
    listTags(tags, query, sort).map((item) => item.tag);

  it("counts each tag once across spellings, under the commonest one", () => {
    expect(tags).toEqual([
      { key: "long hair", tag: "long hair", count: 4 },
      { key: "1girl", tag: "1girl", count: 2 },
      { key: "hat", tag: "hat", count: 1 },
      { key: "zebra", tag: "zebra", count: 1 },
    ]);
  });

  it("sorts by count, then name", () => {
    expect(names("", "most")).toEqual(["long hair", "1girl", "hat", "zebra"]);
    expect(names("", "least")).toEqual(["hat", "zebra", "1girl", "long hair"]);
    expect(names("", "az")).toEqual(["1girl", "hat", "long hair", "zebra"]);
    expect(names("", "za")).toEqual(["zebra", "long hair", "hat", "1girl"]);
  });

  it("searches whatever the spelling", () => {
    expect(names("LONG_h", "most")).toEqual(["long hair"]);
    expect(names("nothing", "most")).toEqual([]);
  });
});
