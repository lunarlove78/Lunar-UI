import { describe, expect, it } from "vitest";
import {
  CATEGORIES, editPending, fileChanges, formatAliases, mergeRows, parseAliases,
  pendingCount, toggleDeleted, type FileRow, type Pending,
} from "./tagfile";

const row: FileRow = { id: 3, name: "blue_eyes", category: 4, count: 12, aliases: ["be", "azure"] };

describe("tag file drafts", () => {
  it("keeps changes across pages and merges only fetched rows plus additions", () => {
    const edited = { ...row, name: "green_eyes" };
    const added = { ...row, id: -1, name: "" };
    const pending = editPending(editPending({}, edited), added);
    expect(mergeRows([], pending)).toEqual([{ row: added, deleted: false }]);
    expect(mergeRows([row], pending)).toEqual([
      { row: added, deleted: false }, { row: edited, deleted: false },
    ]);
    expect(pendingCount(pending)).toBe(2);
    expect(row.name).toBe("blue_eyes");
  });

  it("keeps edits when deletion is undone and sends each row once", () => {
    const edited = { ...row, count: 20 };
    let pending = editPending({}, edited);
    pending = toggleDeleted(pending, row);
    expect(fileChanges(pending)).toEqual({ edit: [], add: [], delete: [3] });
    expect(pendingCount(pending)).toBe(1);
    pending = toggleDeleted(pending, row);
    expect(fileChanges(pending)).toEqual({ edit: [edited], add: [], delete: [] });
  });

  it("omits deleted additions, restores them, and strips temporary IDs from saves", () => {
    const added = { ...row, id: -1 };
    let pending: Pending = editPending({}, added);
    pending = toggleDeleted(pending, added);
    expect(pendingCount(pending)).toBe(0);
    expect(fileChanges(pending)).toEqual({ edit: [], add: [], delete: [] });
    expect(mergeRows([], pending)[0].deleted).toBe(true);
    pending = toggleDeleted(pending, added);
    expect(fileChanges(pending).add).toEqual([{ name: row.name, category: 4, count: 12, aliases: row.aliases }]);
  });

  it("puts the newest empty draft first without mutating the previous set", () => {
    const before = editPending({}, { ...row, id: -1 });
    const after = editPending(before, { ...row, id: -2 });
    expect(mergeRows([row], after).map((entry) => entry.row.id)).toEqual([-2, -1, 3]);
    expect(Object.keys(before)).toHaveLength(1);
  });
});

describe("tag file fields", () => {
  it("parses comma separated aliases, trimming whitespace and empty entries", () => {
    expect(parseAliases(' first, ,second "quoted", ')).toEqual(["first", 'second "quoted"']);
    expect(parseAliases(formatAliases(row.aliases))).toEqual(row.aliases);
    expect(parseAliases("")).toEqual([]);
  });

  it("offers exactly the supported named categories", () => {
    expect(CATEGORIES.map((category) => [Number(category.id), category.label])).toEqual([
      [0, "general"], [1, "artist"], [3, "copyright"], [4, "character"], [5, "meta"],
    ]);
  });
});
