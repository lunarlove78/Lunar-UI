/** Disk row IDs last until the next save; negative IDs belong to new drafts. */
export interface FileRow {
  id: number;
  name: string;
  category: number;
  count: number;
  aliases: string[];
}

export interface FileStamp { mtime: number; size: number }
export interface FilePage extends FileStamp {
  file: string;
  total: number;
  matched: number;
  offset: number;
  rows: FileRow[];
}
export interface FileConflict { kind: "tag" | "alias"; name: string; detail: string }
export interface FileChanges {
  edit: FileRow[];
  add: Omit<FileRow, "id">[];
  delete: number[];
}
export interface PendingRow { row: FileRow; deleted: boolean }
export type Pending = Record<number, PendingRow>;

export const CATEGORIES = [
  { id: "0", label: "general" }, { id: "1", label: "artist" },
  { id: "3", label: "copyright" }, { id: "4", label: "character" },
  { id: "5", label: "meta" },
];

/** The named categories, plus the row's own number when the file uses another one. */
export function categoryOptions(category: number): { id: string; label: string }[] {
  const id = String(category);
  return CATEGORIES.some((item) => item.id === id) ? CATEGORIES : [...CATEGORIES, { id, label: id }];
}

export function parseAliases(text: string): string[] {
  return text.split(",").map((part) => part.trim()).filter(Boolean);
}

export function formatAliases(aliases: string[]): string { return aliases.join(", "); }

export function editPending(pending: Pending, row: FileRow): Pending {
  return { ...pending, [row.id]: { row, deleted: pending[row.id]?.deleted ?? false } };
}

export function toggleDeleted(pending: Pending, row: FileRow): Pending {
  const held = pending[row.id];
  return { ...pending, [row.id]: { row: held?.row ?? row, deleted: !held?.deleted } };
}

export function pendingCount(pending: Pending): number {
  return Object.values(pending).filter(({ row, deleted }) => row.id >= 0 || !deleted).length;
}

/** New drafts stay at the top, fetched rows take their locally edited values. */
export function mergeRows(rows: FileRow[], pending: Pending): PendingRow[] {
  const added = Object.values(pending).filter(({ row }) => row.id < 0)
    .sort((a, b) => a.row.id - b.row.id);
  return [...added, ...rows.map((row) => pending[row.id] ?? { row, deleted: false })];
}

export function fileChanges(pending: Pending): FileChanges {
  const changes: FileChanges = { edit: [], add: [], delete: [] };
  for (const { row, deleted } of Object.values(pending)) {
    if (row.id < 0) {
      if (!deleted) {
        const { id: _id, ...data } = row;
        changes.add.push(data);
      }
    } else if (deleted) changes.delete.push(row.id);
    else changes.edit.push(row);
  }
  return changes;
}
