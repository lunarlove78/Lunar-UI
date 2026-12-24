/** Saved sets contain drafts only; loading always gives every row a new identity. */
import { get, post } from "./api";
import type { BatchDraft } from "./validation";

export type SavedBatchRow = Omit<BatchDraft, "id">;
export interface SavedBatchSet { name: string; rows: SavedBatchRow[]; saved_at: string }
type SetsResponse = { sets: SavedBatchSet[] };

export function batchRows(drafts: readonly BatchDraft[]): SavedBatchRow[] {
  return drafts.map(({ prompt, weight, seedCount, keepSeeds, seeds }) =>
    ({ prompt, weight, seedCount, keepSeeds, seeds: [...seeds] }));
}

export function batchDrafts(rows: readonly SavedBatchRow[], id: () => string = () => crypto.randomUUID()): BatchDraft[] {
  return rows.map((row) => ({ ...row, seeds: [...row.seeds], id: id() }));
}

export const loadSavedBatches = () => get<SetsResponse>("/saved-batches");
export const saveBatches = (name: string, drafts: readonly BatchDraft[]) =>
  post<SetsResponse>("/saved-batches", { name, rows: batchRows(drafts) });
export const deleteSavedBatches = (name: string) => post<SetsResponse>("/saved-batches/delete", { name });
