/**
 * Where the token chunks fall in the prompt box.
 *
 * The server hands back `[start, end]` character offsets that partition the
 * prompt, one pair per 75-token chunk. The count is debounced, so the offsets
 * on hand are often a keystroke or two behind the text under them: everything
 * here clamps to the text it is given, so a stale answer paints a little short
 * rather than dropping characters or throwing.
 */

/** One run of text, and the chunk it belongs to (-1: not covered, no tint). */
export interface ChunkPiece {
  text: string;
  chunk: number;
}

export type ChunkOffsets = readonly (readonly [number, number])[];

/**
 * Split `text` into the pieces the chunk marks cover, in order, with the
 * uncovered tail (a stale answer, or none at all) carried as an untinted
 * piece so the backdrop still holds every character the textarea does.
 *
 * Returns nothing at all when there is nothing to mark: one chunk needs no
 * boundary drawn, and no offsets means the server did not send any.
 */
export function chunkPieces(text: string, offsets?: ChunkOffsets | null): ChunkPiece[] {
  if (!text || !offsets || offsets.length < 2) return [];

  const pieces: ChunkPiece[] = [];
  let cursor = 0;
  for (let index = 0; index < offsets.length && cursor < text.length; index += 1) {
    const pair = offsets[index];
    if (!pair) continue;
    const start = Math.max(cursor, Math.min(pair[0] | 0, text.length));
    const end = Math.max(start, Math.min(pair[1] | 0, text.length));
    if (start > cursor) pieces.push({ text: text.slice(cursor, start), chunk: -1 });
    if (end > start) pieces.push({ text: text.slice(start, end), chunk: index });
    cursor = end;
  }
  if (cursor < text.length) pieces.push({ text: text.slice(cursor), chunk: -1 });
  return pieces;
}
