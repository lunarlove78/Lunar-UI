/**
 * Find in prompt: where the query falls in the text, and how those hits sit
 * over the chunk tints.
 *
 * The prompt box already paints a backdrop layer that is a character-for-
 * character copy of the text with the ink taken out, so the chunk tints can
 * sit under the real glyphs. A search highlight is the same trick on the same
 * layer, which means the two have to be cut into ONE list of pieces: a hit
 * that starts halfway through a chunk has to split that chunk's span, or the
 * text would reflow against the textarea above it and nothing would line up.
 *
 * Kept pure, and away from the component, because that cutting is the part
 * that is easy to get wrong by one character.
 */

import type { ChunkPiece } from "./promptchunks";

/** Half-open character range of one hit: `text.slice(start, end)`. */
export interface Match {
  start: number;
  end: number;
}

/**
 * Every case-insensitive occurrence of `query` in `text`, left to right and
 * non-overlapping. The query is literal: a prompt is full of parentheses and
 * brackets, and typing one must not be read as a pattern.
 */
export function findMatches(text: string, query: string): Match[] {
  if (!text || !query) return [];
  const haystack = text.toLowerCase();
  const needle = query.toLowerCase();
  const out: Match[] = [];
  let from = 0;
  for (;;) {
    const at = haystack.indexOf(needle, from);
    if (at < 0) break;
    out.push({ start: at, end: at + needle.length });
    from = at + needle.length;
  }
  return out;
}

/** Which match Enter lands on next, wrapping at both ends. */
export function stepMatch(current: number, total: number, delta: number): number {
  if (total <= 0) return 0;
  return (((current + delta) % total) + total) % total;
}

/** One span for the backdrop: the chunk it belongs to, and whether it is a hit. */
export interface FindSegment {
  text: string;
  /** The chunk index for the tint, or -1 for "not covered". */
  chunk: number;
  hit: boolean;
  /** The one hit Enter is sitting on, which reads stronger than the rest. */
  current: boolean;
}

/**
 * Cut `text` into the spans the backdrop draws, at every chunk boundary AND
 * every match boundary at once.
 *
 * `pieces` is what `chunkPieces` returned, which is empty whenever there are no
 * marks to draw; with no matches either there is nothing for the layer to say,
 * so the result is empty too and the box paints exactly as it did before the
 * search existed.
 */
export function findSegments(
  text: string,
  pieces: readonly ChunkPiece[],
  matches: readonly Match[],
  current = -1,
): FindSegment[] {
  if (!text) return [];
  if (!pieces.length && !matches.length) return [];

  // Where each chunk piece falls, so a cut can be told which chunk it is in.
  // No pieces means no tints: the whole text is one uncovered run.
  const spans: { start: number; end: number; chunk: number }[] = [];
  let at = 0;
  for (const piece of pieces) {
    spans.push({ start: at, end: at + piece.text.length, chunk: piece.chunk });
    at += piece.text.length;
  }

  const cuts = new Set<number>([0, text.length]);
  for (const span of spans) {
    if (span.end > 0 && span.end < text.length) cuts.add(span.end);
  }
  for (const match of matches) {
    if (match.start > 0 && match.start < text.length) cuts.add(match.start);
    if (match.end > 0 && match.end < text.length) cuts.add(match.end);
  }
  const edges = [...cuts].sort((a, b) => a - b);

  const hot = current >= 0 && current < matches.length ? matches[current] : null;
  const out: FindSegment[] = [];
  for (let index = 0; index + 1 < edges.length; index += 1) {
    const start = edges[index];
    const end = edges[index + 1];
    if (end <= start) continue;
    const span = spans.find((one) => start >= one.start && start < one.end);
    const match = matches.find((one) => start >= one.start && start < one.end);
    out.push({
      text: text.slice(start, end),
      chunk: span ? span.chunk : -1,
      hit: match !== undefined,
      current: hot !== null && start >= hot.start && start < hot.end,
    });
  }
  return out;
}
