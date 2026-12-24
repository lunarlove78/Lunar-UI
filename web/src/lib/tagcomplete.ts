/**
 * Tag completion, the pure half: what the caret is sitting on, and what text
 * an accepted row would put there. No DOM and no fetching, so the awkward
 * parts (weights, faces like ^_^, brackets, replacements) are unit tested.
 */

import type { TextEdit } from "./prompt";

/** What a tag row from the server looks like once it reaches the popup. */
export interface TagItem {
  name: string;
  category: number | string;
  count: number;
  alias?: string;
  source: "user" | "tag" | "extra" | "dict" | "chant";
  replacement?: string;
  description?: string;
}

export interface TagSettings {
  replaceUnderscores: boolean;
  underscoreExclusions: string;
  escapeParentheses: boolean;
  appendComma: boolean;
  appendSpace: boolean;
}

export const DEFAULT_TAG_SETTINGS: TagSettings = {
  replaceUnderscores: true,
  underscoreExclusions: "",
  escapeParentheses: true,
  appendComma: true,
  appendSpace: true,
};

/**
 * What ends a tag. The comma and the newline are the real separators; the
 * brackets and the pipe are A1111's own syntax, and a completion must never
 * reach across one of those into the word before it.
 */
const STOPS = ",\n()[]{}|<>";

/** A weight tail: the `:1.2` in `(blue eyes:1.2)`. */
const WEIGHT = /:\s*[-+]?[0-9]*\.?[0-9]*$/;

export interface Token {
  /** the text to search for, trimmed and without its weight */
  text: string;
  /** the span the completion replaces */
  start: number;
  end: number;
}

/**
 * The token the caret is in, or null when there is nothing to complete.
 *
 * The span is trimmed, so accepting a row never eats the space after the comma
 * that precedes it, and it stops before a `:` weight so `(blue:1.2)` completes
 * the word and leaves the number alone. A caret past that colon is typing a
 * number, not a tag, so it gets nothing.
 */
export function tokenAt(text: string, caret: number): Token | null {
  const at = Math.max(0, Math.min(caret, text.length));

  let start = at;
  while (start > 0 && !STOPS.includes(text[start - 1])) start -= 1;
  let end = at;
  while (end < text.length && !STOPS.includes(text[end])) end += 1;

  // A colon before the caret means the caret is in the weight, not the tag.
  const before = text.slice(start, at);
  if (before.includes(":")) return null;

  let span = text.slice(start, end);
  const weight = WEIGHT.exec(span);
  if (weight) {
    end = start + weight.index;
    span = text.slice(start, end);
  } else {
    const colon = span.indexOf(":");
    if (colon >= 0) {
      end = start + colon;
      span = text.slice(start, end);
    }
  }

  // pull the edges in off the whitespace either side of the word
  while (start < end && /\s/.test(text[start])) start += 1;
  while (end > start && /\s/.test(text[end - 1])) end -= 1;

  const word = text.slice(start, end);
  if (!word.trim()) return null;
  return { text: word, start, end };
}

/** The faces and operators whose underscores are part of the tag. */
export function exclusions(setting: string): Set<string> {
  return new Set(
    (setting || "")
      .split(",")
      .map((entry) => entry.trim().toLowerCase())
      .filter(Boolean),
  );
}

/** `blue_eyes` -> `blue eyes`, but `^_^` is left exactly as it is. */
export function spaceUnderscores(name: string, settings: TagSettings): string {
  if (!settings.replaceUnderscores) return name;
  if (exclusions(settings.underscoreExclusions).has(name.toLowerCase())) return name;
  return name.replace(/_/g, " ");
}

/** A tag's own brackets are not emphasis, so they go in escaped. */
export function escapeBrackets(name: string, settings: TagSettings): string {
  if (!settings.escapeParentheses) return name;
  return name.replace(/([()])/g, "\\$1");
}

/** What follows an accepted tag: ", " by default, either half optional. */
export function separator(settings: TagSettings): string {
  return `${settings.appendComma ? "," : ""}${settings.appendSpace ? " " : ""}`;
}

/**
 * The text an accepted row writes.
 *
 * A replacement goes in verbatim: the user wrote the right-hand side, and it
 * already says what it means. A dictionary word is prose, so it gets a space
 * and neither a comma nor any tag handling. Everything else is a tag.
 */
export function insertionFor(item: TagItem, settings: TagSettings): string {
  if (item.replacement) return item.replacement + separator(settings);
  if (item.source === "dict") {
    return settings.appendSpace ? `${item.name} ` : item.name;
  }
  return escapeBrackets(spaceUnderscores(item.name, settings), settings) + separator(settings);
}

/**
 * Accept *item* over the token at *caret*. The caret lands after what was
 * written, which is after the separator, ready for the next tag.
 */
export function applyCompletion(
  text: string,
  caret: number,
  item: TagItem,
  settings: TagSettings,
): TextEdit | null {
  const token = tokenAt(text, caret);
  if (token === null) return null;
  const written = insertionFor(item, settings);
  const next = text.slice(0, token.start) + written + text.slice(token.end);
  const at = token.start + written.length;
  return { text: next, start: at, end: at };
}

/** A tag as it is compared: case, underscores vs spaces and escaped brackets ignored. */
function normalizeTag(text: string): string {
  return text
    .replace(/\\([()])/g, "$1")
    .replace(/_/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

/** True when the typed word already is one of the rows, so there is nothing to complete. */
export function isCompleteWord(word: string, items: TagItem[]): boolean {
  const typed = normalizeTag(word);
  if (!typed) return false;
  return items.some((item) => normalizeTag(item.name) === typed);
}

/** 1762765 -> "1.8M", 34210 -> "34k". Counts are read, not added up. */
export function shortCount(count: number): string {
  if (!count || count < 0) return "";
  if (count >= 1_000_000) {
    const millions = count / 1_000_000;
    return `${millions >= 10 ? Math.round(millions) : millions.toFixed(1)}M`;
  }
  if (count >= 1000) return `${Math.round(count / 1000)}k`;
  return String(count);
}

/**
 * How long the matched head of a row is, so the popup can lift exactly that
 * much of it. Aliases match on the alias, names on the name.
 */
export function matchedLength(item: TagItem, query: string): number {
  const wanted = query.trim().toLowerCase();
  const subject = (item.alias ?? item.name).toLowerCase();
  for (const candidate of [wanted, wanted.replace(/ /g, "_")]) {
    if (candidate && subject.startsWith(candidate)) return candidate.length;
  }
  return 0;
}
