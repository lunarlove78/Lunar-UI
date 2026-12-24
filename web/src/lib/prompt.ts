/**
 * Pure prompt-text surgery. No DOM, no signals: everything here takes a
 * string plus a caret and hands back a new string plus a new caret, so the
 * keyboard shortcuts and the extra-network cards can be unit tested without a
 * browser.
 */

export interface TextEdit {
  text: string;
  start: number;
  end: number;
}

const LORA_STEP = 0.05;
const PAREN_STEP = 0.1;
const WEIGHT_MIN = -10;
const WEIGHT_MAX = 10;

function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

function clampWeight(value: number): number {
  return Math.min(WEIGHT_MAX, Math.max(WEIGHT_MIN, round2(value)));
}

/** Format a weight the way A1111 writes it: 1.1, 0.95, 2 -> "2.0". */
export function formatWeight(value: number): string {
  const fixed = round2(value);
  return Number.isInteger(fixed) ? fixed.toFixed(1) : String(fixed);
}

/**
 * Find the innermost `<...>` (angle) or `(...)` (paren) span that contains
 * `caret`. Returns null when the caret sits in plain text.
 */
function enclosing(
  text: string,
  caret: number,
  open: string,
  close: string,
): { start: number; end: number } | null {
  let depth = 0;
  let start = -1;
  for (let i = caret - 1; i >= 0; i -= 1) {
    const ch = text[i];
    if (ch === close) depth += 1;
    else if (ch === open) {
      if (depth === 0) {
        start = i;
        break;
      }
      depth -= 1;
    }
  }
  if (start < 0) return null;

  depth = 0;
  for (let i = caret; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === open) depth += 1;
    else if (ch === close) {
      if (depth === 0) return { start, end: i + 1 };
      depth -= 1;
    }
  }
  return null;
}

/** Pull a span's edges in off any whitespace, so a weight never wraps a gap. */
function trimSpan(
  text: string,
  span: { start: number; end: number },
): { start: number; end: number } {
  let { start, end } = span;
  while (start < end && /\s/.test(text[start])) start += 1;
  while (end > start && /\s/.test(text[end - 1])) end -= 1;
  return { start, end };
}

/** Widen a bare caret to the single word it sits in. */
function wordAt(text: string, caret: number): { start: number; end: number } {
  const stops = ",()<>\n\t ";
  let start = caret;
  while (start > 0 && !stops.includes(text[start - 1])) start -= 1;
  let end = caret;
  while (end < text.length && !stops.includes(text[end])) end += 1;
  return trimSpan(text, { start, end });
}

/**
 * Where to look from.
 *
 * `enclosing` scans backwards from the caret, so a selection that sits ON a
 * group rather than inside it -- which is exactly what the previous edit left
 * behind -- never finds that group and wraps it a second time. When the
 * selection spans a whole `(...)` or `<...>` run, step one character inside it
 * so the run it spans is the run that gets edited.
 */
function probeCaret(text: string, selStart: number, selEnd: number): number {
  if (selEnd <= selStart) return selStart;
  const span = trimSpan(text, { start: selStart, end: selEnd });
  const open = text[span.start];
  if (open !== "(" && open !== "<") return selStart;
  const group = enclosing(text, span.start + 1, open, open === "(" ? ")" : ">");
  return group && group.start === span.start && group.end === span.end
    ? span.start + 1
    : selStart;
}

/**
 * Ctrl+Up / Ctrl+Down. `direction` is +1 or -1.
 *
 * Inside `<lora:name:0.8>` the weight moves by 0.05; inside `(word:1.1)` by
 * 0.1; on plain text the selection (or the word under the caret) is wrapped
 * in a fresh weighted group. Returns null when there is nothing to weight.
 *
 * What comes back selected is the INNER text, never the whole group, so a
 * second press lands back inside the same group and steps it again instead of
 * wrapping what it just wrote: (pony:1.1) -> (pony:1.2) -> (pony:1.3). A lora
 * token has no single inner word, so there the caret simply stays where the
 * user put it, clamped inside the token.
 */
export function adjustWeight(
  text: string,
  selStart: number,
  selEnd: number,
  direction: number,
): TextEdit | null {
  const step = Math.sign(direction);
  if (!step) return null;

  const caret = probeCaret(text, selStart, selEnd);

  const angle = enclosing(text, caret, "<", ">");
  if (angle) {
    const inner = text.slice(angle.start + 1, angle.end - 1);
    const parts = inner.split(":");
    if (parts.length >= 3) {
      const current = parseFloat(parts[2]);
      if (!Number.isNaN(current)) {
        parts[2] = formatWeight(clampWeight(current + step * LORA_STEP));
        const replaced = `<${parts.join(":")}>`;
        const low = angle.start + 1;
        const high = angle.start + replaced.length - 1;
        const hold = (at: number) => Math.min(high, Math.max(low, at));
        return {
          text: text.slice(0, angle.start) + replaced + text.slice(angle.end),
          start: hold(selStart),
          end: hold(Math.max(selStart, selEnd)),
        };
      }
    }
    return null;
  }

  const paren = enclosing(text, caret, "(", ")");
  if (paren) {
    const inner = text.slice(paren.start + 1, paren.end - 1);
    const colon = inner.lastIndexOf(":");
    const tail = colon >= 0 ? parseFloat(inner.slice(colon + 1)) : NaN;
    const weighted = colon >= 0 && !Number.isNaN(tail);
    const body = weighted ? inner.slice(0, colon) : inner;
    const weight = clampWeight((weighted ? tail : 1.1) + step * PAREN_STEP);
    // A1111: 1.0 IS the default, so stepping back onto it takes the group off
    // again rather than writing "(pony:1.0)".
    const bare = weight === 1;
    const replaced = bare ? body : `(${body}:${formatWeight(weight)})`;
    const inset = bare ? 0 : 1;
    return {
      text: text.slice(0, paren.start) + replaced + text.slice(paren.end),
      start: paren.start + inset,
      end: paren.start + inset + body.length,
    };
  }

  const span =
    selStart === selEnd
      ? wordAt(text, selStart)
      : trimSpan(text, { start: selStart, end: selEnd });
  const body = text.slice(span.start, span.end);
  if (!body.trim()) return null;
  const replaced = `(${body}:${formatWeight(clampWeight(1 + step * PAREN_STEP))})`;
  return {
    text: text.slice(0, span.start) + replaced + text.slice(span.end),
    start: span.start + 1,
    end: span.start + 1 + body.length,
  };
}

/**
 * Alt+Left / Alt+Right: move the comma-delimited chunk under the caret one
 * place along. The caret rides with the chunk it moved.
 */
export function moveChunk(text: string, caret: number, direction: number): TextEdit | null {
  const step = Math.sign(direction);
  if (!step) return null;

  const raw = text.split(",");
  if (raw.length < 2) return null;

  let index = 0;
  let consumed = 0;
  let offset = 0;
  for (let i = 0; i < raw.length; i += 1) {
    const end = consumed + raw[i].length;
    if (caret <= end) {
      index = i;
      offset = caret - consumed;
      break;
    }
    consumed = end + 1;
    index = i;
    offset = raw[i].length;
  }

  const target = index + step;
  if (target < 0 || target >= raw.length) return null;

  const chunks = raw.map((chunk) => chunk.trim());
  const moved = chunks[index];
  chunks[index] = chunks[target];
  chunks[target] = moved;

  const leading = raw[index].length - raw[index].trimStart().length;
  const inner = Math.max(0, Math.min(moved.length, offset - leading));

  let caretBase = 0;
  for (let i = 0; i < target; i += 1) caretBase += chunks[i].length + 2;

  return {
    text: chunks.join(", "),
    start: caretBase + inner,
    end: caretBase + inner,
  };
}

// ---------------------------------------------------------------------------
// the tags a prompt is made of
// ---------------------------------------------------------------------------

/**
 * Peel one comma-chunk down to the tag inside it.
 *
 * Weight and emphasis syntax is wrapping, not part of the name: `(tag:1.2)`,
 * `(tag)`, `((tag))`, `[tag]` and `{tag}` all name the same tag. The escapes
 * A1111 uses for literal brackets come back as the characters they stand for.
 */
function bareTag(chunk: string): string {
  let text = chunk.trim();
  // one layer at a time, so a doubly wrapped tag unwraps the whole way
  for (;;) {
    const open = text[0];
    const close = text[text.length - 1];
    const pairs: Record<string, string> = { "(": ")", "[": "]", "{": "}" };
    if (text.length < 2 || !(open in pairs) || close !== pairs[open]) break;
    const inner = text.slice(1, -1);
    // only a wrapper if it really encloses the whole chunk
    if (!balanced(inner, open, close)) break;
    text = inner.trim();
  }
  // `(tag:1.2)` leaves "tag:1.2" behind: the trailing weight is not a name
  const colon = text.lastIndexOf(":");
  if (colon > 0 && !Number.isNaN(parseFloat(text.slice(colon + 1)))) {
    text = text.slice(0, colon).trim();
  }
  return text
    .replace(/\\([()[\]{}])/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

/** Whether every bracket of this pair inside *text* closes before the end. */
function balanced(text: string, open: string, close: string): boolean {
  let depth = 0;
  for (const ch of text) {
    if (ch === open) depth += 1;
    else if (ch === close) {
      depth -= 1;
      if (depth < 0) return false;
    }
  }
  return depth === 0;
}

/**
 * Every tag a prompt names, in the order it names them.
 *
 * Commas and newlines both separate; lora and other `<...>` tokens are not
 * tags and neither is BREAK; a chunk that is only a number is a stray weight,
 * not a name. Duplicates are dropped case-insensitively, keeping the first
 * spelling, so "Blue Eyes, blue eyes" adds one tag.
 */
export function promptTags(text: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const chunk of text.split(/[,\n]/)) {
    // a `<...>` token carries its own commas, so drop it before splitting reads
    const stripped = chunk.replace(/<[^<>]*>?/g, "").replace(/^[^<>]*>/, "");
    const tag = bareTag(stripped);
    if (!tag || tag === "BREAK") continue;
    if (!Number.isNaN(Number(tag))) continue;
    const key = tag.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(tag);
  }
  return out;
}

// ---------------------------------------------------------------------------
// extra-network tokens
// ---------------------------------------------------------------------------

function escapeRe(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** `<lora:stem:0.8>` at any weight, so a card toggles off whatever it wrote. */
export function loraMatcher(stem: string): RegExp {
  return new RegExp(`<lora:${escapeRe(stem)}(?::[^>]*)?>`, "gi");
}

export function loraToken(stem: string, weight: number): string {
  return `<lora:${stem}:${formatWeight(weight)}>`;
}

/** A bare word (an embedding name) on its own, not inside a longer word. */
export function wordMatcher(word: string): RegExp {
  return new RegExp(`(?<![\\w-])${escapeRe(word)}(?![\\w-])`, "gi");
}

/** Collapse the empty slots a removal leaves behind. */
export function tidy(text: string): string {
  return text
    .replace(/[ \t]+/g, " ")
    .replace(/\s*,\s*(?=,)/g, "")
    .replace(/^[\s,]+/, "")
    .replace(/[\s,]+$/, "")
    .replace(/\s*,\s*/g, ", ")
    .trim();
}

export function hasToken(text: string, matcher: RegExp): boolean {
  matcher.lastIndex = 0;
  return matcher.test(text);
}

export function removeToken(text: string, matcher: RegExp): string {
  matcher.lastIndex = 0;
  return tidy(text.replace(matcher, ""));
}

export function appendToken(text: string, token: string): string {
  const base = tidy(text);
  return base ? `${base}, ${token}` : token;
}

/**
 * Click a network card: add its token, or take it back out if it is already
 * there. `extra` (activation text) rides along with the token so removing the
 * card removes what it added.
 */
export function toggleToken(
  text: string,
  matcher: RegExp,
  token: string,
  extra = "",
): string {
  if (hasToken(text, matcher)) {
    let next = removeToken(text, matcher);
    if (extra.trim()) next = removeToken(next, wordMatcher(extra.trim()));
    return next;
  }
  const withToken = appendToken(text, token);
  return extra.trim() ? appendToken(withToken, extra.trim()) : withToken;
}
