/**
 * How big the prompt boxes draw their text.
 *
 * One size for every box on every tab: the two boxes are one piece of writing
 * and the chunk backdrop has to match the textarea glyph for glyph, so the
 * number is applied as a single custom property both of them read. This module
 * is only the range, kept apart from the component so the clamp that stops a
 * stale saved value from making a box unreadable can be pinned down.
 */

/** The size the CSS ships with; anything unreadable falls back to it. */
export const PROMPT_FONT_DEFAULT = 15;
export const PROMPT_FONT_MIN = 11;
export const PROMPT_FONT_MAX = 24;
export const PROMPT_FONT_STEP = 1;

/** The key the size is remembered under. */
export const PROMPT_FONT_KEY = "prompt-font";

/**
 * A size that is safe to write: whole pixels inside the range. A hand-edited
 * localStorage entry, or a value from a build with a different range, reads as
 * the default rather than as a box nobody can type in.
 */
export function clampPromptFont(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return PROMPT_FONT_DEFAULT;
  return Math.min(PROMPT_FONT_MAX, Math.max(PROMPT_FONT_MIN, Math.round(value)));
}
