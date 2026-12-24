/**
 * Telling a typed digit from a spinner step.
 *
 * A number box keeps what is typed as a draft until it blurs, so clearing it
 * to retype does not snap the value back mid-keystroke. The spinner arrows and
 * the up/down keys are not typing: each click is already a whole step, and a
 * draft that nothing commits means the arrows appear to do nothing at all.
 *
 * The browser says which is which. A keystroke arrives as an `InputEvent` with
 * an `inputType` ("insertText", "deleteContentBackward"); a spinner step
 * arrives as a plain `input` event with none.
 */
export function commitsImmediately(event: unknown): boolean {
  const kind = (event as { inputType?: unknown } | null | undefined)?.inputType;
  return typeof kind !== "string" || kind === "";
}
