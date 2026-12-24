/**
 * What one notch of the wheel does to a number box.
 *
 * Kept pure and away from the DOM because the fiddly parts are arithmetic,
 * not events: a step of 0.1 added to 0.2 is 0.30000000000000004 unless it is
 * rounded back to the precision the step implies, and a box with a floor of
 * -1 (the random seed) must sit on -1 rather than walk past it.
 */

/**
 * How long after the page last moved a merely hovered box keeps its hands off
 * the wheel. Long enough to cover the tail of one flick of a trackpad, short
 * enough that a box you stopped on answers the next notch.
 */
export const WHEEL_QUIET_MS = 400;

export interface WheelMoment {
  /** The box has focus, so the wheel was aimed at it and not at the page. */
  focused: boolean;
  now: number;
  /** When the page last scrolled, or null while it never has. */
  lastPageScroll: number | null;
}

/**
 * Whether one notch of the wheel belongs to the box under the pointer.
 *
 * Hovering is enough -- that is the whole point of the gesture -- except in
 * the moment just after the page itself moved: scrolling down a long form
 * drags the pointer across every box on the way, and each one eating a notch
 * and changing a number is how a form loses your settings without being
 * touched. A focused box is never in doubt.
 */
export function shouldWheelStep(
  moment: WheelMoment,
  windowMs: number = WHEEL_QUIET_MS,
): boolean {
  if (moment.focused) return true;
  if (moment.lastPageScroll === null) return true;
  return moment.now - moment.lastPageScroll >= windowMs;
}

export interface StepBounds {
  min?: number;
  max?: number;
  /** Missing or nonsense means 1, the same thing the browser assumes. */
  step?: number;
}

/** How many decimals a number is written with, capped where floats stop being honest. */
export function decimalsOf(value: number): number {
  if (!Number.isFinite(value)) return 0;
  const text = String(Math.abs(value));
  const exponent = text.indexOf("e");
  if (exponent >= 0) {
    // 1e-7 and friends: the exponent is the precision.
    const power = Number(text.slice(exponent + 1));
    const digits = (text.slice(0, exponent).split(".")[1] ?? "").length;
    return Math.min(8, Math.max(0, digits - power));
  }
  return Math.min(8, (text.split(".")[1] ?? "").length);
}

/**
 * The value one notch away. `direction` is +1 for a wheel pushed up.
 *
 * The result is rounded to whichever of the step and the current value is
 * written more precisely, so stepping never invents digits and never loses
 * the ones that were already there, and it is clamped to the box's own
 * bounds rather than to anything this helper decides.
 */
export function stepValue(value: number, direction: number, bounds: StepBounds = {}): number {
  const step = Number.isFinite(bounds.step) && bounds.step ? Math.abs(bounds.step as number) : 1;
  const base = Number.isFinite(value) ? value : (bounds.min ?? 0);
  const places = Math.max(decimalsOf(step), decimalsOf(base));
  const factor = 10 ** places;

  let next = Math.round((base + (direction >= 0 ? step : -step)) * factor) / factor;
  if (bounds.min !== undefined && next < bounds.min) next = bounds.min;
  if (bounds.max !== undefined && next > bounds.max) next = bounds.max;
  return next;
}
