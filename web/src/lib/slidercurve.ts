/**
 * An easing for slider tracks that want finer control near the two ends: the
 * value moves less per pixel at the min and at the max, and faster through the
 * middle. The mapping is a blend of the straight line and a smoothstep, so the
 * ends keep a floor of slope (the whole range stays reachable and the thumb
 * never sticks) and the curve is strictly increasing, hence invertible.
 */

/** How much of the smoothstep is mixed in: 0 is a plain line, 1 is smoothstep. */
export const EASE_AMOUNT = 0.8;

/** Track position 0..1 to value fraction 0..1. */
export function easeEnds(t: number): number {
  const x = Math.min(1, Math.max(0, Number.isNaN(t) ? 0 : t));
  const smooth = x * x * (3 - 2 * x);
  return x + EASE_AMOUNT * (smooth - x);
}

/** The inverse of `easeEnds`: value fraction 0..1 back to track position 0..1. */
export function easeEndsInverse(v: number): number {
  const target = Math.min(1, Math.max(0, Number.isNaN(v) ? 0 : v));
  let low = 0;
  let high = 1;
  for (let i = 0; i < 40; i += 1) {
    const mid = (low + high) / 2;
    if (easeEnds(mid) < target) low = mid;
    else high = mid;
  }
  return (low + high) / 2;
}

/** Decimal places a step carries, so a snapped value prints without float dust. */
function places(step: number): number {
  const text = String(step);
  const dot = text.indexOf(".");
  return dot < 0 ? 0 : text.length - dot - 1;
}

/** The value a track position stands for, snapped to `step` and kept in range. */
export function valueAt(position: number, min: number, max: number, step: number): number {
  const raw = min + easeEnds(position) * (max - min);
  const snapped = step > 0 ? min + Math.round((raw - min) / step) * step : raw;
  const fixed = Number(Math.min(max, Math.max(min, snapped)).toFixed(places(step)));
  return fixed === 0 ? 0 : fixed;
}

/** The track position 0..1 a value sits at. */
export function positionOf(value: number, min: number, max: number): number {
  if (max <= min) return 0;
  return easeEndsInverse((Math.min(max, Math.max(min, value)) - min) / (max - min));
}

// ---------------------------------------------------------------------------
// probability tracks
// ---------------------------------------------------------------------------
/*
 * A threshold over sigmoid scores wants a different curve. A tagger's scores
 * bunch up near 0 and near 1, so on a straight 0..1 track most of the travel
 * crosses empty space and the tag count jumps at the ends. Spacing the track
 * evenly in logit (log-odds) instead hands most of the travel to the two ends,
 * where the scores are. The value stored is still the plain probability.
 */

/** Closest a probability track gets to 0 and 1 before it snaps to the end. */
export const LOGIT_EDGE = 0.001;

function logit(p: number): number {
  return Math.log(p / (1 - p));
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

/** The logit span a min..max probability track covers, ends pulled in from 0 and 1. */
function logitSpan(min: number, max: number): [number, number] {
  const low = Math.min(1 - LOGIT_EDGE, Math.max(LOGIT_EDGE, min));
  const high = Math.min(1 - LOGIT_EDGE, Math.max(LOGIT_EDGE, max));
  return [logit(low), logit(high)];
}

/**
 * The probability a track position stands for, on logit spacing. Position 0
 * is exactly `min` and 1 exactly `max`; in between the value is snapped to
 * `step` and kept in range.
 */
export function logitValueAt(position: number, min: number, max: number, step: number): number {
  const t = Math.min(1, Math.max(0, Number.isNaN(position) ? 0 : position));
  if (t <= 0) return min;
  if (t >= 1) return max;
  const [low, high] = logitSpan(min, max);
  const raw = sigmoid(low + t * (high - low));
  const snapped = step > 0 ? min + Math.round((raw - min) / step) * step : raw;
  const fixed = Number(Math.min(max, Math.max(min, snapped)).toFixed(places(step)));
  return fixed === 0 ? 0 : fixed;
}

/** The track position 0..1 a probability sits at, on logit spacing. */
export function logitPositionOf(value: number, min: number, max: number): number {
  if (max <= min) return 0;
  const v = Math.min(max, Math.max(min, Number.isNaN(value) ? min : value));
  if (v <= min) return 0;
  if (v >= max) return 1;
  const [low, high] = logitSpan(min, max);
  if (high <= low) return 0;
  const clamped = Math.min(1 - LOGIT_EDGE, Math.max(LOGIT_EDGE, v));
  return Math.min(1, Math.max(0, (logit(clamped) - low) / (high - low)));
}
