/**
 * A wildcard card's own seed, minus the DOM: what the Seed box beside each
 * card accepts. Blank (or -1, the usual "random" seed) means the card draws
 * from each image's seed; a whole number from 0 up means the card draws the
 * same words on every image. The server holds to the same rule
 * (lunar/server/wildcards.py, clean_seed).
 */

/** The largest seed: what a browser number holds exactly. */
export const MAX_CARD_SEED = Number.MAX_SAFE_INTEGER;

/**
 * The seed typed into a card's box: `null` for random, a whole number, or
 * `undefined` when the text is not a usable seed (the box then goes back).
 */
export function parseCardSeed(text: string): number | null | undefined {
  const clean = text.trim();
  if (!clean || clean === "-1") return null;
  if (!/^\d+$/.test(clean)) return undefined;
  const value = Number(clean);
  return Number.isSafeInteger(value) && value <= MAX_CARD_SEED ? value : undefined;
}

/** What the box shows for a card: its seed, or nothing when it is random. */
export function cardSeedText(seed: number | null | undefined): string {
  return seed === null || seed === undefined ? "" : String(seed);
}
