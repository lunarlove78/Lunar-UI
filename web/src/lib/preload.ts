/**
 * Fetch and decode the pictures either side of the one on show.
 *
 * Stepping with the arrow keys used to start every download at the moment the
 * key went down, so each step waited on the network and then on the decode.
 * Asking for the neighbours as soon as a picture is shown means the next step
 * is usually already in memory. Only a handful are held, newest last, so a
 * long walk through big files does not pile up decoded pictures.
 */

const HOLD = 4;
const held = new Map<string, HTMLImageElement>();

export function preload(urls: (string | null | undefined)[]): void {
  for (const url of urls) {
    if (!url) continue;
    const have = held.get(url);
    if (have) {
      // seen again: move it to the newest end
      held.delete(url);
      held.set(url, have);
      continue;
    }
    const image = new Image();
    image.decoding = "async";
    image.src = url;
    image.decode?.().catch(() => {
      /* a neighbour that fails is only a step that will not be instant */
    });
    held.set(url, image);
    while (held.size > HOLD) {
      const oldest = held.keys().next().value;
      if (oldest === undefined) break;
      held.delete(oldest);
    }
  }
}

/** The entries either side of `index`, those that exist. */
export function neighbours<T>(list: readonly T[], index: number): T[] {
  const out: T[] = [];
  if (index + 1 < list.length) out.push(list[index + 1]);
  if (index - 1 >= 0) out.push(list[index - 1]);
  return out;
}
