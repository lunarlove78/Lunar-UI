/**
 * The model picker's logic, with no DOM in it.
 *
 * The picker is the checkpoint dropdown with two things a native `<select>`
 * cannot do: a favourites section you curate from inside the list, and a quiet
 * base-type mark down the right-hand side. Everything here is the arithmetic
 * of that -- which rows exist in what order, which of them the arrow keys can
 * land on, and what mark a model wears. `ui/modelpicker.tsx` draws it.
 */

import { signal } from "@preact/signals";
import { load, save } from "./persist";
import type { ModelOption } from "./modelref";

/** The localStorage key, unchanged from the build that introduced it. */
export const FAVOURITES_KEY = "model-favorites";

function readFavourites(): string[] {
  const saved = load<string[]>(FAVOURITES_KEY, []);
  if (!Array.isArray(saved)) return [];
  return saved.filter((ref): ref is string => typeof ref === "string" && ref !== "");
}

/**
 * Model refs the user starred, in the order they starred them. One signal for
 * the whole app: the picker is in the top bar, but nothing stops a second one
 * elsewhere reading the same list.
 */
export const favourites = signal<string[]>(readFavourites());

export function isFavourite(ref: string): boolean {
  return favourites.value.includes(ref);
}

/** Star or unstar one model, and remember it for next time. */
export function toggleFavourite(ref: string): void {
  if (!ref) return;
  const current = favourites.value;
  const next = current.includes(ref)
    ? current.filter((other) => other !== ref)
    : [...current, ref];
  favourites.value = next;
  save(FAVOURITES_KEY, next);
}

// ---------------------------------------------------------------------------
// the rows
// ---------------------------------------------------------------------------
export interface PickerRow {
  /** a section heading is not selectable; a model row is */
  kind: "heading" | "model";
  label: string;
  /** the model this row picks, on a model row only */
  option?: ModelOption;
}

export const FAVOURITES_HEADING = "Favourites";
export const ALL_HEADING = "All models";

/**
 * The list as drawn: the starred models first under their own heading, then
 * everything else. A favourite appears once, in its own section and not again
 * below, so the list never shows the same model twice. Both sections keep the
 * order the catalogue gave them, which is the order the old dropdown had.
 *
 * A ref that is starred but no longer listed is simply not drawn -- a model
 * deleted off disk must not leave a row that picks nothing.
 */
export function pickerRows(options: ModelOption[], favs: string[]): PickerRow[] {
  const starred = new Set(favs);
  const liked = options.filter((option) => starred.has(option.id));
  const rest = options.filter((option) => !starred.has(option.id));

  const rows: PickerRow[] = [];
  if (liked.length) {
    rows.push({ kind: "heading", label: FAVOURITES_HEADING });
    for (const option of liked) rows.push({ kind: "model", label: option.label, option });
    // With nothing left over the second heading would label an empty section.
    if (rest.length) rows.push({ kind: "heading", label: ALL_HEADING });
  }
  for (const option of rest) rows.push({ kind: "model", label: option.label, option });
  return rows;
}

// ---------------------------------------------------------------------------
// the type mark
// ---------------------------------------------------------------------------
/** What each base type the server recognises is called in the list. */
export const TYPE_MARKS: Record<string, string> = {
  sdxl: "XL",
  "sdxl-vpred": "XL-V",
  anima: "Anima",
};

/** The mark for one model ref, or "" when the server did not recognise it. */
export function typeMark(arch: Record<string, string> | undefined, ref: string): string {
  const found = arch?.[ref];
  return (found && TYPE_MARKS[found]) || "";
}

// ---------------------------------------------------------------------------
// the arrow keys
// ---------------------------------------------------------------------------
/**
 * Where an arrow key lands: the next row in *delta*'s direction that is a
 * model rather than a heading, wrapping at both ends. `from` may be -1, which
 * is "nothing active yet", so the first press lands on the first model.
 */
export function nextActive(rows: PickerRow[], from: number, delta: number): number {
  if (!rows.length) return -1;
  let index = from;
  for (let step = 0; step < rows.length + 1; step += 1) {
    index += delta;
    if (index < 0) index = rows.length - 1;
    else if (index >= rows.length) index = 0;
    if (rows[index].kind === "model") return index;
  }
  return -1;
}

/** The row holding *ref*, or -1. For opening with the current model active. */
export function rowOf(rows: PickerRow[], ref: string): number {
  return rows.findIndex((row) => row.option?.id === ref);
}
