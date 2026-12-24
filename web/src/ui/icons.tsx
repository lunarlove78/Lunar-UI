/**
 * Lunar's own icons. Not a pack: a set drawn to one house rule so the marks
 * belong to this interface and could not be dropped into another product.
 *
 * The rule, applied to every glyph:
 *   1. 16x16 grid, live area 3 -> 13, so every mark has the same optical mass.
 *   2. Stroke 1.5, round caps and joins, no fills except the deliberate ones.
 *   3. THE CHAMFER. Every enclosing form (sheet, folder, die, tag, bin) has
 *      its top-right corner cut at 45 degrees, the same cut the Generate
 *      button, the output panel and the network cards wear. Every arrowhead
 *      and tick is drawn at that same 45 degrees, so the angle recurs even in
 *      the glyphs that enclose nothing.
 *
 * Icons render bare: no tile, no chip, no circle behind them.
 */

import type { JSX } from "preact";

interface Props extends JSX.SVGAttributes<SVGSVGElement> {
  size?: number;
}

function Glyph({ size = 16, children, ...rest }: Props) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      stroke-width="1.5"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
      focusable="false"
      {...rest}
    >
      {children}
    </svg>
  );
}

/** Re-scan the model folders. The arc breaks at the chamfered corner. */
export const Refresh = (p: Props) => (
  <Glyph {...p}>
    <path d="M12.9 6.6A5.2 5.2 0 1 1 11 3.5" />
    <path d="M13.2 2.6v3.4H9.8" />
  </Glyph>
);

/** Turn a picture clockwise: the sheet, and the quarter turn over it. */
export const Rotate = (p: Props) => (
  <Glyph {...p}>
    <path d="M3 7h4.6L9.4 8.8V13H3z" />
    <path d="M6.6 3.6h2.8l2.4 2.4v2.2" />
    <path d="M10 6.8 11.8 8.6 13.6 6.8" />
  </Glyph>
);

/** Swap width and height. Two runs, two 45-degree heads. */
export const Swap = (p: Props) => (
  <Glyph {...p}>
    <path d="M2.8 5.6h9.6" />
    <path d="M10.2 3.4 12.4 5.6 10.2 7.8" />
    <path d="M13.2 10.4H3.6" />
    <path d="M5.8 8.2 3.6 10.4 5.8 12.6" />
  </Glyph>
);

/**
 * Pick a width and a height from a list.
 *
 * Two frames, one portrait and one landscape, overlapping at the middle: the
 * mark is the choice itself, the two shapes a base size comes in. Both wear
 * the chamfer, because both enclose.
 */
export const Frames = (p: Props) => (
  <Glyph {...p}>
    <path d="M2.8 4.8h6.2l1.6 1.6v6.8H2.8z" />
    <path d="M6 4.8V2.9h5.6l1.6 1.6v6h-2.4" />
  </Glyph>
);

/** Randomise the seed. A chamfered die. */
export const Dice = (p: Props) => (
  <Glyph {...p}>
    <path d="M3.2 3.2h7.4l2.2 2.2v7.4H3.2z" />
    <circle cx="6.2" cy="6.4" r="0.85" fill="currentColor" stroke="none" />
    <circle cx="9.9" cy="10.1" r="0.85" fill="currentColor" stroke="none" />
  </Glyph>
);

/** Reuse the last seed. A loop that turns back on itself. */
export const Recycle = (p: Props) => (
  <Glyph {...p}>
    <path d="M4.3 6.6A4.6 4.6 0 0 1 12.6 8" />
    <path d="M11.7 9.4A4.6 4.6 0 0 1 3.4 8" />
    <path d="M2.2 5.6h2.6v2.6" />
    <path d="M13.8 10.4h-2.6V7.8" />
  </Glyph>
);

/**
 * Drop an image here to read its parameters.
 *
 * Not a cloud and not a tray: a chamfered sheet opened at the top so the frame
 * is only three sides, with the image inside it drawn as the one
 * horizon-and-sun figure the set does not use anywhere else. The break in the
 * frame is where the file goes in, so the mark says "an image, arriving"
 * without needing an arrow.
 */
export const DropImage = (p: Props) => (
  <Glyph {...p}>
    <path d="M6.6 2.9H3.1v10.2h9.6V5.3L10.3 2.9" />
    <path d="M4.9 11 7.3 8.2l1.7 1.7 1.3-1.2 1.2 1.1" />
    <circle cx="6.1" cy="6" r="0.9" />
  </Glyph>
);

/**
 * Put a section's settings back to their defaults.
 *
 * Not another arc: Refresh and Recycle already own the circle, and a third
 * ring at 16px would be a coin toss between them. This draws what a settings
 * row actually IS -- a control on a track -- with its knob heading back to the
 * end stop, the arrowhead at the house 45 degrees and the knob wearing the
 * chamfer. It says "the controls go back", and it could not be mistaken for
 * "reload".
 */
export const Revert = (p: Props) => (
  <Glyph {...p}>
    <path d="M3.2 4.6v6.8" />
    <path d="M3.2 8h9.6" />
    <path d="M7.6 6.6 6.2 8l1.4 1.4" />
    <path d="M9.8 6.6h2l0.8 0.8v2H9.8z" />
  </Glyph>
);

/** Open the outputs folder. The flap is the chamfer. */
export const Folder = (p: Props) => (
  <Glyph {...p}>
    <path d="M2.4 12.7V4.2h4l1.7 1.9h5.5v6.6z" />
    <path d="M13.6 6.1 11.9 4.2" />
  </Glyph>
);

/**
 * Keep this image. It drops onto a shelf whose right end wears the chamfer,
 * so the mark says "put it away here" without borrowing a floppy disk.
 */
export const Save = (p: Props) => (
  <Glyph {...p}>
    <path d="M8 2.8v6.2" />
    <path d="M5.5 6.5 8 9 10.5 6.5" />
    <path d="M3.2 11.5h8.2l1.4 1.4" />
  </Glyph>
);

/** Copy the infotext. Two chamfered sheets. */
export const Copy = (p: Props) => (
  <Glyph {...p}>
    <path d="M5.6 5.6h4.3l2.5 2.5v5.2H5.6z" />
    <path d="M10.4 3.3H3.5v7.1" />
  </Glyph>
);

/**
 * Put every option this axis has into its value box.
 *
 * A chamfered box already holding the list: two rules inside it, the second
 * short, so the mark says "the whole list, in here" without an arrow. It
 * could not be read as Copy, whose two sheets are both empty.
 */
export const Fill = (p: Props) => (
  <Glyph {...p}>
    <path d="M3.2 3.2h6.5l3.1 3.1v6.5H3.2z" />
    <path d="M5.8 7.4h4.4" />
    <path d="M5.8 10h2.6" />
  </Glyph>
);

/** Disclosure. The chevron is the chamfer stood on end. */
export const Caret = (p: Props) => (
  <Glyph {...p}>
    <path d="M6.2 3.6 10.6 8l-4.4 4.4" />
  </Glyph>
);

/** Filter the file list. The handle runs at the house angle. */
export const Search = (p: Props) => (
  <Glyph {...p}>
    <circle cx="7.1" cy="7.1" r="3.9" />
    <path d="M9.9 9.9 13.4 13.4" />
  </Glyph>
);

/**
 * Draw the prompt smaller, and draw it larger.
 *
 * The same letter twice, at the two sizes the pair moves between, with the sign
 * beside it saying which way: the mark is the change itself rather than a
 * magnifier, which Search already owns. The A is left open at the apex so it
 * still reads as a letter at 16px instead of filling in.
 */
export const TextSmaller = (p: Props) => (
  <Glyph {...p}>
    <path d="M2.8 11.8 5.4 5.6 8 11.8" />
    <path d="M3.8 9.8h3.2" />
    <path d="M10.2 8.6h3.2" />
  </Glyph>
);

export const TextLarger = (p: Props) => (
  <Glyph {...p}>
    <path d="M2.6 12 5.6 4.2 8.6 12" />
    <path d="M3.7 9.7h3.8" />
    <path d="M10.2 8.6h3.2" />
    <path d="M11.8 7v3.2" />
  </Glyph>
);

/**
 * Tint the token chunks. Two stacked bars, the upper one filled: alternate runs
 * of the same surface with every second one lit, which is what the marks in the
 * box actually are. The bar that encloses the tint wears the chamfer.
 */
export const Chunks = (p: Props) => (
  <Glyph {...p}>
    <path
      d="M2.8 3.6h7.2l2.2 2.2v1.6H2.8z"
      fill="currentColor"
      stroke="none"
      opacity="0.45"
    />
    <path d="M2.8 3.6h7.2l2.2 2.2v1.6H2.8z" />
    <path d="M2.8 9.6h9.4v3H2.8z" />
  </Glyph>
);

/** Tag autocomplete. A chamfered tag with the eyelet the set's tags all wear. */
export const TagComplete = (p: Props) => (
  <Glyph {...p}>
    <path d="M2.8 3.2h6.6l3.4 3.4v6.2H2.8z" />
    <circle cx="5.6" cy="6" r="0.85" />
    <path d="M5.4 10.4h4.8" />
  </Glyph>
);

/** Apply. A tick made of two chamfer-angle strokes. */
export const Check = (p: Props) => (
  <Glyph {...p}>
    <path d="M3.4 8.2 6.5 11.3 12.6 5.2" />
  </Glyph>
);

/** Halt the worker. A filled chamfered block: the one solid mark in the set. */
export const Halt = (p: Props) => (
  <Glyph {...p}>
    <path
      d="M4 4h6.1l1.9 1.9V12H4z"
      fill="currentColor"
      stroke="currentColor"
      stroke-width="1.2"
    />
  </Glyph>
);

/** Close. Two strokes at the chamfer's 45 degrees, crossing in the live area. */
export const Cross = (p: Props) => (
  <Glyph {...p}>
    <path d="M4 4 12 12" />
    <path d="M12 4 4 12" />
  </Glyph>
);

/** Add one. The cross turned square to the grid, so it never reads as Close. */
export const Plus = (p: Props) => (
  <Glyph {...p}>
    <path d="M8 3.4v9.2" />
    <path d="M3.4 8h9.2" />
  </Glyph>
);

/**
 * Saved prompts. Three lines of text, the first folding down at the house 45
 * degrees where a sheet's corner would be: writing kept, without the sheet.
 */
export const Lines = (p: Props) => (
  <Glyph {...p}>
    <path d="M3 4.2h7.4l2.2 2.2" />
    <path d="M3 8.6h9.6" />
    <path d="M3 12.4h6" />
  </Glyph>
);

/**
 * Settings. Not a cog, which every product owns: two tracks with a knob on
 * each, set at different places, and the knobs wear the chamfer.
 */
export const Tune = (p: Props) => (
  <Glyph {...p}>
    <path d="M2.8 5h1.6" />
    <path d="M7.8 5h5.4" />
    <path d="M4.4 3.4h2.6l0.8 0.8v2.4H4.4z" />
    <path d="M2.8 11h5.4" />
    <path d="M11.6 11h1.6" />
    <path d="M8.2 9.4h2.6l0.8 0.8v2.4H8.2z" />
  </Glyph>
);

/**
 * Clear temp images. A bin whose body wears the chamfer at its top right,
 * under a lid with its handle: the one enclosing form the set had not drawn.
 */
export const Bin = (p: Props) => (
  <Glyph {...p}>
    <path d="M2.8 4.6h10.4" />
    <path d="M6.4 4.6V3h3.2v1.6" />
    <path d="M4.2 6.6v6.4h7.6V8.4l-1.8-1.8z" />
    <path d="M6.8 8.8v2.4" />
    <path d="M9.2 8.8v2.4" />
  </Glyph>
);

/**
 * The brand mark. The chamfer alone, drawn at 20px: one cut square with the
 * cut corner carried as a separate stroke, so the silhouette that signs every
 * panel signs the wordmark too.
 */
export function Mark({ size = 19 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M2.5 2.5h10.6l4.4 4.4v10.6H2.5z" stroke="currentColor" stroke-width="1.6" />
      <path d="M13.1 2.5v4.4h4.4" stroke="currentColor" stroke-width="1.6" opacity="0.42" />
    </svg>
  );
}
