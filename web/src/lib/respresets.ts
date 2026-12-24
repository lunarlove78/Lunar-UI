/**
 * The width/height sizes worth one click.
 *
 * Sixteen pairs built from four sides -- 1024, 1152, 1280, 1536 -- in the three
 * shapes a diffusion model is actually trained on: the four squares, then every
 * pair of two different sides tall, then the same six wide. Everything here is
 * a multiple of eight and inside the same 64..4096 the Width slider allows, so
 * nothing this module hands over can put the form into a state the slider could
 * not.
 *
 * The list is a constant. There is nothing to store and nothing to sanitise.
 */

export interface Size {
  w: number;
  h: number;
}

/** One shape and its sizes, in the order they are shown. */
export interface SizeGroup {
  label: string;
  sizes: readonly Size[];
}

export const GROUPS: readonly SizeGroup[] = [
  {
    label: "Square",
    sizes: [
      { w: 1024, h: 1024 },
      { w: 1152, h: 1152 },
      { w: 1280, h: 1280 },
      { w: 1536, h: 1536 },
    ],
  },
  {
    label: "Portrait",
    sizes: [
      { w: 1024, h: 1152 },
      { w: 1024, h: 1280 },
      { w: 1024, h: 1536 },
      { w: 1152, h: 1280 },
      { w: 1152, h: 1536 },
      { w: 1280, h: 1536 },
    ],
  },
  {
    label: "Landscape",
    sizes: [
      { w: 1152, h: 1024 },
      { w: 1280, h: 1024 },
      { w: 1536, h: 1024 },
      { w: 1280, h: 1152 },
      { w: 1536, h: 1152 },
      { w: 1536, h: 1280 },
    ],
  },
];

/** The same limits the Width and Height sliders carry. */
export const MIN = 64;
export const MAX = 4096;
export const STEP = 8;

/** How a size reads in the list. */
export function sizeLabel(size: Size): string {
  return `${size.w}×${size.h}`;
}

export function sameSize(size: Size, width: number, height: number): boolean {
  return size.w === width && size.h === height;
}
