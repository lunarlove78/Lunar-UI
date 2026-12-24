/** Luminance comparisons, independent of canvas and the current theme. */
export interface Pixels { width: number; height: number; data: ArrayLike<number> }
export interface HeatMap { width: number; height: number; data: Float32Array }
export type RGB = readonly [number, number, number];
export type Ramp = readonly RGB[];

// Heat map data colours are the allowed exception to the UI colour-token rule.
export const TURBO_RAMP: Ramp = [
  [32, 20, 85], [50, 35, 125], [61, 52, 161], [66, 69, 193],
  [67, 86, 218], [65, 103, 236], [58, 120, 248], [47, 137, 254],
  [36, 154, 250], [27, 171, 237], [23, 187, 219], [27, 202, 196],
  [39, 215, 171], [59, 226, 145], [84, 235, 119], [111, 242, 95],
  [139, 246, 75], [166, 246, 60], [191, 241, 52], [213, 232, 53],
  [231, 219, 57], [244, 202, 58], [252, 183, 54], [254, 161, 47],
  [251, 138, 38], [244, 113, 30], [234, 89, 22], [220, 66, 16],
  [203, 45, 12], [183, 28, 9], [160, 15, 7], [139, 7, 5], [122, 4, 3],
];

export function normalise(values: ArrayLike<number>): Float32Array {
  const sorted = Array.from(values).sort((a, b) => a - b);
  // A sparse difference can have a zero percentile; keep its changed pixels
  // visible by using the maximum only in that degenerate case.
  const scale = sorted[Math.max(0, Math.ceil(sorted.length * 0.99) - 1)] || sorted[sorted.length - 1] || 0;
  return Float32Array.from(values, (value) => scale > 0 ? Math.min(1, Math.max(0, value / scale)) : 0);
}

function luminance(image: Pixels, pixel: number): number {
  const at = pixel * 4;
  return image.data[at] * 0.2126 + image.data[at + 1] * 0.7152 + image.data[at + 2] * 0.0722;
}

function sameSize(images: readonly Pixels[]): Pixels {
  const first = images[0];
  if (!first || first.width < 1 || first.height < 1) throw new Error("No image pixels");
  if (images.some((image) => image.width !== first.width || image.height !== first.height || image.data.length !== image.width * image.height * 4)) {
    throw new Error("Images must have matching dimensions");
  }
  return first;
}

export function diffMap(a: Pixels, b: Pixels): HeatMap {
  const { width, height } = sameSize([a, b]);
  const data = Float32Array.from({ length: width * height }, (_, p) => Math.abs(luminance(a, p) - luminance(b, p)));
  return { width, height, data: normalise(data) };
}

export function spreadMap(rows: readonly (readonly Pixels[])[]): HeatMap {
  if (!rows.length || rows.some((row) => !row.length)) throw new Error("Every row needs images");
  const { width, height } = sameSize(rows.flat());
  const data = new Float32Array(width * height);
  for (let p = 0; p < data.length; p += 1) {
    for (const row of rows) {
      const mean = row.reduce((sum, image) => sum + luminance(image, p), 0) / row.length;
      const variance = row.reduce((sum, image) => sum + (luminance(image, p) - mean) ** 2, 0) / row.length;
      data[p] += Math.sqrt(variance) / rows.length;
    }
  }
  return { width, height, data: normalise(data) };
}

export function colourise(map: HeatMap, stops: Ramp): { width: number; height: number; data: Uint8ClampedArray } {
  if (!stops.length) throw new Error("At least one colour stop is required");
  const data = new Uint8ClampedArray(map.data.length * 4);
  map.data.forEach((value, p) => {
    const t = Math.min(1, Math.max(0, value)) * (stops.length - 1);
    const segment = Math.floor(t), next = Math.min(stops.length - 1, segment + 1);
    for (let c = 0; c < 3; c += 1) data[p * 4 + c] = stops[segment][c] + (stops[next][c] - stops[segment][c]) * (t - segment);
    data[p * 4 + 3] = 255;
  });
  return { width: map.width, height: map.height, data };
}

/** Load at a common size, bounded before any pixel comparison is made. */
export async function imagePixels(src: string, size?: { width: number; height: number }): Promise<ImageData> {
  const image = new Image();
  image.src = src;
  await image.decode();
  const factor = Math.min(1, 768 / Math.max(image.naturalWidth, image.naturalHeight));
  const canvas = document.createElement("canvas");
  canvas.width = size?.width ?? Math.max(1, Math.round(image.naturalWidth * factor));
  canvas.height = size?.height ?? Math.max(1, Math.round(image.naturalHeight * factor));
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas is unavailable");
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

/** Compatibility for Compare's existing import; data colours are theme independent. */
export function themeRamp(): Ramp {
  return TURBO_RAMP;
}

export function mapUrl(map: HeatMap, ramp: Ramp): string {
  const pixels = colourise(map, ramp);
  const canvas = document.createElement("canvas");
  canvas.width = map.width; canvas.height = map.height;
  const context = canvas.getContext("2d")!;
  const image = context.createImageData(map.width, map.height);
  image.data.set(pixels.data);
  context.putImageData(image, 0, 0);
  return canvas.toDataURL();
}
