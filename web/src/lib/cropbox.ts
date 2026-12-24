/** Crop coordinates are always source pixels; frame offsets are output pixels. */
export interface CropRect { left: number; top: number; right: number; bottom: number }
export interface FrameView { scale: number; x: number; y: number }
export type Handle = "n" | "ne" | "e" | "se" | "s" | "sw" | "w" | "nw";
export const clamp = (v: number, low: number, high: number): number => Math.max(low, Math.min(high, v));
export const coverScale = (iw: number, ih: number, fw: number, fh: number): number => Math.max(fw / iw, fh / ih);
/** Four times source size, or the minimum cover scale for larger buckets. */
export const maxFrameScale = (min: number): number => Math.max(4, min);
export function clampFrame(view: FrameView, iw: number, ih: number, fw: number, fh: number): FrameView {
  const min = coverScale(iw, ih, fw, fh);
  const scale = clamp(view.scale, min, maxFrameScale(min));
  return { scale, x: clamp(view.x, fw - iw * scale, 0), y: clamp(view.y, fh - ih * scale, 0) };
}
export function centeredFrame(iw: number, ih: number, fw: number, fh: number): FrameView {
  const scale = coverScale(iw, ih, fw, fh);
  return { scale, x: (fw - iw * scale) / 2, y: (fh - ih * scale) / 2 };
}
export function zoomFrame(view: FrameView, scale: number, iw: number, ih: number, fw: number, fh: number): FrameView {
  const min = coverScale(iw, ih, fw, fh), next = clamp(scale, min, maxFrameScale(min)), ratio = next / view.scale;
  return clampFrame({ scale: next, x: fw / 2 - (fw / 2 - view.x) * ratio,
    y: fh / 2 - (fh / 2 - view.y) * ratio }, iw, ih, fw, fh);
}
export function frameBox(view: FrameView, iw: number, ih: number, fw: number, fh: number): CropRect {
  const v = clampFrame(view, iw, ih, fw, fh);
  const left = clamp(-v.x / v.scale, 0, iw - fw / v.scale);
  const top = clamp(-v.y / v.scale, 0, ih - fh / v.scale);
  return { left, top, right: Math.min(iw, left + fw / v.scale), bottom: Math.min(ih, top + fh / v.scale) };
}
export function rectFromPoints(x: number, y: number, toX: number, toY: number, iw: number, ih: number, aspect?: number): CropRect {
  const ax = clamp(x, 0, iw), ay = clamp(y, 0, ih);
  let dx = clamp(toX, 0, iw) - ax, dy = clamp(toY, 0, ih) - ay;
  if (aspect && aspect > 0) {
    const w = Math.min(Math.abs(dx), Math.abs(dy) * aspect);
    dx = (dx < 0 ? -1 : 1) * w; dy = (dy < 0 ? -1 : 1) * w / aspect;
  }
  return { left: Math.min(ax, ax + dx), top: Math.min(ay, ay + dy), right: Math.max(ax, ax + dx), bottom: Math.max(ay, ay + dy) };
}
export function moveRect(box: CropRect, dx: number, dy: number, iw: number, ih: number): CropRect {
  const x = clamp(dx, -box.left, iw - box.right), y = clamp(dy, -box.top, ih - box.bottom);
  return { left: box.left + x, right: box.right + x, top: box.top + y, bottom: box.bottom + y };
}
export function resizeRect(box: CropRect, handle: Handle, x: number, y: number, iw: number, ih: number, aspect?: number): CropRect {
  const west = handle.includes("w"), north = handle.includes("n");
  if (handle.length === 2) return rectFromPoints(west ? box.right : box.left, north ? box.bottom : box.top, x, y, iw, ih, aspect);
  const next = { ...box };
  if (handle === "w") next.left = clamp(x, 0, Math.max(0, box.right - 1));
  if (handle === "e") next.right = clamp(x, Math.min(iw, box.left + 1), iw);
  if (handle === "n") next.top = clamp(y, 0, Math.max(0, box.bottom - 1));
  if (handle === "s") next.bottom = clamp(y, Math.min(ih, box.top + 1), ih);
  if (aspect && aspect > 0) {
    if (handle === "w" || handle === "e") {
      const width = Math.min(next.right - next.left, (ih - box.top) * aspect);
      if (west) next.left = box.right - width; else next.right = box.left + width;
      next.bottom = box.top + width / aspect;
    } else {
      const height = Math.min(next.bottom - next.top, (iw - box.left) / aspect);
      if (north) next.top = box.bottom - height; else next.bottom = box.top + height;
      next.right = box.left + height * aspect;
    }
  }
  return next;
}
