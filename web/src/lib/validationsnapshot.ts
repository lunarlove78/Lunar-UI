/** A session-sized canvas, independent of the grid's viewport and overlays. */
import { cellKey, loraLabel, loraParts, middleTrim, type Session } from "./validation";

export const SEED_WIDTH = 84;
export const HEADER_HEIGHT = 44;
export const BATCH_HEIGHT = 28;
const MAX_DIMENSION = 16384;

type Size = { width: number; height: number };
type Rect = Size & { x: number; y: number };
export interface SnapshotLayout {
  width: number;
  height: number;
  /** Rectangles use unscaled grid coordinates; the canvas applies this scale once. */
  scale: number;
  headings: (Rect & { lora: string | null; crossed: boolean })[];
  strips: (Rect & { prefix: string; prompt: string; suffix: string })[];
  seeds: (Rect & { text: string })[];
  cells: (Rect & { crossed: boolean; url: string | null })[];
}

/** Keep every column aligned, while each batch retains its own aspect ratio. */
export function snapshotLayout(session: Session, sizes: Readonly<Record<string, Size>>, opts: Size): SnapshotLayout {
  const positive = (value: number, fallback: number) => Number.isFinite(value) && value > 0 ? value : fallback;
  const fallback = { width: positive(opts.width, 512), height: positive(opts.height, 512) };
  const dimensions = session.batches.map((batch) => ({
    width: positive(sizes[batch.id]?.width, fallback.width),
    height: positive(sizes[batch.id]?.height, fallback.height),
  }));
  const cellWidth = Math.min(512, Math.max(1, ...dimensions.map((size) => size.width)));
  const width = SEED_WIDTH + session.loras.length * cellWidth;
  const headings: SnapshotLayout["headings"] = [
    { x: 0, y: 0, width: SEED_WIDTH, height: HEADER_HEIGHT, lora: null, crossed: false },
    ...session.loras.map((lora, x) => ({ x: SEED_WIDTH + x * cellWidth, y: 0, width: cellWidth,
      height: HEADER_HEIGHT, lora, crossed: session.crossedLoras.includes(lora) })),
  ];
  const strips: SnapshotLayout["strips"] = [], seeds: SnapshotLayout["seeds"] = [], cells: SnapshotLayout["cells"] = [];
  let top = HEADER_HEIGHT;
  session.batches.forEach((batch, b) => {
    strips.push({ x: 0, y: top, width, height: BATCH_HEIGHT, prefix: `Batch ${b + 1}:`,
      prompt: batch.prompt || "(empty prompt)", suffix: `weight ${batch.weight}, ${batch.status}` });
    top += BATCH_HEIGHT;
    const cellHeight = cellWidth * dimensions[b].height / dimensions[b].width;
    batch.seeds.forEach((seed, y) => {
      seeds.push({ x: 0, y: top, width: SEED_WIDTH, height: cellHeight, text: String(batch.rows?.[y] ?? seed) });
      session.loras.forEach((lora, x) => {
        const key = cellKey(lora, seed);
        cells.push({ x: SEED_WIDTH + x * cellWidth, y: top, width: cellWidth, height: cellHeight,
          crossed: batch.crossed.includes(key) || session.crossedLoras.includes(lora) || !batch.loras.includes(lora),
          url: batch.cells[key]?.image.url ?? null });
      });
      top += cellHeight;
    });
  });
  const scale = Math.min(1, MAX_DIMENSION / width, MAX_DIMENSION / top);
  return { width: Math.min(MAX_DIMENSION, Math.ceil(width * scale)), height: Math.min(MAX_DIMENSION, Math.ceil(top * scale)),
    scale, headings, strips, seeds, cells };
}

/** Draw only the session's labels and cells, using the active page theme. */
export async function renderSnapshot(layout: SnapshotLayout): Promise<string> {
  await document.fonts.ready;
  const style = getComputedStyle(document.documentElement);
  const token = (name: string) => style.getPropertyValue(`--${name}`).trim();
  const colours = { ink: token("ink"), panel: token("panel"), strip: token("panel-hi"), bone: token("bone"),
    dim: token("dim"), work: token("work"), edge: token("edge"), alert: token("alert") };
  const family = getComputedStyle(document.body).fontFamily;
  const canvas = document.createElement("canvas");
  canvas.width = layout.width; canvas.height = layout.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Could not create validation snapshot canvas");
  ctx.scale(layout.scale, layout.scale);
  ctx.textBaseline = "middle";
  const font = (bold = false) => { ctx.font = `${bold ? 700 : 400} 12px ${family}`; };
  const panel = (rect: Rect, colour: string) => {
    ctx.fillStyle = colour; ctx.fillRect(rect.x, rect.y, rect.width, rect.height);
    ctx.strokeStyle = colours.edge; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(rect.x + rect.width - 0.5, rect.y);
    ctx.lineTo(rect.x + rect.width - 0.5, rect.y + rect.height - 0.5);
    ctx.lineTo(rect.x, rect.y + rect.height - 0.5); ctx.stroke();
  };
  const clip = (rect: Rect) => {
    ctx.save(); ctx.beginPath(); ctx.rect(rect.x, rect.y, rect.width, rect.height); ctx.clip();
  };
  const truncate = (text: string, width: number) => {
    if (ctx.measureText(text).width <= width) return text;
    if (ctx.measureText("...").width > width) return "";
    let low = 0, high = text.length;
    while (low < high) {
      const mid = Math.ceil((low + high) / 2);
      if (ctx.measureText(text.slice(0, mid) + "...").width <= width) low = mid;
      else high = mid - 1;
    }
    return text.slice(0, low) + "...";
  };
  try {
    ctx.fillStyle = colours.ink;
    ctx.fillRect(0, 0, layout.width / layout.scale, layout.height / layout.scale);
    for (const rect of layout.headings) {
      panel(rect, colours.panel); clip(rect); font();
      if (rect.lora === null) {
        ctx.fillStyle = colours.dim;
        ctx.fillText("Seed / Y", rect.x + 12, rect.y + rect.height / 2);
      } else {
        // Wrap two lines like LoraHeading, keeping the epoch bold and intact.
        const label = loraLabel(rect.lora), available = Math.max(1, rect.width - 8);
        const linesFor = (text: string) => {
          const parts = loraParts(text);
          const runs = [...Array.from(parts.name).map((text) => ({ text, bold: false })),
            ...(parts.epoch ? [{ text: parts.epoch, bold: true }] : [])];
          const lines: { text: string; bold: boolean; width: number }[][] = [[]];
          let used = 0;
          for (const run of runs) {
            font(run.bold);
            const width = ctx.measureText(run.text).width;
            if (used && used + width > available) { lines.push([]); used = 0; }
            lines[lines.length - 1].push({ ...run, width }); used += width;
          }
          return lines;
        };
        let max = label.length, text = label;
        const minimum = Math.min(max, (loraParts(rect.lora).epoch?.length ?? 1) + 2);
        while (max > minimum && linesFor(text).length > 2) text = middleTrim(label, --max);
        const lines = linesFor(text).slice(0, 2);
        lines.forEach((line, i) => {
          const width = line.reduce((sum, run) => sum + run.width, 0);
          let left = rect.x + (rect.width - width) / 2;
          const y = rect.y + rect.height / 2 + (i - (lines.length - 1) / 2) * 18;
          for (const run of line) {
            font(run.bold); ctx.fillStyle = rect.crossed ? colours.dim : run.bold ? colours.work : colours.dim;
            ctx.fillText(run.text, left, y); left += run.width;
          }
          if (rect.crossed) {
            ctx.strokeStyle = colours.alert; ctx.beginPath(); ctx.moveTo(rect.x + (rect.width - width) / 2, y);
            ctx.lineTo(left, y); ctx.stroke();
          }
        });
      }
      ctx.restore();
    }
    for (const rect of layout.strips) {
      panel(rect, colours.strip); clip(rect); font();
      ctx.fillStyle = colours.bone;
      const prefixWidth = ctx.measureText(rect.prefix).width, suffixWidth = ctx.measureText(rect.suffix).width;
      const y = rect.y + rect.height / 2;
      ctx.fillText(rect.prefix, rect.x + 6, y);
      ctx.fillText(truncate(rect.prompt.replace(/\s+/g, " "), Math.max(0, rect.width - prefixWidth - suffixWidth - 24)), rect.x + prefixWidth + 12, y);
      ctx.fillStyle = colours.dim;
      ctx.fillText(rect.suffix, rect.x + rect.width - suffixWidth - 6, y);
      ctx.restore();
    }
    for (const rect of layout.seeds) {
      panel(rect, colours.panel); clip(rect); font(); ctx.fillStyle = colours.dim;
      const text = truncate(rect.text, rect.width - 6);
      ctx.fillText(text, rect.x + (rect.width - ctx.measureText(text).width) / 2, rect.y + rect.height / 2);
      ctx.restore();
    }
    // Decode and release one image at a time to keep large sessions' memory bounded.
    for (const rect of layout.cells) {
      panel(rect, colours.ink); clip(rect);
      if (rect.url) {
        const image = new Image();
        try {
          const url = new URL(rect.url, window.location.href);
          if (url.origin !== window.location.origin) throw new Error("Snapshot images must be same-origin");
          image.src = url.href;
          await image.decode();
          const ratio = Math.min((rect.width - 1) / image.naturalWidth, (rect.height - 1) / image.naturalHeight);
          const width = image.naturalWidth * ratio, height = image.naturalHeight * ratio;
          ctx.globalAlpha = rect.crossed ? 0.3 : 1;
          ctx.drawImage(image, rect.x + (rect.width - 1 - width) / 2, rect.y + (rect.height - 1 - height) / 2, width, height);
        } catch { /* Unavailable images keep their empty panel. */ }
        finally { image.removeAttribute("src"); ctx.globalAlpha = 1; }
      }
      if (rect.crossed) {
        ctx.strokeStyle = colours.alert; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(rect.x, rect.y); ctx.lineTo(rect.x + rect.width, rect.y + rect.height);
        ctx.moveTo(rect.x + rect.width, rect.y); ctx.lineTo(rect.x, rect.y + rect.height); ctx.stroke();
      }
      ctx.restore();
    }
    return canvas.toDataURL("image/jpeg", 0.9);
  } finally {
    canvas.width = 0; canvas.height = 0;
  }
}
