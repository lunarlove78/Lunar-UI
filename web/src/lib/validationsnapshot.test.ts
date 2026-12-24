import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "./api";
import { cellKey, type Batch, type Session } from "./validation";
import { BATCH_HEIGHT, HEADER_HEIGHT, SEED_WIDTH, renderSnapshot, snapshotLayout } from "./validationsnapshot";

const image = { url: "/cell.png", name: "cell.png", path: "cell.png", relative: "cell.png" };
function batch(patch: Partial<Batch> = {}): Batch {
  return { id: "a", prompt: "a lunar landscape", weight: 0.75, seeds: [10, 20], status: "done",
    loras: ["None", "model-000010"], cells: { [cellKey("None", 10)]: { image, infotext: "" } }, crossed: [], ...patch };
}
function session(batches = [batch()], patch: Partial<Session> = {}): Session {
  return { loras: ["None", "model-000010"], crossedLoras: [], batches, ...patch };
}
const fallback = { width: 768, height: 1024 };

describe("validation snapshot layout", () => {
  it("caps natural width at 512 and preserves the image aspect", () => {
    const layout = snapshotLayout(session(), { a: { width: 1024, height: 1536 } }, fallback);
    expect(layout.width).toBe(SEED_WIDTH + 2 * 512);
    expect(layout.height).toBe(HEADER_HEIGHT + BATCH_HEIGHT + 2 * 768);
    expect(layout.scale).toBe(1);
    expect(layout.headings.map(({ x, width, lora }) => ({ x, width, lora }))).toEqual([
      { x: 0, width: SEED_WIDTH, lora: null },
      { x: SEED_WIDTH, width: 512, lora: "None" },
      { x: SEED_WIDTH + 512, width: 512, lora: "model-000010" },
    ]);
    expect(layout.cells[0]).toMatchObject({ x: SEED_WIDTH, y: HEADER_HEIGHT + BATCH_HEIGHT, width: 512, height: 768, url: image.url });
  });

  it("keeps images narrower than the cap at their natural width", () => {
    const layout = snapshotLayout(session(), { a: { width: 256, height: 128 } }, fallback);
    expect(layout.cells[0]).toMatchObject({ width: 256, height: 128 });
    expect(layout.seeds[1]).toMatchObject({ y: HEADER_HEIGHT + BATCH_HEIGHT + 128, text: "20", width: SEED_WIDTH });
  });

  it("uses form dimensions for batches whose image size is not loaded", () => {
    const layout = snapshotLayout(session(), {}, fallback);
    expect(layout.cells[0].width).toBe(512);
    expect(layout.cells[0].height).toBeCloseTo(512 * 1024 / 768);
    expect(snapshotLayout(session(), { a: { width: 0, height: NaN } }, fallback)).toEqual(layout);
  });

  it("lays out every batch in order with aligned columns and independent aspects", () => {
    const layout = snapshotLayout(session([batch(), batch({ id: "b", seeds: [30], rows: ["CFG 7"], prompt: "second prompt", weight: 1.5 })]),
      { a: { width: 256, height: 512 }, b: { width: 384, height: 192 } }, fallback);
    expect(layout.cells.map(({ width, height }) => [width, height])).toEqual([
      [384, 768], [384, 768], [384, 768], [384, 768], [384, 192], [384, 192],
    ]);
    expect(layout.strips[1]).toMatchObject({ y: HEADER_HEIGHT + BATCH_HEIGHT + 1536, width: layout.width,
      prefix: "Batch 2:", prompt: "second prompt", suffix: "weight 1.5, done" });
    expect(layout.seeds[2]).toMatchObject({ y: HEADER_HEIGHT + 2 * BATCH_HEIGHT + 1536, text: "CFG 7" });
    expect(layout.height).toBe(HEADER_HEIGHT + 2 * BATCH_HEIGHT + 1536 + 192);
    expect(layout.cells[4].x).toBe(layout.headings[1].x);
  });

  it("includes missing and pending cells without inventing image URLs", () => {
    const layout = snapshotLayout(session([batch({ status: "pending", cells: {}, prompt: "" })]), {}, fallback);
    expect(layout.cells).toHaveLength(4);
    expect(layout.cells.every((cell) => cell.url === null && !cell.crossed)).toBe(true);
    expect(layout.strips[0]).toMatchObject({ prompt: "(empty prompt)", suffix: "weight 0.75, pending" });
  });

  it("marks individual crosses, whole columns and columns omitted from a batch", () => {
    const layout = snapshotLayout(session([batch({ crossed: [cellKey("None", 10)] }), batch({ id: "b", seeds: [30], loras: ["model-000010"] })],
      { crossedLoras: ["model-000010"] }), {}, fallback);
    expect(layout.cells.map((cell) => cell.crossed)).toEqual([true, true, false, true, true, true]);
    expect(layout.headings.map((heading) => heading.crossed)).toEqual([false, false, true]);
    expect(layout.cells[0].url).toBe(image.url);
  });

  it("clamps wide sessions to 16384 without changing the grid proportions", () => {
    const loras = Array.from({ length: 40 }, (_, i) => `lora${i}`);
    const layout = snapshotLayout(session(undefined, { loras }), {}, fallback);
    expect(layout.width).toBe(16384);
    expect(layout.scale).toBeCloseTo(16384 / (SEED_WIDTH + 40 * 512));
    expect(layout.height).toBe(Math.ceil((HEADER_HEIGHT + BATCH_HEIGHT + 2 * 512 * 1024 / 768) * layout.scale));
  });

  it("clamps tall sessions and scales headers and seed labels along with cells", () => {
    const layout = snapshotLayout(session([batch({ seeds: Array.from({ length: 40 }, (_, i) => i) })]),
      { a: { width: 1024, height: 2048 } }, fallback);
    expect(layout.height).toBe(16384);
    expect(layout.scale).toBeCloseTo(16384 / (HEADER_HEIGHT + BATCH_HEIGHT + 40 * 1024));
    expect(layout.width).toBe(Math.ceil((SEED_WIDTH + 2 * 512) * layout.scale));
    for (const rect of [...layout.headings, ...layout.strips, ...layout.seeds, ...layout.cells]) {
      expect((rect.x + rect.width) * layout.scale).toBeLessThanOrEqual(layout.width);
      expect((rect.y + rect.height) * layout.scale).toBeLessThanOrEqual(layout.height);
    }
  });
});

afterEach(() => vi.unstubAllGlobals());

describe("validation snapshot drawing", () => {
  function drawing() {
    const ctx = { scale: vi.fn(), fillRect: vi.fn(), beginPath: vi.fn(), moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(),
      save: vi.fn(), restore: vi.fn(), rect: vi.fn(), clip: vi.fn(), fillText: vi.fn(),
      measureText: (text: string) => ({ width: text.length * 6 }), drawImage: vi.fn(),
      globalAlpha: 1, fillStyle: "", strokeStyle: "", font: "", textBaseline: "", lineWidth: 1 };
    const painted: { text: string; font: string; colour: string }[] = [];
    ctx.fillText.mockImplementation((text: string) => painted.push({ text, font: ctx.font, colour: ctx.fillStyle }));
    const canvas = { width: 0, height: 0, getContext: () => ctx, toDataURL: vi.fn(() => "data:image/jpeg;base64,snapshot") };
    const images: FakeImage[] = [];
    class FakeImage {
      src = "";
      naturalWidth = 512;
      naturalHeight = 512;
      decode = vi.fn(async () => { if (this.src.includes("bad")) throw new Error("missing"); });
      removeAttribute = vi.fn();
      constructor() { images.push(this); }
    }
    vi.stubGlobal("document", { fonts: { ready: Promise.resolve() }, documentElement: {}, body: {}, createElement: () => canvas });
    vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: (name: string) => `token(${name})`, fontFamily: "Page Font" }));
    vi.stubGlobal("window", { location: { href: "http://localhost/validation", origin: "http://localhost" } });
    vi.stubGlobal("Image", FakeImage);
    return { ctx, canvas, images, painted };
  }

  it("uses theme and font, highlights the epoch, truncates prompts and exports JPEG", async () => {
    const { ctx, canvas, images, painted } = drawing();
    const layout = snapshotLayout(session([batch({ prompt: "moon ".repeat(300) })]), {}, { width: 512, height: 512 });
    await expect(renderSnapshot(layout)).resolves.toBe("data:image/jpeg;base64,snapshot");
    expect(ctx.scale).toHaveBeenCalledWith(layout.scale, layout.scale);
    expect(painted).toContainEqual({ text: "000010", font: "700 12px Page Font", colour: "token(--work)" });
    expect(painted.some(({ text }) => text.startsWith("moon ") && text.endsWith("..."))).toBe(true);
    expect(painted.some(({ text }) => text === "weight 0.75, done")).toBe(true);
    expect(ctx.drawImage).toHaveBeenCalledTimes(1);
    expect(images[0].decode).toHaveBeenCalledOnce();
    expect(images[0].removeAttribute).toHaveBeenCalledWith("src");
    expect(canvas.toDataURL).toHaveBeenCalledWith("image/jpeg", 0.9);
    expect([canvas.width, canvas.height]).toEqual([0, 0]);
  });

  it("dims crossed images, draws an X and leaves failed images as empty panels", async () => {
    const { ctx, images } = drawing();
    const alpha: number[] = [];
    ctx.drawImage.mockImplementation(() => alpha.push(ctx.globalAlpha));
    const layout = snapshotLayout(session([batch({ seeds: [10], crossed: [cellKey("None", 10)], cells: {
      [cellKey("None", 10)]: { image, infotext: "" },
      [cellKey("model-000010", 10)]: { image: { ...image, url: "/bad.png" }, infotext: "" },
    } })]), {}, fallback);
    await renderSnapshot(layout);
    expect(alpha).toEqual([0.3]);
    expect(ctx.moveTo).toHaveBeenCalledWith(layout.cells[0].x, layout.cells[0].y);
    expect(ctx.lineTo).toHaveBeenCalledWith(layout.cells[0].x + layout.cells[0].width, layout.cells[0].y + layout.cells[0].height);
    expect(images).toHaveLength(2);
    for (const loaded of images) expect(loaded.removeAttribute).toHaveBeenCalledWith("src");
    expect(ctx.globalAlpha).toBe(1);
  });

  it("passes the JPEG request through the upload API", async () => {
    const fetch = vi.fn(async () => ({ ok: true, status: 200, json: async () => ({ saved: 1, already: 0 }) }));
    vi.stubGlobal("fetch", fetch);
    await api.saveUpload("data:image/jpeg;base64,snapshot", "Validation snapshot: 2 LoRAs, 1 batches", "validation", true);
    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/save-upload");
    expect(JSON.parse(init.body as string)).toEqual({ image: "data:image/jpeg;base64,snapshot",
      infotext: "Validation snapshot: 2 LoRAs, 1 batches", kind: "validation", jpeg: true });
  });
});
