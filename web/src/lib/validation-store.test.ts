/** Ownership is exercised against the real store, without browser or worker. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api, type Job, type JobResult } from "./api";
import { DEFAULT_FIELDS } from "./fields";
import { NO_JOBS, noteJob } from "./jobqueue";
import { emptyOutput, emptyOutputs } from "./outputs";
import { DEFAULT_VALIDATION, toggleColumn } from "./validation";
import {
  applyJob, clearOutputViews, fields, generate, generateValidation, jobs, noteQueueCleared,
  noteRunning, outputs, running, runningTab, setField, setPreview, setValidation, tab,
  tabFields, validationResults, validationState, xyz, validationSession, setValidationSession,
  validationMode, validationDrafts, validationBusy, validationPostError, setFields, newValidationSession,
} from "./store";

const result: JobResult = {
  images: [0, 1, 2].map((i) => ({ path: `${i}.png`, relative: `${i}.png`, url: `/${i}.png`, name: `${i}.png` })),
  infotexts: ["grid", "baseline", "style"], seeds: [123, 123, 123], elapsed: 1,
  grid_count: 1, cell_positions: [{ x: 0, y: 0, z: 0 }, { x: 1, y: 0, z: 0 }], preload_note: "RAM fallback",
};
const queued = (id = "validation-job") => ({ ok: true, job_id: id, job: { id, kind: "xyz", status: "queued" } as Job, cells: 2 });
const finish = (id = "validation-job") => applyJob({ id, kind: "xyz", status: "completed", result });

beforeEach(() => {
  jobs.value = NO_JOBS;
  noteQueueCleared();
  clearOutputViews();
  validationMode.value = "batch";
  validationDrafts.value = [];
  validationPostError.value = "";
  outputs.value = { ...emptyOutputs(), validation: emptyOutput() };
  tabFields.txt2img.value = { ...DEFAULT_FIELDS, prompt: "txt prompt" };
  tabFields.validation.value = { ...DEFAULT_FIELDS, prompt: "validation prompt", loras: [{ name: "style.safetensors", stem: "style", weight: 0.7 }] };
  validationState.value = { ...DEFAULT_VALIDATION, y: { ...DEFAULT_VALIDATION.y }, folderLoras: [], seeds: [123], seedCount: 1, keepSeeds: true };
  tab.value = "validation";
});

describe("Validation batch routing", () => {
  it("handles each Run all result arriving before its POST response", async () => {
    validationMode.value = "all";
    validationDrafts.value = ["a", "b"].map((id) => ({ id, prompt: id, weight: 1, seedCount: 1, seeds: [1], keepSeeds: true }));
    let count = 0;
    vi.spyOn(api, "xyz").mockImplementation(async () => {
      const id = `fast-${++count}`;
      noteRunning(id); finish(id);
      return queued(id);
    });
    await generateValidation();
    expect(validationSession.value.batches.map((b) => b.status)).toEqual(["done", "done"]);
    expect(validationSession.value.batches.map((b) => Object.keys(b.cells).length)).toEqual([2, 2]);
    expect(running.value).toBe(false);
    expect(validationBusy.value).toBe(false);
  });
  it("uses the restored session's folder and columns after the form has reset", async () => {
    setValidationSession({ loras: ["None", "C:/old/style.pt"], crossedLoras: [], folder: "C:/old",
      batches: [{ id: "restored", prompt: "old", weight: 1, seeds: [1], status: "done", loras: ["None", "C:/old/style.pt"], cells: {}, crossed: [] }] });
    tabFields.validation.value = { ...DEFAULT_FIELDS, loras: [] };
    const post = vi.spyOn(api, "xyz").mockResolvedValue(queued());
    await generateValidation();
    expect(post.mock.calls[0][0]).toMatchObject({ x: { values: "None, C:/old/style.pt" }, options: { lora_folder: "C:/old" } });
    noteRunning("validation-job"); finish();
    expect(validationSession.value.batches[1].cells["C:/old/style.pt|123"].infotext).toBe("style");
  });
  it("posts drafts in order with row overrides and routes out-of-order completions into their own blocks", async () => {
    validationMode.value = "all";
    validationDrafts.value = [
      { id: "a", prompt: "first", weight: 0.4, seedCount: 1, seeds: [10], keepSeeds: true },
      { id: "b", prompt: "second", weight: 1.2, seedCount: 2, seeds: [20, 30], keepSeeds: true },
    ];
    const post = vi.spyOn(api, "xyz").mockResolvedValueOnce(queued("first-job")).mockResolvedValueOnce(queued("second-job"));
    await generateValidation();
    expect(post.mock.calls.map(([body]) => body)).toMatchObject([
      { request: { prompt: "first" }, y: { values: "10" }, options: { lora_axis_weight: 0.4 } },
      { request: { prompt: "second" }, y: { values: "20, 30" }, options: { lora_axis_weight: 1.2 } },
    ]);
    expect(validationSession.value.batches.map((b) => b.status)).toEqual(["pending", "pending"]);
    noteRunning("second-job");
    expect(validationSession.value.batches[1].status).toBe("running");
    finish("second-job");
    expect(validationSession.value.batches[0].cells).toEqual({});
    expect(validationSession.value.batches[1].cells["style|20"].infotext).toBe("style");
    finish("first-job");
    expect(validationSession.value.batches.map((b) => b.status)).toEqual(["done", "done"]);
    expect(validationSession.value.batches[0].cells["style|10"].infotext).toBe("style");
    expect(validationBusy.value).toBe(false);
  });
  it("adds batches and matches skipped columns by identity, preserving earlier cells", async () => {
    setField("loras", [...tabFields.validation.value.loras, { name: "other.pt", stem: "other", weight: 1 }]);
    vi.spyOn(api, "xyz").mockResolvedValueOnce(queued("one")).mockResolvedValueOnce(queued("two"));
    await generateValidation(); noteRunning("one"); finish("one");
    const first = validationSession.value.batches[0];
    setValidationSession(toggleColumn(validationSession.value, "style"));
    setField("prompt", "second batch");
    await generateValidation(); noteRunning("two"); finish("two");
    expect(validationSession.value.loras).toEqual(["None", "style", "other"]);
    expect(validationSession.value.batches[0]).toBe(first);
    expect(validationSession.value.batches[1].loras).toEqual(["None", "other"]);
    expect(validationSession.value.batches[1].cells["other|123"].infotext).toBe("style");
    expect(validationSession.value.batches[1].cells["style|123"]).toBeUndefined();
    expect(validationResults.value?.cells.find((c) => c.batchId === validationSession.value.batches[1].id && c.key === "other|123")?.position.x).toBe(2);
  });
  it("locks LoRA mutations from cards and imports, and unlocks on a new session", async () => {
    vi.spyOn(api, "xyz").mockResolvedValue(queued());
    await generateValidation();
    const original = tabFields.validation.value.loras;
    setField("loras", []);
    setFields({ loras: [], prompt: "editable" });
    setValidation({ baseline: false, folder: "changed", folderLoras: ["changed"] });
    expect(tabFields.validation.value.loras).toBe(original);
    expect(tabFields.validation.value.prompt).toBe("editable");
    expect(validationState.value.baseline).toBe(true);
    newValidationSession();
    expect(validationSession.value.batches).toHaveLength(1);
    noteRunning("validation-job"); finish();
    newValidationSession(); setField("loras", []);
    expect(validationSession.value.batches).toEqual([]);
    expect(tabFields.validation.value.loras).toEqual([]);
  });
  it("can run the baseline alone after crossing the remaining LoRA", async () => {
    const post = vi.spyOn(api, "xyz").mockResolvedValueOnce(queued("one")).mockResolvedValueOnce(queued("two"));
    await generateValidation(); noteRunning("one"); finish("one");
    setValidationSession(toggleColumn(validationSession.value, "style"));
    await generateValidation();
    expect(post.mock.calls[1][0]).toMatchObject({ x: { values: "None" } });
    noteRunning("two"); finish("two");
  });
  it("removes refused and unposted drafts while retaining the queued batch", async () => {
    validationMode.value = "all";
    validationDrafts.value = ["a", "b", "c"].map((id) => ({ id, prompt: id, weight: 1, seedCount: 1, seeds: [1], keepSeeds: true }));
    const post = vi.spyOn(api, "xyz").mockResolvedValueOnce(queued("one")).mockRejectedValueOnce(new Error("queue full"));
    await generateValidation();
    expect(post).toHaveBeenCalledTimes(2);
    expect(validationSession.value.batches.map((b) => b.status)).toEqual(["pending"]);
    expect(validationSession.value.batches[0].prompt).toBe("a");
    expect(validationPostError.value).toBe("queue full");
    noteRunning("one"); finish("one");
    expect(validationBusy.value).toBe(false);
  });
  it("marks cancelled queued blocks as errors", async () => {
    vi.spyOn(api, "xyz").mockResolvedValue(queued());
    await generateValidation(); noteQueueCleared();
    expect(validationSession.value.batches[0].status).toBe("error");
    expect(validationBusy.value).toBe(false);
  });
});
afterEach(() => { vi.restoreAllMocks(); noteQueueCleared(); });

describe("Validation form and job ownership", () => {
  it("keeps prompt and parameters independent when switching main tabs", () => {
    setField("steps", 12);
    setField("prompt", "validation only");
    tab.value = "txt2img";
    expect(fields.value.prompt).toBe("txt prompt");
    expect(fields.value.steps).toBe(DEFAULT_FIELDS.steps);
    tab.value = "validation";
    expect(fields.value.prompt).toBe("validation only"); expect(fields.value.steps).toBe(12);
  });

  it("posts the validation form through XYZ without stacking selected LoRAs or altering Script", async () => {
    const plot = JSON.stringify(xyz.value);
    const post = vi.spyOn(api, "xyz").mockResolvedValue(queued());
    await generate();
    expect(post).toHaveBeenCalledOnce();
    expect(post.mock.calls[0][0]).toMatchObject({ mode: "txt2img", request: { prompt: "validation prompt", batch_size: 1, batch_count: 1 }, x: { type: "lora", values: "None, style" }, y: { type: "seed", values: "123" } });
    expect(JSON.stringify(xyz.value)).toBe(plot);
    noteRunning("validation-job"); finish();
  });

  it("routes finished cells to Validation after switching to txt2img", async () => {
    vi.spyOn(api, "xyz").mockResolvedValue(queued());
    await generateValidation();
    tab.value = "txt2img";
    noteRunning("validation-job");
    expect(runningTab.value).toBe("validation");
    setPreview("data:preview");
    expect(outputs.value.validation.preview).toBe("data:preview");
    expect(outputs.value.txt2img.preview).toBeNull();
    setValidation({ baseline: false, seeds: [456] });
    finish();
    expect(outputs.value.txt2img.images).toEqual([]);
    expect(outputs.value.validation.images).toEqual(result.images);
    expect(validationResults.value?.columns).toEqual(["Baseline", "style"]);
    expect(validationResults.value?.rows).toEqual(["123"]);
    expect(validationResults.value?.preloadNote).toBe("RAM fallback");
  });

  it("keeps the running tab's progress ownership while Validation waits in the queue", async () => {
    jobs.value = noteJob(NO_JOBS, "normal", "txt2img");
    noteRunning("normal");
    vi.spyOn(api, "xyz").mockResolvedValue(queued());
    await generateValidation();
    expect(runningTab.value).toBe("txt2img");
    applyJob({ id: "normal", kind: "txt2img", status: "completed" });
    noteRunning("validation-job");
    expect(runningTab.value).toBe("validation");
    finish();
    expect(outputs.value.txt2img.images).toEqual([]);
  });

  it("routes a result and preview that arrive before the POST response", async () => {
    let respond!: (value: ReturnType<typeof queued>) => void;
    vi.spyOn(api, "xyz").mockImplementation(() => new Promise((resolve) => { respond = resolve; }));
    const posting = generateValidation();
    noteRunning("fast"); setPreview("data:fast");
    finish("fast");
    expect(outputs.value.txt2img.images).toEqual([]);
    respond(queued("fast"));
    await posting;
    expect(outputs.value.validation.images).toEqual(result.images);
    expect(outputs.value.txt2img.preview).toBeNull();
    expect(running.value).toBe(false);
  });

  it("handles an already completed POST response without leaving Generate busy", async () => {
    vi.spyOn(api, "xyz").mockResolvedValue({ ...queued(), job: { id: "validation-job", kind: "xyz", status: "completed", result } });
    await generateValidation();
    expect(validationResults.value?.cells.length).toBe(2);
    expect(running.value).toBe(false);
  });

  it("unwinds a refused POST and preserves the form", async () => {
    vi.spyOn(api, "xyz").mockRejectedValue(new Error("queue full"));
    await generateValidation();
    expect(running.value).toBe(false);
    expect(tabFields.validation.value.prompt).toBe("validation prompt");
    expect(outputs.value.txt2img.images).toEqual([]);
    expect(validationSession.value).toEqual({ loras: [], crossedLoras: [], batches: [] });
    expect(validationResults.value).toBeNull();
    expect(validationBusy.value).toBe(false);
    expect(validationPostError.value).toBe("queue full");
    setField("loras", []);
    setValidation({ baseline: false, folder: "new folder" });
    expect(tabFields.validation.value.loras).toEqual([]);
    expect(validationState.value).toMatchObject({ baseline: false, folder: "new folder" });
  });

  it("keeps a refused POST error until a whole Generate is successfully posted", async () => {
    let respond!: (value: ReturnType<typeof queued>) => void;
    vi.spyOn(api, "xyz").mockRejectedValueOnce(new Error("queue full"))
      .mockRejectedValueOnce(new Error("still full"))
      .mockImplementationOnce(() => new Promise((resolve) => { respond = resolve; }));
    await generateValidation();
    newValidationSession();
    expect(validationPostError.value).toBe("queue full");
    await generateValidation();
    expect(validationPostError.value).toBe("still full");
    const retry = generateValidation();
    expect(validationPostError.value).toBe("still full");
    respond(queued());
    await retry;
    expect(validationPostError.value).toBe("");
    finish();
  });

  it.each(["error", "interrupted"] as const)("retains partial worker cells and error text on %s", async (status) => {
    vi.spyOn(api, "xyz").mockResolvedValue(queued());
    await generateValidation(); noteRunning("validation-job");
    applyJob({ id: "validation-job", kind: "xyz", status, result, error: "worker stopped" });
    expect(validationSession.value.batches[0]).toMatchObject({ status: "error", error: "worker stopped" });
    expect(Object.keys(validationSession.value.batches[0].cells)).toHaveLength(2);
    expect(validationBusy.value).toBe(false);
  });

  it("clears spatial results together with the other galleries", async () => {
    vi.spyOn(api, "xyz").mockResolvedValue(queued());
    await generateValidation(); noteRunning("validation-job"); finish();
    clearOutputViews();
    expect(validationResults.value).toBeNull();
    expect(outputs.value.validation.images).toEqual([]);
  });
});
