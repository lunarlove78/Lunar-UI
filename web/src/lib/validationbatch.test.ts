import { describe, expect, it } from "vitest";
import { DEFAULT_VALIDATION, seedsForRun, withBatch, type BatchDraft } from "./validation";

describe("a batch from a picture", () => {
  const draft = (id: string, prompt: string): BatchDraft => ({
    id, prompt, weight: 0.8, seedCount: 4, keepSeeds: false, seeds: [],
  });

  it("adds the prompt with its seed kept, so the run uses that seed", () => {
    const [first, added] = withBatch([draft("a", "cat")], { prompt: "fox", seed: 7 }, DEFAULT_VALIDATION);
    expect(first.prompt).toBe("cat");
    expect(added).toMatchObject({ prompt: "fox", seeds: [7], seedCount: 1, keepSeeds: true });
    expect(seedsForRun({ ...DEFAULT_VALIDATION, ...added })).toEqual([7]);
  });

  it("fills an empty batch and keeps its weight", () => {
    const out = withBatch([draft("a", " ")], { prompt: "fox", seed: null }, DEFAULT_VALIDATION);
    expect(out).toEqual([{ ...draft("a", "fox") }]);
  });
});
