import { describe, expect, it } from "vitest";
import { mergeKnown } from "./persist";

const defaults = { steps: 20, prompt: "", enable_hr: false, checkpoint: null as string | null };

describe("mergeKnown", () => {
  it("takes the saved values it recognises", () => {
    expect(mergeKnown(defaults, { steps: 30, prompt: "a cat" })).toEqual({
      steps: 30,
      prompt: "a cat",
      enable_hr: false,
      checkpoint: null,
    });
  });

  it("drops keys the defaults do not declare", () => {
    expect(mergeKnown(defaults, { steps: 30, bogus: 1 })).toEqual({ ...defaults, steps: 30 });
  });

  it("drops values of the wrong type", () => {
    expect(mergeKnown(defaults, { steps: "thirty", enable_hr: "yes" })).toEqual(defaults);
  });

  it("allows a nullable field to hold a string or null", () => {
    expect(mergeKnown(defaults, { checkpoint: "a.safetensors" }).checkpoint).toBe("a.safetensors");
    expect(mergeKnown({ ...defaults, checkpoint: "x" }, { checkpoint: null }).checkpoint).toBeNull();
  });

  it("survives junk", () => {
    expect(mergeKnown(defaults, null)).toEqual(defaults);
    expect(mergeKnown(defaults, "not an object")).toEqual(defaults);
    expect(mergeKnown(defaults, 42)).toEqual(defaults);
  });
});
