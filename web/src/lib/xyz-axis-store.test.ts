import { afterEach, describe, expect, it } from "vitest";
import { applyXyzImport, setXyzLoraAxisWeight, xyz } from "./store";
import { normalizeXyz } from "./xyz";

const original = xyz.value;
afterEach(() => { xyz.value = original; });

describe("LoRA axis weight in the store", () => {
  it("imports a weight and resets it for old infotext", () => {
    xyz.value = normalizeXyz({ loraAxisWeight: 0.4 });
    expect(applyXyzImport({ Script: "X/Y/Z plot", "X Type Id": "lora", "LoRA axis weight": "0" }, "txt2img")).toEqual([]);
    expect(xyz.value.loraAxisWeight).toBe(0);
    applyXyzImport({ Script: "X/Y/Z plot", "X Type Id": "lora" }, "img2img");
    expect(xyz.value.loraAxisWeight).toBe(1);
  });

  it("clamps edits and ignores non-finite input", () => {
    setXyzLoraAxisWeight(10);
    expect(xyz.value.loraAxisWeight).toBe(5);
    setXyzLoraAxisWeight(-10);
    expect(xyz.value.loraAxisWeight).toBe(-5);
    setXyzLoraAxisWeight(NaN);
    expect(xyz.value.loraAxisWeight).toBe(-5);
  });
});
