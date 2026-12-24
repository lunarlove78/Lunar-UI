import { describe, expect, it } from "vitest";
import { keepsForm, sendTargets, type SendTarget } from "./send";

/** Every destination, in the one order the menu is allowed to show them in. */
const ORDER: SendTarget[] = [
  "txt2img",
  "img2img",
  "inpaint",
  "sketch",
  "extras",
  "tagger",
  "pnginfo",
];

function targetsOf(from: Parameters<typeof sendTargets>[0]): SendTarget[] {
  return sendTargets(from).map((entry) => entry.target);
}

describe("sendTargets", () => {
  it("keeps the fixed order whatever it is asked from", () => {
    for (const from of [...ORDER, "browser", "settings", "other"] as const) {
      const shown = targetsOf(from);
      expect(shown).toEqual(ORDER.filter((target) => shown.includes(target)));
    }
  });

  it("hides the tab you are on, unless it is one that generates", () => {
    const makers: SendTarget[] = ["txt2img", "img2img", "inpaint"];
    for (const from of ORDER) {
      expect(targetsOf(from)).toEqual(
        ORDER.filter((target) => target !== from || makers.includes(target)),
      );
    }
  });

  it("says what sending to the tab you are on does", () => {
    const own = (from: "txt2img" | "img2img" | "inpaint") =>
      sendTargets(from).find((entry) => entry.target === from)?.label;
    expect(own("txt2img")).toBe("txt2img (reuse settings)");
    expect(own("img2img")).toBe("img2img (use as source)");
    expect(own("inpaint")).toBe("Inpaint (use as source)");
    expect(sendTargets("browser").find((entry) => entry.target === "inpaint")?.label).toBe(
      "Inpaint",
    );
  });

  it("keeps the form only when a picture tab sends to itself", () => {
    expect(keepsForm("img2img", "img2img")).toBe(true);
    expect(keepsForm("inpaint", "inpaint")).toBe(true);
    // txt2img to itself is the settings and nothing else, so they must travel
    expect(keepsForm("txt2img", "txt2img")).toBe(false);
    // a browser picture is an import wherever it first came from
    expect(keepsForm("browser", "img2img")).toBe(false);
  });

  it("offers everything from the tabs that are not destinations themselves", () => {
    expect(targetsOf("browser")).toEqual(ORDER);
    expect(targetsOf("settings")).toEqual(ORDER);
    expect(targetsOf("other")).toEqual(ORDER);
  });

  it("offers Validation only for a picture that brings a batch", () => {
    expect(targetsOf("browser")).not.toContain("validation");
    const shown = sendTargets("browser", true).map((entry) => entry.target);
    expect(shown).toContain("validation");
    expect(shown.filter((target) => target !== "validation")).toEqual(ORDER);
  });

  it("labels every destination it offers", () => {
    for (const entry of sendTargets("browser")) {
      expect(entry.label.length).toBeGreaterThan(0);
    }
  });
});
