import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "./api";
import { readSnapshot } from "./genpresets";
import { boxFrom, DEFAULT_REFERENCE, readReference, STRENGTHS, strengthOf, withMedium, withReference } from "./reference";
import {
  applyGenSnapshot,
  generate,
  reference,
  referenceBox,
  referenceImage,
  setReference,
  setXyzScript,
  snapshotTab,
  tab,
  xyz,
  xyzBlocker,
} from "./store";

const picture = { url: "data:image/png;base64,SECRET", name: "pony.png" };

beforeEach(() => {
  vi.restoreAllMocks();
  tab.value = "txt2img";
  setXyzScript("none");
  reference.value = { ...DEFAULT_REFERENCE };
  referenceImage.value = null;
  referenceBox.value = null;
});

describe("the settings", () => {
  it("names the ready-made strength until a knob is moved", () => {
    expect(strengthOf(DEFAULT_REFERENCE)).toBe("closer");
    for (const { value, set } of STRENGTHS) expect(strengthOf({ ...DEFAULT_REFERENCE, ...set })).toBe(value);
    expect(strengthOf({ ...DEFAULT_REFERENCE, color: 0.5 })).toBe("");
  });

  it("drops junk and pulls numbers into range", () => {
    const read = readReference({ character: 9, start: 2, layout: -1, style: NaN, medium: "gone", follow: null, image: "x" });
    expect(read).toEqual({ ...DEFAULT_REFERENCE, character: 1, start: 0.8, layout: 0 });
  });

  it("orders and clamps a box, and ignores a click", () => {
    expect(boxFrom([0.8, 1.4], [0.2, 0.5])).toEqual([0.2, 0.5, 0.8, 1]);
    expect(boxFrom([0.5, 0.5], [0.505, 0.9])).toBeNull();
  });
});

describe("the request", () => {
  it("adds style tags to the request only, and no detail without a box", () => {
    const body = { prompt: "fox", negative_prompt: "" };
    const sent = withReference(body, { ...DEFAULT_REFERENCE, ...withMedium("toon") }, "img", null);
    expect(sent.prompt).toMatch(/^\(flat color:1\.4\).*, fox$/);
    expect(sent.negative_prompt).toMatch(/^\(3d:1\.5\)/);
    expect(sent).toMatchObject({ reference_image: "img", reference_detail: 0, reference_box: null });
    expect(body).toEqual({ prompt: "fox", negative_prompt: "" });
  });

  it("is sent from txt2img only while the script is picked", async () => {
    const post = vi.spyOn(api, "txt2img").mockRejectedValue(new Error("stop here"));
    referenceImage.value = picture;
    await generate();
    expect(post.mock.calls[0][0]).not.toHaveProperty("reference_image");
    setXyzScript("reference");
    referenceBox.value = [0.1, 0.1, 0.5, 0.5];
    await generate();
    expect(post.mock.calls[1][0]).toMatchObject({ reference_image: picture.url, reference_detail: 0.9 });
  });

  it("is refused without a picture", async () => {
    const post = vi.spyOn(api, "txt2img");
    setXyzScript("reference");
    expect(xyzBlocker.value).toMatch(/picture/);
    await generate();
    expect(post).not.toHaveBeenCalled();
    tab.value = "img2img";
    expect(xyzBlocker.value).toBeNull();
  });
});

describe("presets", () => {
  it("save the settings and never the picture or its box", () => {
    setXyzScript("reference");
    setReference({ character: 0.6, follow: false });
    referenceImage.value = picture;
    referenceBox.value = [0.1, 0.2, 0.3, 0.4];
    const saved = snapshotTab("txt2img");
    expect(saved.reference).toEqual({ ...DEFAULT_REFERENCE, character: 0.6, follow: false });
    expect(JSON.stringify(saved)).not.toMatch(/SECRET|pony\.png|box/);
  });

  it("restore the script and settings, and leave the picture alone", () => {
    setXyzScript("reference");
    setReference({ character: 0.6 });
    const saved = JSON.parse(JSON.stringify(snapshotTab("txt2img")));
    setXyzScript("none");
    setReference({ character: 0.1 });
    referenceImage.value = picture;
    applyGenSnapshot("txt2img", saved);
    expect(xyz.value.script).toBe("reference");
    expect(reference.value.character).toBe(0.6);
    expect(referenceImage.value).toEqual(picture);
  });

  it("without the script say nothing about it", () => {
    setReference({ character: 0.6 });
    expect(snapshotTab("txt2img")).not.toHaveProperty("reference");
    applyGenSnapshot("txt2img", { fields: {} });
    expect(reference.value.character).toBe(0.6);
  });

  it("of img2img never name a script that tab does not have", () => {
    setXyzScript("reference");
    expect(snapshotTab("img2img").xyz.script).toBe("none");
    expect(snapshotTab("img2img")).not.toHaveProperty("reference");
    expect(readSnapshot("img2img", { xyz: { script: "reference" } }).xyz.script).toBe("none");
  });
});
