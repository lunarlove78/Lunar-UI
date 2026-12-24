import { afterEach, describe, expect, it, vi } from "vitest";
import { api, type ImageOpsEntry, type ImageOpsListing } from "./api";
import {
  imageEditBusy, imageEditChosen, imageEditError, imageEditKey, imageEditListing, imageEditView, openImageFolder,
  reconcileImages, runImageEdit, tileSize, withoutImages,
} from "./imageedit";

const images = (...rels: string[]): ImageOpsEntry[] => rels.map((rel) => ({ rel, name: rel, width: 100, height: 80, size: 1000, mtime: 1 }));

describe("Image Edit rescan", () => {
  it("keeps selection by relative path when order and metadata change", () => {
    const next = images("nested/b.png", "a.png");
    next[1].mtime = 2;
    next[1].width = 40;
    const kept = reconcileImages(images("a.png", "nested/b.png"), next, new Set(["a.png"]), "a.png");
    expect([...kept.chosen]).toEqual(["a.png"]);
    expect(kept.view).toBe("a.png");
  });
  it("drops deleted images and shows the next image at the deleted position", () => {
    const kept = reconcileImages(images("a", "b", "c"), images("a", "c"), new Set(["a", "b"]), "b");
    expect([...kept.chosen]).toEqual(["a"]);
    expect(kept.view).toBe("c");
  });
  it("shows the previous image when deleting the last image in view", () => {
    expect(reconcileImages(images("a", "b"), images("a"), new Set(["b"]), "b").view).toBe("a");
  });
  it("clears selection and closes the viewer when the set becomes empty", () => {
    const kept = reconcileImages(images("a"), [], new Set(["a"]), "a");
    expect(kept.chosen.size).toBe(0);
    expect(kept.view).toBeNull();
  });
  it("selects every new copy and moves an open viewer to the first copy", () => {
    const kept = reconcileImages(images("a", "b"), images("a", "b", "a_1", "b_1"),
      new Set(["a", "b"]), "a", ["a_1", "b_1"]);
    expect([...kept.chosen]).toEqual(["a_1", "b_1"]);
    expect(kept.view).toBe("a_1");
  });
  it("selects a crop copy without opening a closed viewer or keeping missing copies", () => {
    const kept = reconcileImages(images("a"), images("a", "a_1"), new Set(["a"]), null, ["missing", "a_1"]);
    expect([...kept.chosen]).toEqual(["a_1"]);
    expect(kept.view).toBeNull();
  });
});

const target = { tag: "button", editable: false, inSource: false };
describe("Image Edit shortcuts", () => {
  it.each([["Delete", "delete"], ["f", "flip"], ["F", "flip"], ["d", "duplicate"], ["c", "crop"], ["Escape", "escape"]])(
    "maps %s to %s", (key, action) => expect(imageEditKey(key, target)).toBe(action),
  );
  it("selects all with Ctrl+A or Command+A", () => {
    expect(imageEditKey("a", target, { ctrlKey: true })).toBe("all");
    expect(imageEditKey("A", target, { metaKey: true })).toBe("all");
    expect(imageEditKey("z", target, { ctrlKey: true })).toBe("undo");
    expect(imageEditKey("z", target, { ctrlKey: true, shiftKey: true })).toBeNull();
  });
  it.each(["input", "textarea", "select"])("leaves %s keys to typing", (tag) => {
    for (const key of ["Delete", "f", "d", "c", "Escape", "a"]) {
      expect(imageEditKey(key, { ...target, tag })).toBeNull();
      expect(imageEditKey(key, { ...target, tag }, { ctrlKey: true })).toBeNull();
    }
  });
  it("leaves editable content and modified shortcuts alone", () => {
    expect(imageEditKey("Delete", { ...target, editable: true })).toBeNull();
    for (const keys of [{ ctrlKey: true }, { metaKey: true }, { altKey: true }, { shiftKey: true }]) {
      expect(imageEditKey("d", target, keys)).toBeNull();
    }
    expect(imageEditKey("a", target, { ctrlKey: true, altKey: true })).toBeNull();
    expect(imageEditKey("x", target)).toBeNull();
  });
});

const listing = (dir: string, ...rels: string[]): ImageOpsListing => ({ dir, images: images(...rels), undo: null });

describe("Image Edit on the shared folder", () => {
  afterEach(async () => { vi.restoreAllMocks(); await openImageFolder(null); });

  it("takes deleted images out without reading the folder again", async () => {
    const list = vi.spyOn(api, "imageOpsList").mockResolvedValue(listing("D:/set", "1_x/a.png", "1_x/b.png", "1_x/c.png"));
    vi.spyOn(api, "imageOpsDelete").mockResolvedValue({ deleted: 2, undo: "delete" });
    await openImageFolder("D:/set");
    imageEditChosen.value = new Set(["1_x/a.png", "1_x/c.png"]);
    await runImageEdit("delete");
    expect(imageEditListing.value?.images.map((image) => image.rel)).toEqual(["1_x/b.png"]);
    expect(imageEditListing.value?.undo).toBe("delete");
    expect(imageEditChosen.value.size).toBe(0);
    expect(imageEditBusy.value).toBe(false);
    expect(list).toHaveBeenCalledTimes(1);
  });

  it("reads the folder again when a delete fails, and says why", async () => {
    const list = vi.spyOn(api, "imageOpsList").mockResolvedValue(listing("D:/set", "1_x/a.png"));
    vi.spyOn(api, "imageOpsDelete").mockRejectedValue(new Error("in use"));
    await openImageFolder("D:/set");
    imageEditView.value = "1_x/a.png";
    await runImageEdit("delete");
    expect(list).toHaveBeenCalledTimes(2);
    expect(imageEditError.value).toBe("in use");
    expect(imageEditListing.value?.images).toHaveLength(1);
  });

  it("does not let an edit bring back a folder the box has left", async () => {
    vi.spyOn(api, "imageOpsList").mockImplementation(async ({ dir }) => listing(dir, "1_x/a.png"));
    let finish!: () => void;
    vi.spyOn(api, "imageOpsRotate").mockImplementation(() => new Promise((resolve) => { finish = () => resolve({ rels: [] }); }));
    await openImageFolder("D:/one");
    imageEditChosen.value = new Set(["1_x/a.png"]);
    const edit = runImageEdit("rotate");
    await openImageFolder("D:/two");
    finish();
    await edit;
    expect(imageEditListing.value?.dir).toBe("D:/two");
  });

  it("keeps a read of the same folder from undoing an edit under way", async () => {
    vi.spyOn(api, "imageOpsList").mockResolvedValue(listing("D:/set", "1_x/a.png", "1_x/b.png"));
    let finish!: () => void;
    vi.spyOn(api, "imageOpsDelete").mockImplementation(() => new Promise((resolve) => { finish = () => resolve({ deleted: 1, undo: "delete" }); }));
    await openImageFolder("D:/set");
    imageEditChosen.value = new Set(["1_x/a.png"]);
    const edit = runImageEdit("delete");
    await openImageFolder("D:/set");
    finish();
    await edit;
    expect(imageEditListing.value?.images.map((image) => image.rel)).toEqual(["1_x/b.png"]);
  });

  it("leaves the listing it was given alone", () => {
    const before = listing("D:/set", "a", "b");
    expect(withoutImages(before, ["a"], "delete").images).toHaveLength(1);
    expect(before.images).toHaveLength(2);
  });

  it("holds the tile size to the slider", () => {
    expect([tileSize(10), tileSize(9999), tileSize(200.4), tileSize("x"), tileSize(Number.NaN)]).toEqual([80, 512, 200, 110, 110]);
  });
});
