import { describe, expect, it } from "vitest";
import type { NetworkItem } from "./api";
import { DEFAULT_FIELDS, type Fields } from "./fields";
import {
  applyNetworks,
  baseModels,
  buildFolderTree,
  cardKey,
  cardWeight,
  duplicateStems,
  embeddingEntry,
  hasEntry,
  loraEntry,
  loraKey,
  splitLoraTags,
  toggleEntry,
  flattenFolders,
  folderKey,
  hasFolder,
  hoverPosition,
  isMissing,
  KIND_LABEL,
  mergeNetworks,
  NETWORK_KINDS,
  normalizeFolderSelection,
  normalizeSort,
  normalizeSubTab,
  normalizeThumb,
  recentFolders,
  splitMissing,
  stemKey,
  visibleNetworks,
  type ListOptions,
} from "./networks";

describe("recentFolders", () => {
  const at = (rel: string, mtime: number) => item({ name: `${rel}/${mtime}.safetensors`, rel, mtime });

  it("orders folders by their newest direct file and stops at three", () => {
    const items = [at("a", 10), at("b", 40), at("a", 50), at("c", 30), at("d", 20)];
    expect(recentFolders(items)).toEqual([
      { rel: "a", mtime: 50 },
      { rel: "b", mtime: 40 },
      { rel: "c", mtime: 30 },
    ]);
  });

  it("leaves out the root and keeps a parent apart from its children", () => {
    const items = [at("", 99), at("style", 5), at("style/anime", 60)];
    expect(recentFolders(items).map((folder) => folder.rel)).toEqual(["style/anime", "style"]);
    expect(recentFolders([])).toEqual([]);
  });
});

function item(patch: Partial<NetworkItem> & { name: string }): NetworkItem {
  return {
    // the server's own stem: the filename, without its folder or extension
    stem: patch.name.split("/").pop()!.replace(/\.[^.]+$/, ""),
    rel: patch.name,
    description: "",
    size: 0,
    mtime: 0,
    preview: null,
    activation_text: "",
    preferred_weight: 0,
    negative_text: "",
    ...patch,
  };
}

const LORA = [
  item({ name: "b-lora.safetensors", size: 300, mtime: 30 }),
  item({ name: "a-lora.safetensors", size: 100, mtime: 10, description: "a cape" }),
];
const TI = [item({ name: "c-embed.pt", size: 200, mtime: 20, rel: "sub/c-embed.pt" })];

const LISTS = { lora: LORA, embeddings: TI };

function options(patch: Partial<ListOptions> = {}): ListOptions {
  return { filter: "all", search: "", sort: "name", ...patch };
}

describe("normalizeSubTab", () => {
  it("lands every saved id on the one tab there is", () => {
    for (const stale of ["generation", "networks", "lora", "embeddings", "checkpoints", "wat"]) {
      expect(normalizeSubTab(stale)).toBe("generation");
    }
    expect(normalizeSubTab(undefined)).toBe("generation");
    expect(normalizeSubTab(null)).toBe("generation");
    expect(normalizeSubTab(7)).toBe("generation");
  });
});

describe("normalizeSort", () => {
  it("keeps the two orders that exist", () => {
    expect(normalizeSort("name")).toBe("name");
    expect(normalizeSort("mtime")).toBe("mtime");
  });

  it("falls back to the name for a retired or hand-written order", () => {
    expect(normalizeSort("size")).toBe("name");
    expect(normalizeSort(undefined)).toBe("name");
    expect(normalizeSort(3)).toBe("name");
  });
});

describe("mergeNetworks", () => {
  it("tags every card with the folder it came out of", () => {
    const merged = mergeNetworks(LISTS);
    expect(merged).toHaveLength(3);
    expect(merged.filter((entry) => entry.kind === "lora")).toHaveLength(2);
    expect(merged.filter((entry) => entry.kind === "embeddings")).toHaveLength(1);
  });

  it("treats a folder with no route as contributing nothing", () => {
    expect(mergeNetworks({ lora: null, embeddings: TI })).toHaveLength(1);
    expect(mergeNetworks({ lora: null, embeddings: null })).toHaveLength(0);
    expect(mergeNetworks({})).toHaveLength(0);
  });

  it("keys a card by folder and name, which a bare name would not", () => {
    const clash = { lora: [item({ name: "same" })], embeddings: [item({ name: "same" })] };
    const keys = mergeNetworks(clash).map(cardKey);
    expect(new Set(keys).size).toBe(2);
  });

  it("names both folders for the meta line", () => {
    for (const kind of NETWORK_KINDS) expect(KIND_LABEL[kind]).toBeTruthy();
  });
});

describe("base model filter", () => {
  const merged = mergeNetworks({
    lora: [
      item({ name: "a.safetensors", base_model: "SDXL" }),
      item({ name: "b.safetensors", base_model: "Pony" }),
      item({ name: "c.safetensors", base_model: "SDXL" }),
      item({ name: "d.safetensors" }),
    ],
    embeddings: [item({ name: "e.pt" })],
  });
  const names = (base: string | null) =>
    visibleNetworks(merged, { filter: "all", search: "", sort: "name", base }).map(
      (entry) => entry.item.name,
    );

  it("counts the families, most first, unknown last", () => {
    expect(baseModels(merged)).toEqual([
      { name: "SDXL", count: 2 },
      { name: "Pony", count: 1 },
      { name: "", count: 1 },
    ]);
  });

  it("keeps the LoRAs of one family and leaves embeddings alone", () => {
    expect(names("SDXL")).toEqual(["a.safetensors", "c.safetensors", "e.pt"]);
    expect(names("")).toEqual(["d.safetensors", "e.pt"]);
    expect(names(null)).toHaveLength(5);
  });
});

describe("visibleNetworks", () => {
  const merged = mergeNetworks(LISTS);

  it("sorts by name across both folders by default", () => {
    expect(visibleNetworks(merged, options()).map((entry) => entry.item.name)).toEqual([
      "a-lora.safetensors",
      "b-lora.safetensors",
      "c-embed.pt",
    ]);
  });

  it("puts the newest first when sorting by date", () => {
    expect(
      visibleNetworks(merged, options({ sort: "mtime" })).map((entry) => entry.item.mtime),
    ).toEqual([30, 20, 10]);
  });

  it("falls back to the name for two files of one date", () => {
    const same = mergeNetworks({
      lora: [item({ name: "b.safetensors", mtime: 5 }), item({ name: "a.safetensors", mtime: 5 })],
    });
    expect(visibleNetworks(same, options({ sort: "mtime" })).map((e) => e.item.name)).toEqual([
      "a.safetensors",
      "b.safetensors",
    ]);
  });

  it("shows one kind when the section asks for one", () => {
    expect(visibleNetworks(merged, options({ filter: "lora" })).map((e) => e.kind)).toEqual([
      "lora",
      "lora",
    ]);
    expect(visibleNetworks(merged, options({ filter: "embeddings" })).map((e) => e.kind)).toEqual([
      "embeddings",
    ]);
  });

  it("searches name, path and description, in either folder", () => {
    expect(visibleNetworks(merged, options({ search: "embed" })).map((e) => e.item.name)).toEqual([
      "c-embed.pt",
    ]);
    expect(visibleNetworks(merged, options({ search: "sub/" })).map((e) => e.item.name)).toEqual([
      "c-embed.pt",
    ]);
    expect(visibleNetworks(merged, options({ search: "cape" })).map((e) => e.item.name)).toEqual([
      "a-lora.safetensors",
    ]);
  });

  it("ignores case and surrounding space in the search", () => {
    expect(visibleNetworks(merged, options({ search: "  C-EMBED " }))).toHaveLength(1);
  });

  it("applies the filter and the search together", () => {
    expect(visibleNetworks(merged, options({ filter: "lora", search: "embed" }))).toHaveLength(0);
  });

  it("does not disturb the list it was handed", () => {
    const names = merged.map((entry) => entry.item.name);
    visibleNetworks(merged, options({ sort: "mtime" }));
    expect(merged.map((entry) => entry.item.name)).toEqual(names);
  });
});

// ---------------------------------------------------------------------------
// folders
// ---------------------------------------------------------------------------
const TREE_LORA = [
  item({ name: "a.safetensors", rel: "" }),
  item({ name: "style/a.safetensors", rel: "style" }),
  item({ name: "style/anime/x.safetensors", rel: "style/anime" }),
  item({ name: "chars/y.safetensors", rel: "chars" }),
  item({ name: "deep/nested/z.safetensors", rel: "deep/nested" }),
];
const TREE_TI = [item({ name: "e.pt", rel: "" })];
const TREE = mergeNetworks({ lora: TREE_LORA, embeddings: TREE_TI });

function labels(kind: "lora" | "embeddings", rel: string): string {
  return `${kind}:${rel}`;
}

describe("buildFolderTree", () => {
  it("gives each kind a root, named the way the cards name it", () => {
    const tree = buildFolderTree(TREE);
    expect(tree.map((node) => node.label)).toEqual([KIND_LABEL.lora, KIND_LABEL.embeddings]);
    expect(tree.map((node) => node.rel)).toEqual(["", ""]);
    expect(tree.map((node) => node.depth)).toEqual([0, 0]);
  });

  it("counts only the files sitting directly in a folder", () => {
    const [lora] = buildFolderTree(TREE);
    expect(lora.count).toBe(1);
    const byRel = new Map(flattenFolders([lora]).map((node) => [node.rel, node.count]));
    expect(byRel.get("style")).toBe(1);
    expect(byRel.get("style/anime")).toBe(1);
    expect(byRel.get("chars")).toBe(1);
  });

  it("totals what picking a folder would show, itself and below", () => {
    const [lora] = buildFolderTree(TREE);
    expect(lora.total).toBe(5);
    const byRel = new Map(flattenFolders([lora]).map((node) => [node.rel, node.total]));
    expect(byRel.get("style")).toBe(2);
    expect(byRel.get("style/anime")).toBe(1);
    expect(byRel.get("deep")).toBe(1);
  });

  it("keeps a folder that only leads somewhere, with a count of zero", () => {
    const [lora] = buildFolderTree(TREE);
    const byRel = new Map(flattenFolders([lora]).map((node) => [node.rel, node.count]));
    expect(byRel.get("deep")).toBe(0);
    expect(byRel.get("deep/nested")).toBe(1);
  });

  it("sorts each level by name and deepens one step at a time", () => {
    const [lora] = buildFolderTree(TREE);
    expect(lora.children.map((node) => node.label)).toEqual(["chars", "deep", "style"]);
    expect(flattenFolders([lora]).map((node) => `${node.depth}:${node.rel}`)).toEqual([
      "0:",
      "1:chars",
      "1:deep",
      "2:deep/nested",
      "1:style",
      "2:style/anime",
    ]);
  });

  it("shows one root when the kind filter asks for one", () => {
    expect(buildFolderTree(TREE, "lora").map((node) => node.kind)).toEqual(["lora"]);
    expect(buildFolderTree(TREE, "embeddings").map((node) => node.kind)).toEqual(["embeddings"]);
  });

  it("offers no root for a kind with nothing in it", () => {
    expect(buildFolderTree(mergeNetworks({ lora: TREE_LORA, embeddings: [] }))).toHaveLength(1);
    expect(buildFolderTree([])).toEqual([]);
  });
});

describe("flattenFolders", () => {
  it("hides the children of a folder that is closed", () => {
    const tree = buildFolderTree(TREE, "lora");
    const rows = flattenFolders(tree, (node) => node.rel !== "deep");
    expect(rows.map((node) => node.rel)).toEqual(["", "chars", "deep", "style", "style/anime"]);
  });

  it("hides everything under a closed root", () => {
    const tree = buildFolderTree(TREE, "lora");
    expect(flattenFolders(tree, () => false).map((node) => node.rel)).toEqual([""]);
  });
});

describe("hasFolder", () => {
  const tree = buildFolderTree(TREE, "lora");

  it("recognises a folder that is in the tree", () => {
    expect(hasFolder(tree, { kind: "lora", rel: "style/anime" })).toBe(true);
    expect(hasFolder(tree, { kind: "lora", rel: "" })).toBe(true);
  });

  it("refuses one the kind filter or a rescan has taken away", () => {
    expect(hasFolder(tree, { kind: "embeddings", rel: "" })).toBe(false);
    expect(hasFolder(tree, { kind: "lora", rel: "gone" })).toBe(false);
    expect(hasFolder(tree, null)).toBe(false);
  });

  it("keys a folder by kind and path together", () => {
    expect(folderKey({ kind: "lora", rel: "style" })).toBe(labels("lora", "style"));
  });
});

describe("normalizeFolderSelection", () => {
  it("keeps a selection this build understands", () => {
    expect(normalizeFolderSelection({ kind: "lora", rel: "style/anime" })).toEqual({
      kind: "lora",
      rel: "style/anime",
    });
    expect(normalizeFolderSelection({ kind: "embeddings", rel: "" })).toEqual({
      kind: "embeddings",
      rel: "",
    });
  });

  it("tidies a hand-written path", () => {
    expect(normalizeFolderSelection({ kind: "lora", rel: "\\style\\anime\\" })).toEqual({
      kind: "lora",
      rel: "style/anime",
    });
  });

  it("drops anything else", () => {
    expect(normalizeFolderSelection(null)).toBeNull();
    expect(normalizeFolderSelection("style")).toBeNull();
    expect(normalizeFolderSelection({ kind: "checkpoints", rel: "" })).toBeNull();
  });
});

describe("the folder filter", () => {
  it("shows a folder and everything under it", () => {
    const shown = visibleNetworks(
      TREE,
      options({ folder: { kind: "lora", rel: "style" } }),
    ).map((entry) => entry.item.name);
    expect(shown).toEqual(["style/a.safetensors", "style/anime/x.safetensors"]);
  });

  it("shows a whole branch from a folder holding no files of its own", () => {
    expect(
      visibleNetworks(TREE, options({ folder: { kind: "lora", rel: "deep" } })).map(
        (entry) => entry.item.name,
      ),
    ).toEqual(["deep/nested/z.safetensors"]);
  });

  it("shows the kind's own root, which is the whole shelf", () => {
    const shown = visibleNetworks(TREE, options({ folder: { kind: "lora", rel: "" } })).map(
      (entry) => entry.item.name,
    );
    expect(shown).toHaveLength(5);
    expect(shown).toContain("a.safetensors");
  });

  it("does not take a folder for one whose name only starts the same", () => {
    const near = mergeNetworks({
      lora: [item({ name: "style/a.safetensors", rel: "style" }), item({ name: "styles/b.safetensors", rel: "styles" })],
    });
    expect(
      visibleNetworks(near, options({ folder: { kind: "lora", rel: "style" } })).map(
        (entry) => entry.item.name,
      ),
    ).toEqual(["style/a.safetensors"]);
  });

  it("does not reach across kinds", () => {
    expect(visibleNetworks(TREE, options({ folder: { kind: "embeddings", rel: "" } }))).toHaveLength(
      1,
    );
  });

  it("still applies the search on top of the folder", () => {
    expect(
      visibleNetworks(TREE, options({ folder: { kind: "lora", rel: "style" }, search: "nope" })),
    ).toHaveLength(0);
  });

  it("shows everything when no folder is picked", () => {
    expect(visibleNetworks(TREE, options({ folder: null }))).toHaveLength(6);
  });
});

describe("duplicateStems", () => {
  const duplicates = duplicateStems(TREE);

  it("finds the stems that two files of one kind share", () => {
    const key = stemKey({ kind: "lora", item: TREE_LORA[0] });
    expect(duplicates.get(key)).toEqual(["a.safetensors", "style/a.safetensors"]);
  });

  it("ignores case when deciding two names clash", () => {
    const shouty = mergeNetworks({
      lora: [item({ name: "Foo.safetensors", stem: "Foo" }), item({ name: "sub/foo.safetensors", stem: "foo" })],
    });
    expect(duplicateStems(shouty).size).toBe(1);
  });

  it("leaves a name that only appears once out of the map", () => {
    expect(duplicates.has(stemKey({ kind: "lora", item: TREE_LORA[3] }))).toBe(false);
    expect(duplicates.size).toBe(1);
  });

  it("does not call one name in each folder a clash", () => {
    const across = mergeNetworks({
      lora: [item({ name: "same.safetensors", stem: "same" })],
      embeddings: [item({ name: "same.pt", stem: "same" })],
    });
    expect(duplicateStems(across).size).toBe(0);
  });
});

describe("cardWeight", () => {
  it("takes the weight the file's own sidecar asked for", () => {
    expect(cardWeight(item({ name: "a", preferred_weight: 0.75 }), 1.2)).toBe(0.75);
  });

  it("falls back to the weight box when no sidecar set one", () => {
    expect(cardWeight(item({ name: "a", preferred_weight: null }), 1.2)).toBe(1.2);
  });

  it("keeps a sidecar weight of zero, which is a choice", () => {
    expect(cardWeight(item({ name: "a", preferred_weight: 0 }), 1.2)).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// the bar: what a click selects, and what it writes
// ---------------------------------------------------------------------------
function form(patch: Partial<Fields> = {}): Fields {
  return { ...DEFAULT_FIELDS, ...patch };
}

describe("loraKey", () => {
  it("sees a path, an extension and a case as one name", () => {
    expect(loraKey("style/Foo.safetensors")).toBe("foo");
    expect(loraKey("foo")).toBe("foo");
  });

  it("leaves a name that is only an extension whole", () => {
    expect(loraKey(".safetensors")).toBe(".safetensors");
  });
});

describe("toggleEntry", () => {
  const one = item({ name: "a.safetensors", activation_text: "trigger" });

  it("adds a file that is not held", () => {
    const next = toggleEntry([], loraEntry(one, 0.8));
    expect(next).toEqual([{ name: "a.safetensors", stem: "a", weight: 0.8, activation: "trigger" }]);
  });

  it("takes a file that is held back out", () => {
    const held = [loraEntry(one, 0.8)];
    expect(toggleEntry(held, loraEntry(one, 0.5))).toEqual([]);
  });

  it("takes an embedding out whichever box it was headed for", () => {
    const held = [embeddingEntry(one, false)];
    expect(toggleEntry(held, embeddingEntry(one, true))).toEqual([]);
  });

  it("says which files are held", () => {
    expect(hasEntry([loraEntry(one, 1)], "a.safetensors")).toBe(true);
    expect(hasEntry([], "a.safetensors")).toBe(false);
  });
});

describe("applyNetworks", () => {
  const loras = [{ name: "a.safetensors", stem: "a", weight: 0.8 }];

  it("appends a tag at the weight the bar is showing", () => {
    const out = applyNetworks(form({ prompt: "a cat", loras }));
    expect(out.prompt).toBe("a cat <lora:a:0.8>");
  });

  it("writes the tag alone into an empty prompt", () => {
    expect(applyNetworks(form({ loras })).prompt).toBe("<lora:a:0.8>");
  });

  it("wins over a tag for the same file typed by hand", () => {
    const out = applyNetworks(form({ prompt: "a cat <lora:A.safetensors:0.2>, dusk", loras }));
    expect(out.prompt).toBe("a cat, dusk <lora:a:0.8>");
  });

  it("leaves a tag the bar does not hold exactly where it is", () => {
    const out = applyNetworks(form({ prompt: "a cat <lora:other:0.3>", loras }));
    expect(out.prompt).toBe("a cat <lora:other:0.3> <lora:a:0.8>");
  });

  it("puts the two sidecar texts in their own boxes", () => {
    const out = applyNetworks(
      form({
        prompt: "a cat",
        negative_prompt: "blurry",
        loras: [{ ...loras[0], activation: "trigger", negative: "bad hands" }],
      }),
    );
    expect(out.prompt).toBe("a cat <lora:a:0.8>, trigger");
    expect(out.negative_prompt).toBe("blurry, bad hands");
  });

  it("does not repeat a trigger word the prompt already has", () => {
    const out = applyNetworks(
      form({ prompt: "a cat, trigger", loras: [{ ...loras[0], activation: "trigger" }] }),
    );
    expect(out.prompt).toBe("a cat, trigger <lora:a:0.8>");
  });

  it("sends an embedding to the box its click chose", () => {
    const out = applyNetworks(
      form({
        prompt: "a cat",
        negative_prompt: "blurry",
        embeddings: [
          { name: "good.pt", stem: "good", negative: false },
          { name: "bad.pt", stem: "bad", negative: true },
        ],
      }),
    );
    expect(out.prompt).toBe("a cat, good");
    expect(out.negative_prompt).toBe("blurry, bad");
  });

  it("leaves the hires pair alone while it is empty", () => {
    const out = applyNetworks(form({ prompt: "a cat", loras }));
    expect(out.hr_prompt).toBeUndefined();
    expect(out.hr_negative_prompt).toBeUndefined();
  });

  it("writes the same tags into a hires prompt that has text", () => {
    const out = applyNetworks(form({ prompt: "a cat", hr_prompt: "a cat, sharp", loras }));
    expect(out.hr_prompt).toBe("a cat, sharp <lora:a:0.8>");
  });

  it("changes nothing at all with an empty bar", () => {
    const out = applyNetworks(form({ prompt: "a cat <lora:a:0.2>" }));
    expect(out.prompt).toBe("a cat <lora:a:0.2>");
  });
});

describe("splitLoraTags", () => {
  it("lifts a tag out of the prompt and into an entry", () => {
    const out = splitLoraTags("a cat <lora:style/foo.safetensors:0.6>, dusk");
    expect(out.prompt).toBe("a cat, dusk");
    expect(out.loras).toEqual([
      { name: "style/foo.safetensors", stem: "foo", weight: 0.6 },
    ]);
  });

  it("reads a bare tag as weight 1 and keeps only the first number", () => {
    expect(splitLoraTags("<lora:foo>").loras[0].weight).toBe(1);
    expect(splitLoraTags("<lora:foo:0.4:0.2>").loras[0].weight).toBe(0.4);
  });

  it("keeps one entry for a file named twice", () => {
    const out = splitLoraTags("<lora:foo:0.4> and <lora:FOO:0.9>");
    expect(out.loras).toHaveLength(1);
    expect(out.prompt).toBe("and");
  });

  it("leaves a prompt with no tags exactly as it was", () => {
    expect(splitLoraTags("a cat,  dusk")).toEqual({ prompt: "a cat,  dusk", loras: [] });
  });
});

describe("isMissing", () => {
  const have = [
    item({ name: "style/detail_slider.safetensors" }),
    item({ name: "Cape.safetensors" }),
  ];
  const entry = (stem: string) => ({ name: stem, stem });

  it("is false for a file in the catalogue, whatever its spelling", () => {
    expect(isMissing(entry("detail_slider"), have)).toBe(false);
    expect(isMissing(entry("CAPE"), have)).toBe(false);
    expect(
      isMissing({ name: "style/detail_slider.safetensors", stem: "detail_slider" }, have),
    ).toBe(false);
  });

  it("is true for a name the catalogue lacks", () => {
    expect(isMissing(entry("someone_elses_lora"), have)).toBe(true);
    expect(isMissing(entry("someone_elses_lora"), [])).toBe(true);
  });

  it("says nothing until the catalogue has loaded", () => {
    expect(isMissing(entry("anything"), null)).toBe(false);
  });
});

describe("splitMissing", () => {
  const have = [item({ name: "a.safetensors" })];
  const bar = [
    { name: "a.safetensors", stem: "a", weight: 1 },
    { name: "gone", stem: "gone", weight: 0.5 },
  ];

  it("keeps what is installed and sets the rest aside, in order", () => {
    const { kept, missing } = splitMissing(bar, have);
    expect(kept.map((entry) => entry.stem)).toEqual(["a"]);
    expect(missing.map((entry) => entry.stem)).toEqual(["gone"]);
  });

  it("keeps everything while the catalogue is unknown", () => {
    expect(splitMissing(bar, null)).toEqual({ kept: bar, missing: [] });
  });
});

describe("cardWeight priority", () => {
  const withSidecar = item({ name: "Style/Foo.safetensors", preferred_weight: 0.7 });
  const without = item({ name: "bar.safetensors", preferred_weight: null });

  it("uses the user default first, found by folded stem", () => {
    expect(cardWeight(withSidecar, 1, { foo: 0.4 })).toBe(0.4);
    expect(cardWeight(without, 1.1, { bar: 0.9 })).toBe(0.9);
  });

  it("then the sidecar weight, then the configured multiplier", () => {
    expect(cardWeight(withSidecar, 1, {})).toBe(0.7);
    expect(cardWeight(withSidecar, 1)).toBe(0.7);
    expect(cardWeight(without, 1.2, { other: 2 })).toBe(1.2);
  });

  it("ignores a default that is not a number", () => {
    expect(cardWeight(without, 1, { bar: Number.NaN })).toBe(1);
  });
});

describe("normalizeThumb", () => {
  it("lands anything unknown on the small size", () => {
    expect(normalizeThumb("m")).toBe("m");
    expect(normalizeThumb("l")).toBe("l");
    expect(normalizeThumb("xl")).toBe("s");
    expect(normalizeThumb(null)).toBe("s");
  });
});

describe("hoverPosition", () => {
  const view = { width: 1000, height: 800 };

  it("puts the picture to the right of the cursor, centred on it", () => {
    expect(hoverPosition({ x: 100, y: 400 }, view)).toEqual({ left: 116, top: 240 });
  });

  it("flips to the left when the right side would leave the window", () => {
    expect(hoverPosition({ x: 900, y: 400 }, view).left).toBe(900 - 16 - 320);
  });

  it("stays inside the window at every edge", () => {
    expect(hoverPosition({ x: 100, y: 10 }, view).top).toBe(0);
    expect(hoverPosition({ x: 100, y: 790 }, view).top).toBe(800 - 320);
    expect(hoverPosition({ x: 5, y: 400 }, { width: 340, height: 800 }).left).toBe(20);
  });

  it("pins to the origin when the window is smaller than the picture", () => {
    expect(hoverPosition({ x: 50, y: 50 }, { width: 200, height: 200 })).toEqual({
      left: 0,
      top: 0,
    });
  });
});
