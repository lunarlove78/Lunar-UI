import { describe, expect, it } from "vitest";
import {
  applyTaggerSnapshot,
  backendsFor,
  buildTaggerSnapshot,
  blockedReasons,
  downloadNote,
  draftsFromConfig,
  EMPTY_DRAFTS,
  formatLines,
  formatReplaceRules,
  formatScore,
  FURRY_MODELS,
  furryFilterNote,
  furryModelOptions,
  keptCount,
  keptLabel,
  lengthLabel,
  mergeConfig,
  mergeDrafts,
  modeBlockedReason,
  modeHasCaption,
  modeHasTags,
  parseLines,
  parseReplaceRules,
  pendingDownloads,
  requestConfig,
  resultLine,
  scanSummary,
  sortedTags,
  startConfirmation,
  type TaggerBatchResult,
  type TaggerConfig,
  type TaggerFurryConfig,
  type TaggerOptions,
  type TaggerScanResult,
  toggleExcluded,
} from "./tagger";

describe("taggerine categories", () => {
  it("takes a category out of the excluded list when it is switched on", () => {
    expect(toggleExcluded(["artist", "lore"], "artist", true)).toEqual(["lore"]);
  });

  it("adds a category once when it is switched off", () => {
    expect(toggleExcluded(["lore"], "meta", false)).toEqual(["lore", "meta"]);
    expect(toggleExcluded(["lore", "meta"], "meta", false)).toEqual(["lore", "meta"]);
  });

  it("gives an old furry preset today's behaviour", () => {
    const merged = mergeConfig(config(), { furry: { threshold: 0.3, model_file: "jtp-3-hydra.safetensors" } });
    expect(merged.furry.threshold).toBe(0.3);
    expect(merged.furry.calibration).toBe("threshold");
    expect(merged.furry.implications).toBe("off");
    expect(merged.furry.exclude_categories).toEqual([]);
    expect(merged.furry.spaces).toBe(false);
    expect(furryFilterNote(merged.furry)).toBe("");
  });

  it("sums up the furry filters for the shut section", () => {
    const furry: TaggerFurryConfig = {
      ...config().furry,
      implications: "inherit",
      exclude_categories: ["meta"],
      exclude_tags: "a, b\nc",
      exclusive_groups: "x y\n\nz w\n",
      spaces: true,
      prefix: "style",
    };
    expect(furryFilterNote(furry)).toBe(
      "inherit, 1 category out, 3 tags out, 2 groups, spaces, prefix",
    );
  });

  it("restores a saved form that predates the backend", () => {
    const merged = mergeConfig(config(), { mode: "taggerine", furry: { threshold: 0.2 } });
    expect(merged.mode).toBe("taggerine");
    expect(merged.taggerine.threshold).toBe(0.4);
    expect(merged.taggerine.exclude_categories).toContain("artist");
  });
});

/** The shape `/api/tagger/options` hands back as `defaults`. */
function config(patch: Partial<TaggerConfig> = {}): TaggerConfig {
  return {
    mode: "anime",
    input_dir: "",
    existing_txt: "overwrite",
    merge_position: "append",
    device: "cuda",
    furry: {
      threshold: 0.4,
      include_rating: true,
      model_file: "jtp-3-hydra.safetensors",
      max_seqlen: 1024,
      calibration: "threshold",
      confidence: 0.5,
      beta: 1,
      precision_floor: 0.1,
      implications: "off",
      exclude_categories: [],
      exclude_tags: "",
      exclusive_groups: "",
      spaces: false,
      prefix: "",
    },
    anime: {
      general_threshold: 0.17,
      character_threshold: 0.27,
      copyright_threshold: 0.24,
      style_threshold: 0.15,
      meta_threshold: 0.17,
      rating_threshold: 0.41,
      include_rating: true,
      exclude_categories: [],
    },
    taggerine: {
      threshold: 0.4,
      artist_threshold: 0.15,
      max_size: 1024,
      exclude_categories: ["artist", "contributor", "invalid", "lore"],
      use_aliases: true,
    },
    caption: {
      caption_type: "Descriptive",
      caption_length: "long",
      extra_options: [],
      name_input: "",
      system_prompt: "You are a helpful image captioner.",
      temperature: 0.6,
      top_p: 0.9,
      max_new_tokens: 256,
      greedy: false,
    },
    combine: { order: "tags_first", separator: "\n\n", caption_as_taglist: false },
    operators: {
      underscores_to_spaces: true,
      lowercase: false,
      dedupe: true,
      sort: "none",
      max_tags: null,
      remove_tags: [],
      remove_regex: false,
      remove_case_sensitive: false,
      replace_rules: [{ find: "", replace: "", regex: false, case_sensitive: false }],
      add_tags_prepend: [],
      add_tags_append: [],
    },
    ...patch,
  };
}

function options(patch: Partial<TaggerOptions> = {}): TaggerOptions {
  return {
    modes: ["furry", "anime", "caption", "furry+caption", "anime+caption"],
    mode_backends: {
      furry: ["furry"],
      anime: ["anime"],
      caption: ["caption"],
      "furry+caption": ["furry", "caption"],
      "anime+caption": ["anime", "caption"],
    },
    existing_txt: ["skip", "overwrite", "merge"],
    sort_modes: ["none", "alpha", "confidence"],
    combine_orders: ["tags_first", "caption_first"],
    image_extensions: [".png", ".jpg"],
    defaults: config(),
    models: {
      furry: {
        repo_id: "RedRocket/JTP-3",
        label: "JTP-3 Hydra",
        size: "~1.6 GB",
        downloaded: false,
        path: "X:\\furry",
        usable: false,
        unusable_reason: "the furry backend needs pyvips",
      },
      anime: {
        repo_id: "pixai-labs/pixai-tagger-v1.0",
        label: "PixAI Tagger",
        size: "~2.5 GB",
        downloaded: true,
        path: "X:\\anime",
        usable: true,
      },
      caption: {
        repo_id: "fancyfeast/llama-joycaption-beta-one-hf-llava",
        label: "JoyCaption",
        size: "~17 GB",
        downloaded: false,
        path: "X:\\caption",
        usable: true,
      },
    },
    caption: {
      model_id: "fancyfeast/llama-joycaption-beta-one-hf-llava",
      types: ["Descriptive"],
      lengths: ["any", "long", "20"],
      extra_options: ["If there is a person/character in the image you must refer to them as {name}."],
      name_option: "If there is a person/character in the image you must refer to them as {name}.",
    },
    ...patch,
  };
}

function scan(patch: Partial<TaggerScanResult> = {}): TaggerScanResult {
  return {
    ok: true,
    count: 3,
    with_txt: 1,
    sample: ["a.png"],
    folders: [{ name: "1_foo", count: 3 }],
    notes: [],
    input_dir: "D:\\sets\\foo",
    ...patch,
  };
}

describe("the line boxes", () => {
  it("drops blanks and trims what is left", () => {
    expect(parseLines("  one \n\n two\n\n\n")).toEqual(["one", "two"]);
  });

  it("reads a comma as a separator, the way a tag list is written", () => {
    expect(parseLines("one, two ,three")).toEqual(["one", "two", "three"]);
    expect(parseLines("one, ,two,")).toEqual(["one", "two"]);
  });

  it("formats a list the way the box takes it back", () => {
    expect(formatLines(["a", "b"])).toBe("a, b");
  });

  it("reads nothing out of an empty box", () => {
    expect(parseLines("")).toEqual([]);
    expect(parseLines("   \n  ")).toEqual([]);
  });

  it("round-trips a list", () => {
    expect(parseLines(formatLines(["a", "b"]))).toEqual(["a", "b"]);
  });

  it("formats a missing list as an empty box", () => {
    expect(formatLines(null)).toBe("");
    expect(formatLines(undefined)).toBe("");
  });
});

describe("replace rules", () => {
  it("splits on the arrow and trims both halves", () => {
    expect(parseReplaceRules("  cat  =>  dog  ", false, false)).toEqual([
      { find: "cat", replace: "dog", regex: false, case_sensitive: false },
    ]);
  });

  it("splits the rules on commas as well as on lines", () => {
    expect(parseReplaceRules("cat => dog, fox => hound", false, false)).toEqual([
      { find: "cat", replace: "dog", regex: false, case_sensitive: false },
      { find: "fox", replace: "hound", regex: false, case_sensitive: false },
    ]);
  });

  it("carries the regex and case flags onto every rule", () => {
    expect(parseReplaceRules("a => b\nc => d", true, true)).toEqual([
      { find: "a", replace: "b", regex: true, case_sensitive: true },
      { find: "c", replace: "d", regex: true, case_sensitive: true },
    ]);
  });

  it("reads a line with no arrow as a removal", () => {
    expect(parseReplaceRules("watermark", false, false)).toEqual([
      { find: "watermark", replace: "", regex: false, case_sensitive: false },
    ]);
  });

  it("drops a rule whose find half is empty, which the server skips anyway", () => {
    expect(parseReplaceRules(" => dog\n=>\ncat => dog", false, false)).toEqual([
      { find: "cat", replace: "dog", regex: false, case_sensitive: false },
    ]);
  });

  it("keeps an arrow inside the replacement on the replacement side", () => {
    expect(parseReplaceRules("a => b => c", false, false)).toEqual([
      { find: "a", replace: "b => c", regex: false, case_sensitive: false },
    ]);
  });

  it("formats rules back into one comma-separated line, leaving out the empty seed rule", () => {
    expect(
      formatReplaceRules([
        { find: "", replace: "", regex: false, case_sensitive: false },
        { find: "cat", replace: "dog", regex: false, case_sensitive: false },
      ]),
    ).toBe("cat => dog");
  });

  it("round-trips through the box", () => {
    const rules = parseReplaceRules("cat => dog\nfox =>", false, false);
    expect(parseReplaceRules(formatReplaceRules(rules), false, false)).toEqual(rules);
  });
});

describe("drafts and the config they build", () => {
  it("seeds the four boxes from a config", () => {
    const seeded = draftsFromConfig(
      config({
        operators: {
          ...config().operators,
          remove_tags: ["blur"],
          add_tags_prepend: ["masterpiece"],
          add_tags_append: ["best quality"],
          replace_rules: [{ find: "cat", replace: "dog", regex: false, case_sensitive: false }],
        },
      }),
    );
    expect(seeded).toEqual({
      replace: "cat => dog",
      remove: "blur",
      prepend: "masterpiece",
      append: "best quality",
    });
  });

  it("folds the boxes back into the body", () => {
    const body = requestConfig(config(), {
      replace: "cat => dog",
      remove: "blur\nblurry",
      prepend: "score_9",
      append: "watermark",
    });
    expect(body.operators.replace_rules).toEqual([
      { find: "cat", replace: "dog", regex: false, case_sensitive: false },
    ]);
    expect(body.operators.remove_tags).toEqual(["blur", "blurry"]);
    expect(body.operators.add_tags_prepend).toEqual(["score_9"]);
    expect(body.operators.add_tags_append).toEqual(["watermark"]);
  });

  it("sends the removal flags on the replace rules too", () => {
    const base = config();
    const body = requestConfig(
      { ...base, operators: { ...base.operators, remove_regex: true, remove_case_sensitive: true } },
      { ...EMPTY_DRAFTS, replace: "a => b" },
    );
    expect(body.operators.replace_rules[0]).toMatchObject({ regex: true, case_sensitive: true });
  });

  it("turns a zero ceiling into null, which is what no ceiling means", () => {
    const base = config();
    const body = requestConfig(
      { ...base, operators: { ...base.operators, max_tags: 0 } },
      EMPTY_DRAFTS,
    );
    expect(body.operators.max_tags).toBeNull();
  });

  it("floors a typed ceiling rather than sending a fraction", () => {
    const base = config();
    const body = requestConfig(
      { ...base, operators: { ...base.operators, max_tags: 12.7 } },
      EMPTY_DRAFTS,
    );
    expect(body.operators.max_tags).toBe(12);
  });

  it("trims the folder, so a pasted path with a stray space still resolves", () => {
    const body = requestConfig(
      config({ input_dir: "  D:\\sets\\foo  " }),
      EMPTY_DRAFTS,
    );
    expect(body.input_dir).toBe("D:\\sets\\foo");
  });

  it("leaves every other section of the config alone", () => {
    const body = requestConfig(config({ mode: "anime+caption" }), EMPTY_DRAFTS);
    expect(body.mode).toBe("anime+caption");
    expect(body.anime).toEqual(config().anime);
    expect(body.caption).toEqual(config().caption);
    expect(body.combine).toEqual(config().combine);
  });
});

describe("modes", () => {
  it("knows which half of a mode is which", () => {
    expect(modeHasCaption("caption")).toBe(true);
    expect(modeHasCaption("anime+caption")).toBe(true);
    expect(modeHasCaption("anime")).toBe(false);
    expect(modeHasTags("caption")).toBe(false);
    expect(modeHasTags("anime+caption")).toBe(true);
  });

  it("reads the backends a mode loads out of the options", () => {
    expect(backendsFor(options(), "anime+caption")).toEqual(["anime", "caption"]);
  });

  it("falls back to splitting the name when the map is missing the mode", () => {
    expect(backendsFor(options({ mode_backends: {} }), "furry+caption")).toEqual([
      "furry",
      "caption",
    ]);
    expect(backendsFor(null, "anime")).toEqual(["anime"]);
  });

  it("blocks every mode that loads an unusable backend, with the server's reason", () => {
    expect(modeBlockedReason(options(), "furry")).toBe("the furry backend needs pyvips");
    expect(modeBlockedReason(options(), "furry+caption")).toBe("the furry backend needs pyvips");
    expect(modeBlockedReason(options(), "anime")).toBeNull();
    expect(modeBlockedReason(options(), "anime+caption")).toBeNull();
  });

  it("says nothing at all before the options have arrived", () => {
    expect(modeBlockedReason(null, "furry")).toBeNull();
  });

  it("falls back to a sentence of its own when the server gives no reason", () => {
    const list = options();
    list.models.anime = { ...list.models.anime, usable: false, unusable_reason: "  " };
    expect(modeBlockedReason(list, "anime")).toBe("the anime model cannot run on this install");
  });

  it("states each blocking reason once, not once per mode it takes out", () => {
    expect(blockedReasons(options())).toEqual(["the furry backend needs pyvips"]);
  });

  it("has nothing to state when every backend can run, or before they are known", () => {
    const list = options();
    list.models.furry = { ...list.models.furry, usable: true, unusable_reason: null };
    expect(blockedReasons(list)).toEqual([]);
    expect(blockedReasons(null)).toEqual([]);
  });

  it("names only the runnable models that still have to be fetched", () => {
    expect(pendingDownloads(options(), "anime").map((m) => m.label)).toEqual([]);
    expect(pendingDownloads(options(), "anime+caption").map((m) => m.label)).toEqual([
      "JoyCaption",
    ]);
    // furry is unusable, so it is a refusal rather than a download
    expect(pendingDownloads(options(), "furry")).toEqual([]);
  });

  it("judges the furry download by the checkpoint the form picked", () => {
    const list = options();
    list.models.furry = {
      ...list.models.furry,
      usable: true,
      downloaded: true,
      models: {
        "jtp-3-hydra.safetensors": { label: "JTP-3 Hydra", size: "~1.6 GB", downloaded: true },
        "hydra-3.5.safetensors": { label: "Hydra 3.5", size: "~1.6 GB", downloaded: false },
      },
    };
    expect(downloadNote(list, "furry", "jtp-3-hydra.safetensors")).toBe("");
    expect(downloadNote(list, "furry", "hydra-3.5.safetensors")).toBe(
      "not downloaded, downloads on first use: Hydra 3.5 ~1.6 GB",
    );
    // a file the server does not list is judged by the backend as a whole
    expect(downloadNote(list, "furry", "mine.safetensors")).toBe("");
    expect(furryModelOptions(list).map((m) => m.label)).toEqual([
      "JTP-3 Hydra",
      "Hydra 3.5, ~1.6 GB download",
    ]);
    expect(furryModelOptions(null)).toEqual(FURRY_MODELS);
  });

  it("writes the download note with each model's size", () => {
    expect(downloadNote(options(), "anime+caption")).toBe(
      "not downloaded, downloads on first use: JoyCaption ~17 GB",
    );
    expect(downloadNote(options(), "anime")).toBe("");
    expect(downloadNote(null, "anime")).toBe("");
  });

  it("labels a numeric caption length as a word count", () => {
    expect(lengthLabel("20")).toBe("20 words");
    expect(lengthLabel("very long")).toBe("very long");
    expect(lengthLabel("any")).toBe("any");
  });
});

describe("the readouts", () => {
  it("sorts tags most confident first without touching the caller's array", () => {
    const tags = [
      { tag: "a", score: 0.2, category: "general" },
      { tag: "b", score: 0.9, category: "general" },
    ];
    expect(sortedTags(tags).map((t) => t.tag)).toEqual(["b", "a"]);
    expect(tags.map((t) => t.tag)).toEqual(["a", "b"]);
  });

  it("shows a score to three places, and a broken one as dashes", () => {
    expect(formatScore(0.98123)).toBe("0.981");
    expect(formatScore(Number.NaN)).toBe("--");
  });

  it("summarises a scan against each existing-txt policy", () => {
    expect(scanSummary(scan(), "skip")).toBe("3 images, 1 already has a .txt, those will be skipped");
    expect(scanSummary(scan({ with_txt: 2 }), "overwrite")).toBe(
      "3 images, 2 already have a .txt, those will be overwritten",
    );
    expect(scanSummary(scan({ with_txt: 2 }), "merge")).toBe(
      "3 images, 2 already have a .txt, those will be merged into",
    );
  });

  it("says so when a scan found nothing, or found nothing tagged", () => {
    expect(scanSummary(scan({ count: 0, with_txt: 0 }), "skip")).toBe(
      "no images found in that folder",
    );
    expect(scanSummary(scan({ with_txt: 0 }), "skip")).toBe("3 images, none with a .txt yet");
  });

  it("counts one image as one image", () => {
    expect(scanSummary(scan({ count: 1, with_txt: 0 }), "skip")).toBe("1 image, none with a .txt yet");
  });

  it("puts the folder and the policy in the confirmation", () => {
    const text = startConfirmation(scan(), "overwrite");
    expect(text).toContain("3 images");
    expect(text).toContain("D:\\sets\\foo");
    expect(text).toContain("beside each image");
    expect(text).toContain("overwrite");
  });

  it("leads the result line with the counts", () => {
    const done: TaggerBatchResult = {
      status: "completed",
      job_id: "abc",
      total: 10,
      written: 8,
      skipped: 1,
      failed: 1,
      errors: [],
      input_dir: "D:\\sets\\foo",
      elapsed: 4,
    };
    expect(resultLine(done)).toBe("done: 8 written, 1 skipped, 1 failed of 10");
    expect(resultLine({ ...done, status: "interrupted" })).toBe(
      "stopped: 8 written, 1 skipped, 1 failed of 10",
    );
  });
});

describe("restoring a saved form", () => {
  it("keeps a saved value the server still declares", () => {
    const merged = mergeConfig(config(), { mode: "anime+caption", merge_position: "prepend" });
    expect(merged.mode).toBe("anime+caption");
    expect(merged.merge_position).toBe("prepend");
  });

  it("merges the nested sections one key at a time", () => {
    const merged = mergeConfig(config(), { anime: { general_threshold: 0.5 } });
    expect(merged.anime.general_threshold).toBe(0.5);
    expect(merged.anime.character_threshold).toBe(0.27);
  });

  it("drops a key the server does not declare", () => {
    const merged = mergeConfig(config(), { nonsense: 1, anime: { nonsense: 1 } });
    expect("nonsense" in merged).toBe(false);
    expect("nonsense" in merged.anime).toBe(false);
  });

  it("falls back to the default when a saved value has the wrong type", () => {
    const merged = mergeConfig(config(), { merge_position: 4, anime: { general_threshold: "hot" } });
    expect(merged.merge_position).toBe("append");
    expect(merged.anime.general_threshold).toBe(0.17);
  });

  it("takes a number where the default is null, and null where it is not", () => {
    expect(mergeConfig(config(), { operators: { max_tags: 20 } }).operators.max_tags).toBe(20);
    expect(mergeConfig(config(), { operators: { sort: null } }).operators.sort).toBeNull();
  });

  it("takes a saved array as it stands", () => {
    const merged = mergeConfig(config(), { anime: { exclude_categories: ["meta"] } });
    expect(merged.anime.exclude_categories).toEqual(["meta"]);
  });

  it("survives junk where the saved form should be", () => {
    expect(mergeConfig(config(), null)).toEqual(config());
    expect(mergeConfig(config(), "nope")).toEqual(config());
    expect(mergeConfig(config(), [1, 2])).toEqual(config());
  });

  it("restores the four boxes, and only those", () => {
    expect(mergeDrafts({ remove: "blur", junk: "x" })).toEqual({
      replace: "",
      remove: "blur",
      prepend: "",
      append: "",
    });
    expect(mergeDrafts(null)).toEqual(EMPTY_DRAFTS);
  });

  it("rewrites a box an older build saved one entry per line", () => {
    const restored = mergeDrafts({
      remove: "blur\nblurry",
      replace: "cat => dog\nfox => hound",
    });
    expect(restored.remove).toBe("blur, blurry");
    expect(restored.replace).toBe("cat => dog, fox => hound");
  });
});

describe("presets", () => {
  it("freezes the form without the folder path", () => {
    const snapshot = buildTaggerSnapshot(
      config({ mode: "furry", input_dir: "D:\sets\foo" }),
      { ...EMPTY_DRAFTS, remove: "blur" },
    );
    expect(snapshot.config.mode).toBe("furry");
    expect("input_dir" in snapshot.config).toBe(false);
    expect(snapshot.drafts.remove).toBe("blur");
  });

  it("applies one over the defaults", () => {
    const applied = applyTaggerSnapshot(
      config(),
      { config: { mode: "furry", existing_txt: "merge" }, drafts: { remove: "blur" } },
    );
    expect(applied.config.mode).toBe("furry");
    expect(applied.config.existing_txt).toBe("merge");
    // A key the preset does not name comes off the server's defaults.
    expect(applied.config.anime.general_threshold).toBe(0.17);
    expect(applied.drafts.remove).toBe("blur");
  });

  it("survives junk where a preset should be", () => {
    const applied = applyTaggerSnapshot(config(), null);
    expect(applied.config).toEqual(config());
    expect(applied.drafts).toEqual(EMPTY_DRAFTS);
  });
});

describe("taggerine kept count", () => {
  const taggerine = {
    threshold: 0.4,
    artist_threshold: 0.15,
    max_size: 1024,
    exclude_categories: ["artist", "lore"],
    use_aliases: true,
  };
  const candidates = [
    { tag: "solo", score: 0.95, category: "general" },
    { tag: "canine", score: 0.5, category: "species" },
    { tag: "hat", score: 0.2, category: "general" },
    { tag: "someone", score: 0.3, category: "artist" },
    { tag: "story", score: 0.9, category: "lore" },
  ];

  it("re-counts the same scores at a new threshold", () => {
    expect(keptCount(candidates, taggerine)).toEqual({ count: 2, atLeast: false });
    expect(keptCount(candidates, { ...taggerine, threshold: 0.1 }).count).toBe(3);
    expect(keptCount(candidates, { ...taggerine, threshold: 0.99 }).count).toBe(0);
  });

  it("follows the categories and the artist threshold", () => {
    const withArtists = { ...taggerine, exclude_categories: ["lore"] };
    expect(keptCount(candidates, withArtists).count).toBe(3);
    expect(keptCount(candidates, { ...withArtists, artist_threshold: 0.5 }).count).toBe(2);
  });

  it("says at least when the threshold is under what the server sent", () => {
    expect(keptCount(candidates, { ...taggerine, threshold: 0.005 }).atLeast).toBe(true);
    // an excluded artist threshold does not matter
    expect(keptCount(candidates, { ...taggerine, artist_threshold: 0 }).atLeast).toBe(false);
    expect(keptLabel({ count: 3, atLeast: true })).toBe("at least 3 tags");
    expect(keptLabel({ count: 1, atLeast: false })).toBe("1 tag");
  });
});
