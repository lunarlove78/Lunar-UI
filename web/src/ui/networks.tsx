/**
 * The extra networks, in a popup under the LORA button on the sub-tab row.
 *
 * Picking a LoRA is something you do while looking at the form, not instead of
 * looking at it, so the browse is a wide sheet that drops over the page and
 * goes away again rather than a tab that takes the column away. Folders on the
 * left, one row per file on the right, and a click puts the file in the bar on
 * the row the button sits on.
 */

import { signal } from "@preact/signals";
import { useCallback, useEffect, useMemo, useRef, useState } from "preact/hooks";
import { api, isMissing, type NetworkItem } from "../lib/api";
import { bytes, when } from "../lib/format";
import {
  baseModels,
  buildFolderTree,
  cardKey,
  cardWeight,
  duplicateStems,
  embeddingEntry,
  flattenFolders,
  folderKey,
  hasEntry,
  hasFolder,
  hoverPosition,
  HOVER_PX,
  KIND_LABEL,
  loraEntry,
  loraKey,
  mergeNetworks,
  NETWORK_KINDS,
  normalizeSort,
  normalizeThumb,
  recentFolders,
  stemKey,
  THUMB_PX,
  THUMB_SIZES,
  toggleEntry,
  visibleNetworks,
  type ThumbSize,
  type FolderNode,
  type FolderSelection,
  type MergedNetwork,
  type NetworkKind,
  type NetworkSort,
} from "../lib/networks";
import { load, save } from "../lib/persist";
import { formatWeight } from "../lib/prompt";
import { recentLoras } from "../lib/recentloras";
import {
  currentModel,
  fields,
  loadLoraDefaults,
  loadModels,
  loadNetworks,
  loraDefaults,
  networkFolder,
  networks,
  promptFocus,
  saveSetting,
  setField,
  setLoraDefault,
  setNetworkFolder,
  settingsValues,
} from "../lib/store";
import { useDismiss } from "./dismiss";
import { IconButton, NumberBox } from "./controls";
import { Caret, Folder, Refresh, Search } from "./icons";

const WEIGHT_KEY = "ui.extra_networks_default_multiplier";

/** The thumbnail being enlarged, and where the pointer is over it. */
const zoom = signal<{ src: string; x: number; y: number } | null>(null);
const setZoom = (value: { src: string; x: number; y: number } | null) => {
  zoom.value = value;
};

/** The phone select's value for the Recent view; no folder key looks like it. */
const RECENT = "recent:";

/** One step of indent per folder level, and where its guide line is drawn. */
const STEP = 12;

function defaultMultiplier(): number {
  const ui = (settingsValues.value as { ui?: { extra_networks_default_multiplier?: number } }).ui;
  const value = ui?.extra_networks_default_multiplier;
  return typeof value === "number" && value > 0 ? value : 1;
}

/** Two letters from the file stem, for a row with no preview image. */
function initials(stem: string): string {
  const words = stem.split(/[\s_\-.]+/).filter(Boolean);
  if (words.length >= 2) return (words[0][0] + words[1][0]).toUpperCase();
  return stem.slice(0, 2).toUpperCase();
}

/**
 * A row puts its file in the bar above the sub-tabs rather than typing into
 * the prompt: the tag is written when the job is sent, so the weight stays
 * editable and a prompt you wrote yourself is never rewritten. Clicking again
 * takes the file back out. An embedding remembers which box had the caret.
 */
function click(kind: NetworkKind, item: NetworkItem, weight: number): void {
  if (kind === "embeddings") {
    const negative = promptFocus.value === "negative_prompt";
    setField("embeddings", toggleEntry(fields.value.embeddings, embeddingEntry(item, negative)));
    return;
  }
  setField("loras", toggleEntry(fields.value.loras, loraEntry(item, weight)));
}

function isOn(entry: MergedNetwork): boolean {
  const held = entry.kind === "lora" ? fields.value.loras : fields.value.embeddings;
  return hasEntry(held, entry.item.name);
}

/**
 * The rows that have to be open for a folder to be on screen: its kind's row
 * and every folder on the way down, but not the folder itself.
 */
function ancestorKeys(selection: FolderSelection): string[] {
  const parts = selection.rel ? selection.rel.split("/") : [];
  if (!parts.length) return [];
  const keys = [folderKey({ kind: selection.kind, rel: "" })];
  for (let depth = 1; depth < parts.length; depth += 1) {
    keys.push(folderKey({ kind: selection.kind, rel: parts.slice(0, depth).join("/") }));
  }
  return keys;
}

/** "Lora / style / anime", for the phone's select and the column's tooltip. */
function folderPath(node: FolderNode): string {
  return node.rel ? `${KIND_LABEL[node.kind]} / ${node.rel.split("/").join(" / ")}` : node.label;
}

/** The kind's own root is the whole shelf, so that is what the row says. */
function rowLabel(node: FolderNode): string {
  return node.depth ? node.label : "All";
}

/** The checkpoint a base-model choice names, by its file name. */
const CHECKPOINT = "ckpt:";
/** Whichever checkpoint is loaded, followed as it changes. */
const LOADED = "loaded";
/** A family the LoRAs name; "family:" alone is the ones nothing could place. */
const FAMILY = "family:";

/** The checkpoint's name with its folder, so two of one name tell apart. */
function checkpointLabel(name: string): string {
  return name.replace(/\\/g, "/").replace(/\.(safetensors|sft|ckpt|pt|pth|bin)$/i, "");
}

/** The folder rel each section was last left on, so switching back returns. */
interface Remembered {
  lora: string;
  embeddings: string;
}

function rememberedFolders(): Remembered {
  const saved = load("netFolderRel", { lora: "", embeddings: "" } as Remembered);
  return {
    lora: typeof saved.lora === "string" ? saved.lora : "",
    embeddings: typeof saved.embeddings === "string" ? saved.embeddings : "",
  };
}

/**
 * One folder tree. Both sections use it, which is the point: a LoRA shelf and
 * an embedding shelf are the same shape, and a reader who has learnt one has
 * learnt the other.
 */
function Tree({
  nodes,
  current,
  isOpen,
  onToggle,
  onSelect,
}: {
  nodes: FolderNode[];
  /** The key of the row in view, or null when something else is showing. */
  current: string | null;
  isOpen: (node: FolderNode) => boolean;
  onToggle: (node: FolderNode) => void;
  onSelect: (node: FolderNode) => void;
}) {
  return (
    <>
      {flattenFolders(nodes, isOpen).map((node) => {
        const key = folderKey(node);
        const open = isOpen(node);
        return (
          <div key={key} class="folderrow" style={{ paddingLeft: node.depth * STEP }}>
            {/* the line that says whose child this is: one hairline down from
                the row above, one stub across to the name */}
            {node.depth ? (
              <span class="fguide" aria-hidden="true" style={{ left: node.depth * STEP - 7 }} />
            ) : null}
            {node.children.length ? (
              <button
                type="button"
                class="twist"
                data-open={open ? "true" : "false"}
                aria-expanded={open}
                aria-label={`${open ? "Collapse" : "Expand"} ${folderPath(node)}`}
                onClick={() => onToggle(node)}
              >
                <Caret size={11} />
              </button>
            ) : (
              <span class="twist" />
            )}
            <button
              type="button"
              class="fname"
              data-depth={Math.min(node.depth, 3)}
              aria-current={current === key}
              title={folderPath(node)}
              onClick={() => onSelect(node)}
            >
              <span class="label">{rowLabel(node)}</span>
              <span class="count">{node.total}</span>
            </button>
          </div>
        );
      })}
    </>
  );
}

/**
 * LoRAs and embeddings in one sheet. Two shelves, but one question -- which
 * name do I want in the prompt -- so one search box, one sort and one list;
 * which shelf is being read is said by the tree you picked a folder in, not by
 * a filter you have to set as well.
 */
function Browse() {
  const lists = networks.value;
  const [search, setSearch] = useState(() => load("netSearch", ""));
  const [sort, setSort] = useState<NetworkSort>(() => normalizeSort(load("netSort", "name")));
  // Which base model the LoRAs are narrowed to: a family the LoRAs name, or
  // one of the checkpoints, standing for its family. Kept across reloads,
  // since it follows the checkpoint you work with rather than this visit.
  const [baseChoice, setBaseChoice] = useState(() => load("loraBase", ""));
  const [checkpointCards, setCheckpointCards] = useState<NetworkItem[]>([]);
  // The embedding shelf is the smaller errand, so it starts rolled up and
  // stays however it was left.
  const [tiOpen, setTiOpen] = useState(() => load("netTIOpen", false));
  const [remembered, setRemembered] = useState<Remembered>(rememberedFolders);
  // Which folders show their children, kept so a shelf you unrolled is still
  // unrolled the next time the popup opens.
  const [opened, setOpened] = useState<Record<string, true>>(() =>
    load("netOpenFolders", {} as Record<string, true>),
  );
  // The popup opens on the LoRAs used last, when there are any: that is where
  // the next one usually is. Any folder, or All, leaves it.
  // A saved search starts out of it: a search reads the selected folder.
  const [recent, setRecent] = useState(() => recentLoras.value.length > 0 && !search.trim());

  // How big the thumbnails are, kept across reloads; and the picture being
  // enlarged under the pointer, if any.
  const [thumb, setThumb] = useState<ThumbSize>(() => normalizeThumb(load("netThumb", "s")));
  const chooseThumb = (value: ThumbSize) => {
    setThumb(value);
    save("netThumb", value);
  };

  useEffect(() => {
    for (const kind of NETWORK_KINDS) {
      if (networks.value[kind] === null) void loadNetworks(kind);
    }
    void loadLoraDefaults();
  }, []);

  // only for their families: the checkpoints are not listed here
  useEffect(() => {
    void api.networks("checkpoints").then((result) => {
      if (result && !isMissing(result)) setCheckpointCards(result.items ?? []);
    });
  }, []);

  const merged = useMemo(() => mergeNetworks(lists), [lists]);
  const families = useMemo(() => baseModels(merged), [merged]);
  // one line per checkpoint, though the same file can sit in two folders
  const placed = checkpointCards.filter(
    (item, index) =>
      item.base_model && checkpointCards.findIndex((other) => other.name === item.name) === index,
  );
  const familyOf = (name: string | undefined) =>
    name ? (checkpointCards.find((item) => item.name === name)?.base_model ?? "") : "";
  const loadedFamily = familyOf(currentModel.value?.name);
  // null is every LoRA; a checkpoint with no known family, or one that has
  // gone, narrows nothing rather than everything
  const base: string | null = baseChoice.startsWith(FAMILY)
    ? baseChoice.slice(FAMILY.length)
    : baseChoice === LOADED
      ? loadedFamily || null
      : baseChoice.startsWith(CHECKPOINT)
        ? familyOf(baseChoice.slice(CHECKPOINT.length)) || null
        : null;
  const chooseBase = (value: string) => {
    setBaseChoice(value);
    save("loraBase", value);
  };

  // The shelf being read is the kind of the folder in view; the trees are
  // built per kind so each section shows only its own folders.
  const saved = networkFolder.value;
  const section: NetworkKind = saved?.kind ?? "lora";
  const trees = useMemo(
    () => ({
      lora: buildFolderTree(merged, "lora"),
      embeddings: buildFolderTree(merged, "embeddings"),
    }),
    [merged],
  );
  const duplicates = useMemo(() => duplicateStems(merged), [merged]);

  // A folder can go away under you: a rescan finds it emptied, or the file was
  // moved. Rather than show nothing, fall back to the whole shelf. An empty
  // tree is not that: it is the first paint, before the lists have arrived,
  // and forgetting the saved folder there would lose it on every reload.
  const tree = trees[section];
  const known = !saved || !tree.length || hasFolder(tree, saved);
  const folder: FolderSelection = { kind: section, rel: known && saved ? saved.rel : "" };
  useEffect(() => {
    if (saved && !known) setNetworkFolder({ kind: section, rel: "" });
  }, [saved, known, section]);

  // The folder in view is never hidden inside a closed parent: on the first
  // paint, and whenever something elsewhere picks a folder, the way down to
  // it is opened. Once, not as a rule, so a parent you then close stays shut.
  const folderId = folderKey(folder);
  useEffect(() => {
    const keys = ancestorKeys(folder);
    if (!keys.length) return;
    setOpened((previous) => {
      const next = { ...previous };
      for (const key of keys) next[key] = true;
      save("netOpenFolders", next);
      return next;
    });
  }, [folderId]);

  const used = recentLoras.value;
  const changed = useMemo(() => recentFolders(lists.lora ?? []), [lists.lora]);
  const hasRecent = used.length > 0 || changed.length > 0;
  const visible = useMemo(() => {
    if (!recent) return visibleNetworks(merged, { filter: section, search, sort, folder, base });
    // the order they were used in is the point of this view, so no sort
    const pool = visibleNetworks(merged, { filter: "lora", search, sort, folder: null, base });
    const byName = new Map(pool.map((entry) => [entry.item.name, entry]));
    return used.map((name) => byName.get(name)).filter((entry) => entry !== undefined);
  }, [merged, section, search, sort, folderId, recent, used, base]);

  // Null in both means the server has no extra-networks route at all, which is
  // a different thing from two empty folders.
  if (NETWORK_KINDS.every((kind) => lists[kind] === null)) {
    return (
      <p class="empty-note">
        This build of the server has no extra-networks route yet, so there is nothing to list.
      </p>
    );
  }

  const rescan = () =>
    void Promise.all([...NETWORK_KINDS.map((kind) => loadNetworks(kind)), loadModels(true)]);

  const isOpen = (node: FolderNode) => Boolean(opened[folderKey(node)]);
  const toggle = (node: FolderNode) =>
    setOpened((previous) => {
      const next = { ...previous };
      const key = folderKey(node);
      if (next[key]) delete next[key];
      else next[key] = true;
      save("netOpenFolders", next);
      return next;
    });

  const select = (next: FolderSelection) => {
    setRecent(false);
    setNetworkFolder(next);
    const kept = { ...remembered, [next.kind]: next.rel };
    setRemembered(kept);
    save("netFolderRel", kept);
  };

  // Rolling the embedding shelf up while one of its folders is in view would
  // leave a list nothing on screen explains, so the LoRA shelf takes it back,
  // at the folder it was last left on.
  const toggleTi = () => {
    const next = !tiOpen;
    setTiOpen(next);
    save("netTIOpen", next);
    if (!next && section === "embeddings") {
      setRecent(false);
      setNetworkFolder({ kind: "lora", rel: remembered.lora });
    }
  };

  const allRows = NETWORK_KINDS.map((kind) => ({ kind, rows: flattenFolders(trees[kind]) }));
  const current = recent ? null : folderId;

  return (
    <div class="netpane">
      {/* A phone has no room for a column beside the list, so both trees
          become one select, indented by depth. */}
      <select
        class="folderpick"
        aria-label="Folder"
        value={recent ? RECENT : folderId}
        onChange={(event) => {
          const value = (event.currentTarget as HTMLSelectElement).value;
          if (value === RECENT) {
            setRecent(true);
            return;
          }
          const node = allRows.flatMap((group) => group.rows).find((row) => folderKey(row) === value);
          if (node) select({ kind: node.kind, rel: node.rel });
        }}
      >
        {hasRecent ? <option value={RECENT}>{`Recent (${used.length})`}</option> : null}
        {allRows.map((group) => (
          <optgroup key={group.kind} label={KIND_LABEL[group.kind]}>
            {group.rows.map((node) => (
              <option key={folderKey(node)} value={folderKey(node)}>
                {`${" ".repeat(node.depth * 2)}${rowLabel(node)} (${node.total})`}
              </option>
            ))}
          </optgroup>
        ))}
      </select>

      <nav class="foldercol" aria-label="Folders">
        {hasRecent ? (
          <div class="folderrow">
            <span class="twist" />
            <button
              type="button"
              class="fname"
              data-depth={0}
              aria-current={recent}
              title="The folders changed last, and the LoRAs sent with your latest jobs"
              onClick={() => setRecent(true)}
            >
              <span class="label">Recent</span>
              <span class="count">{used.length}</span>
            </button>
          </div>
        ) : null}

        <Tree
          nodes={trees.lora}
          current={current}
          isOpen={isOpen}
          onToggle={toggle}
          onSelect={(node) => select({ kind: node.kind, rel: node.rel })}
        />

        {/* the smaller shelf, named in full: "TI" is the list's own shorthand,
            but a section heading has room to say what it is */}
        <button
          type="button"
          class="tisection"
          data-open={tiOpen ? "true" : "false"}
          aria-expanded={tiOpen}
          onClick={toggleTi}
        >
          <Caret size={11} />
          <span>Textual inversions</span>
        </button>
        {tiOpen && !trees.embeddings.length ? (
          <p class="pmempty">None installed.</p>
        ) : null}
        {tiOpen ? (
          <Tree
            nodes={trees.embeddings}
            current={current}
            isOpen={isOpen}
            onToggle={toggle}
            onSelect={(node) => select({ kind: node.kind, rel: node.rel })}
          />
        ) : null}
      </nav>

      <div class="netmain">
        <div class="netbar">
          <div class="search row" style={{ gap: 6 }}>
            <span style={{ color: "var(--dim)", display: "flex" }}>
              <Search size={14} />
            </span>
            <input
              type="search"
              aria-label="Filter files"
              placeholder="Filter files"
              value={search}
              onInput={(event) => {
                const value = (event.currentTarget as HTMLInputElement).value;
                setSearch(value);
                save("netSearch", value);
                // Recent only filters the recent LoRAs; a search should read the folder
                if (value.trim() && recent) setRecent(false);
              }}
            />
          </div>

          <select
            aria-label="Sort by"
            value={sort}
            onChange={(event) => {
              const value = normalizeSort((event.currentTarget as HTMLSelectElement).value);
              setSort(value);
              save("netSort", value);
            }}
          >
            <option value="name">Name</option>
            <option value="mtime">Date</option>
          </select>

          <select
            class="basepick"
            aria-label="Base model"
            title="Show only the LoRAs made for this base model"
            value={baseChoice}
            onChange={(event) => chooseBase((event.currentTarget as HTMLSelectElement).value)}
          >
            <option value="">Any base model</option>
            {families.length ? (
              <optgroup label="Found in the LoRAs">
                {families.map((family) => (
                  <option key={family.name} value={FAMILY + family.name}>
                    {`${family.name || "Unknown"} (${family.count})`}
                  </option>
                ))}
              </optgroup>
            ) : null}
            {placed.length ? (
              <optgroup label="Checkpoints">
                <option value={LOADED}>
                  {loadedFamily ? `Loaded checkpoint (${loadedFamily})` : "Loaded checkpoint"}
                </option>
                {placed.map((item) => (
                  <option key={item.name} value={CHECKPOINT + item.name}>
                    {`${checkpointLabel(item.name)} (${item.base_model})`}
                  </option>
                ))}
              </optgroup>
            ) : null}
          </select>

          {/* The weight a click writes, editable where the clicking happens
              rather than four tabs away. It is the same setting the Settings
              page holds, saved the same way, so the two never disagree. */}
          <label class="netweight">
            <span>Weight</span>
            <NumberBox
              label="Default LoRA weight"
              value={defaultMultiplier()}
              min={0}
              step={0.05}
              onChange={(value) => void saveSetting(WEIGHT_KEY, value)}
            />
          </label>

          <div class="seg thumbseg" role="group" aria-label="Thumbnail size">
            {THUMB_SIZES.map((size) => (
              <button
                key={size}
                type="button"
                class="btn"
                title={`Thumbnails ${THUMB_PX[size]} px`}
                aria-pressed={thumb === size}
                onClick={() => chooseThumb(size)}
              >
                {size.toUpperCase()}
              </button>
            ))}
          </div>

          {/* The list and the worker's own catalogue are two caches of the same
              folders; rescanning one and not the other leaves a file that is
              visible here but unknown to the worker. */}
          <IconButton label="Rescan these folders" onClick={rescan}>
            <Refresh />
          </IconButton>

          <span class="hint">
            {`a click puts the file in the bar; an embedding goes to the ${
              promptFocus.value === "prompt" ? "prompt" : "negative prompt"
            }`}
          </span>
        </div>

        {recent && changed.length ? (
          <div class="newfolders" role="group" aria-label="Recently modified folders">
            {changed.map(({ rel, mtime }) => (
              <button
                key={rel}
                type="button"
                title={`${rel}\nNewest LoRA: ${when(mtime)}`}
                onClick={() => select({ kind: "lora", rel })}
              >
                <Folder size={14} />
                <span class="label">{rel.split("/").pop()}</span>
                <span class="date">{when(mtime)}</span>
              </button>
            ))}
          </div>
        ) : null}

        {!visible.length ? (
          <p class="empty-note">
            {recent && !search.trim()
              ? !used.length
                ? "LoRAs you generate with will show here."
                : "None of the LoRAs used lately are in these folders now."
              : merged.length
                ? base !== null && !search.trim() && section === "lora"
                  ? `No LoRAs here are made for ${base || "an unknown base model"}.`
                  : "Nothing matches that filter."
                : "These folders are empty."}
          </p>
        ) : (
          <div class="netlist" data-thumb={thumb} style={{ "--thumb": `${THUMB_PX[thumb]}px` }}>
            {visible.map((entry) => {
              const item = entry.item;
              const on = isOn(entry);
              const clash = duplicates.get(stemKey(entry));
              const held =
                on && entry.kind === "lora"
                  ? fields.value.loras.find((lora) => lora.name === item.name)
                  : undefined;
              const stored = loraDefaults.value[loraKey(item.stem)];
              const aim = (event: MouseEvent) =>
                item.preview
                  ? setZoom({ src: item.preview, x: event.clientX, y: event.clientY })
                  : undefined;
              return (
                <div key={cardKey(entry)} class="netrow" data-on={on ? "true" : undefined}>
                  <button
                    type="button"
                    class="netpick"
                    aria-pressed={on}
                    // the name in the prompt is the stem, so the row reads by
                    // that; everything the row has no line for -- the size, the
                    // date, a clashing path -- is said here instead
                    title={[
                      item.description || item.stem,
                      `${bytes(item.size)} · ${when(item.mtime)}`,
                      clash?.length ? clash.join("\n") : "",
                    ]
                      .filter(Boolean)
                      .join("\n\n")}
                    onClick={() =>
                      click(
                        entry.kind,
                        item,
                        cardWeight(item, defaultMultiplier(), loraDefaults.value),
                      )
                    }
                  >
                    {on ? <span class="on" aria-hidden="true" /> : null}
                    <span class="netname">
                      <span class="stem">{item.stem}</span>
                      {/* the family it was made for, under the name: the one
                          thing you have to know before clicking */}
                      <span class="meta">{item.base_model ?? ""}</span>
                    </span>
                    <span class="netpic" onMouseEnter={aim} onMouseMove={aim} onMouseLeave={() => setZoom(null)}>
                      {item.preview ? (
                        <img
                          src={item.preview}
                          alt=""
                          loading="lazy"
                          // a borrowed preview can outlive the picture it came from
                          onError={(event) => {
                            (event.currentTarget as HTMLImageElement).style.visibility = "hidden";
                          }}
                        />
                      ) : (
                        <span>{initials(item.stem)}</span>
                      )}
                    </span>
                  </button>
                  {held ? (
                    <span class="netdef">
                      <button
                        type="button"
                        class="btn small"
                        title={`Make ${formatWeight(held.weight)} the weight ${item.stem} goes in with`}
                        onClick={() => void setLoraDefault(item.stem, held.weight)}
                      >
                        Set default
                      </button>
                      <button
                        type="button"
                        class="btn small"
                        disabled={stored === undefined}
                        title="Go back to the file's own weight, or the one in the Weight box"
                        onClick={() => void setLoraDefault(item.stem, null)}
                      >
                        Reset
                      </button>
                      {stored !== undefined ? (
                        <span class="netdefval" title="Default weight">
                          {formatWeight(stored)}
                        </span>
                      ) : null}
                    </span>
                  ) : null}
                </div>
              );
            })}
          </div>
        )}
      </div>

    </div>
  );
}

/**
 * The picture under the pointer, enlarged. Fixed to the window and kept inside
 * it; it never takes the pointer, so it cannot flicker the hover it came from.
 * It is drawn by the button, outside the sheet, because the sheet's chamfer
 * clips everything inside it, a fixed child included.
 */
function Zoom() {
  const at = zoom.value;
  if (!at) return null;
  return (
    <img
      class="netzoom"
      src={at.src}
      alt=""
      style={{
        ...hoverPosition({ x: at.x, y: at.y }, { width: innerWidth, height: innerHeight }),
        width: HOVER_PX,
        height: HOVER_PX,
      }}
    />
  );
}

/**
 * The sheet itself. Fixed rather than absolute, and nearly the window's width:
 * a folder column and a list of names need the room, and the row the button
 * sits on is only as wide as the form's column.
 */
function Sheet({ onClose, toggle }: { onClose: () => void; toggle: HTMLElement | null }) {
  const box = useRef<HTMLDivElement>(null);
  const [top, setTop] = useState(() => toggle?.getBoundingClientRect().bottom ?? 0);

  // The button moves whenever the page does: a narrower window wraps the row,
  // a scroll takes it up. The sheet follows it rather than floating free.
  useEffect(() => {
    const place = () => setTop(toggle?.getBoundingClientRect().bottom ?? 0);
    place();
    addEventListener("resize", place);
    addEventListener("scroll", place, true);
    return () => {
      removeEventListener("resize", place);
      removeEventListener("scroll", place, true);
    };
  }, [toggle]);

  useDismiss(box, toggle, onClose);
  useEffect(() => () => setZoom(null), []);

  return (
    <div class="netpop" ref={box} role="dialog" aria-label="Extra networks" style={{ top: top + 1 }}>
      <Browse />
    </div>
  );
}

export function NetworksButton() {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const close = useCallback(() => setOpen(false), []);

  return (
    <span class="subpopwrap netpopwrap">
      <button
        ref={button}
        type="button"
        class="subpop"
        title="LoRAs and textual inversions"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        LORA
      </button>
      {open ? <Sheet toggle={button.current} onClose={close} /> : null}
      {open ? <Zoom /> : null}
    </span>
  );
}
