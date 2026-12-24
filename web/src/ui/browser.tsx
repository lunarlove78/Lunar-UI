/**
 * Browser as a tab: every picture on the disks you point it at, in one grid.
 *
 * Two columns, the same as the Tagger. The left one is the question in words
 * -- the search box and the tags the index has read -- with the indexed
 * folders folded away under it, since they are set up once and then left. The
 * right one is the answer: a bar of the filters that narrow it, a windowed
 * grid of thumbnails, and the detail of the one you clicked laid over the grid
 * rather than beside it, so the grid never gives up half its width to a pane
 * that is shut most of the time.
 *
 * Nothing here loads a model and nothing here writes to a picture. The
 * send-to buttons are the only controls that touch another tab.
 */

import { signal } from "@preact/signals";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { api, browserFileUrl, browserThumbUrl, type BrowserImage, type BrowserItem } from "../lib/api";
import {
  addBusy,
  addError,
  addPath,
  addRoot,
  checkGone,
  closeDetail,
  columnsFor,
  detail,
  detailBusy,
  ensureRange,
  facetModels,
  facetSources,
  facetTags,
  fullView,
  itemAt,
  loadError,
  moveSelection,
  openDetail,
  openRoot,
  pages,
  paramsLine,
  pollOnce,
  prefs,
  rememberScroll,
  removeRoot,
  rescan,
  resume,
  roots,
  savedScroll,
  selected,
  setPrefs,
  startWatching,
  status,
  statusLine,
  stopWatching,
  TILE_SIZES,
  toggleQueryTerm,
  total,
  unavailable,
  visibleRange,
  type BrowserPrefs,
} from "../lib/browser";
import { reportError, say, urlToDataUrl } from "../lib/store";
import type { SendPayload } from "../lib/send";
import { Accordion, Field, Select } from "./controls";
import { FullView } from "./fullview";
import { folderPickerAvailable } from "../lib/pickfolder";
import { SendButton, openSendMenu } from "./sendmenu";

/** The gap between tiles, in CSS pixels. Matches --browser-gap in styles.css. */
const GAP = 6;
/** Rows kept alive above and below the window, so a flick does not show holes. */
const OVERSCAN = 2;
const DEBOUNCE = 250;

const SORTS: { id: BrowserPrefs["sort"]; label: string }[] = [
  { id: "newest", label: "Newest" },
  { id: "oldest", label: "Oldest" },
  { id: "name", label: "Name" },
];

// ---------------------------------------------------------------------------
// the left column
// ---------------------------------------------------------------------------
function Roots() {
  const list = roots.value;
  if (!list.length) {
    return <p class="hint">No folders indexed yet. Paste one below.</p>;
  }
  return (
    <div class="browserroots">
      {list.map((root) => (
        <div key={root.id} class="browserroot" data-bad={root.state === "error" ? "true" : undefined}>
          <span class="path mono" title={root.path}>
            {root.path}
          </span>
          <span class="count">{root.count.toLocaleString()}</span>
          <button
            type="button"
            class="btn small"
            title="Show this folder in the file manager"
            onClick={() => void openRoot(root.id)}
          >
            Open
          </button>
          <button type="button" class="btn small" onClick={() => void rescan(root.id)}>
            Rescan
          </button>
          <button type="button" class="btn small" onClick={() => void removeRoot(root.id)}>
            Remove
          </button>
          {root.state !== "idle" ? <span class="state">{root.state}</span> : null}
          {root.error ? <span class="state bad">{root.error}</span> : null}
        </div>
      ))}
    </div>
  );
}

export function BrowserPanel() {
  // The box holds what is being typed; the search itself follows a quarter of
  // a second later, so a long word is one request rather than ten.
  const [draft, setDraft] = useState(prefs.value.query);
  useEffect(() => {
    if (draft === prefs.value.query) return;
    const handle = setTimeout(() => setPrefs({ query: draft }), DEBOUNCE);
    return () => clearTimeout(handle);
  }, [draft]);

  // Typing in the box and clicking a tag both write the search; the box has
  // to follow the second, or it would show a query that is no longer the one.
  useEffect(() => {
    setDraft(prefs.value.query);
  }, [prefs.value.query]);

  const current = prefs.value;
  const line = statusLine(status.value);
  const [tagFilter, setTagFilter] = useState("");
  const inQuery = current.query
    .split(",")
    .map((word) => word.trim().toLowerCase())
    .filter(Boolean);
  const wantedTag = tagFilter.trim().toLowerCase();
  const tags = wantedTag
    ? facetTags.value.filter((tag) => tag.value.includes(wantedTag))
    : facetTags.value;

  if (unavailable.value) {
    return (
      <div class="panel">
        <p class="empty-note">
          This build of the server has no image browser route yet, so there is nothing to list.
        </p>
      </div>
    );
  }

  return (
    <div class="panel">
      <Field label="Search">
        <input
          type="search"
          aria-label="Search"
          placeholder="Prompt, tag, file name or model"
          title="Parts of words match too: hous finds lighthouse"
          spellcheck={false}
          value={draft}
          onInput={(event) => setDraft((event.currentTarget as HTMLInputElement).value)}
        />
      </Field>

      {facetTags.value.length ? (
        <Field label={`Tags (${facetTags.value.length.toLocaleString()})`}>
          <input
            type="search"
            aria-label="Filter the tag list"
            placeholder="Filter tags"
            spellcheck={false}
            value={tagFilter}
            onInput={(event) => setTagFilter((event.currentTarget as HTMLInputElement).value)}
          />
          {/* names and counts as plain rows: a click puts the tag in the
              search, and a second click takes it back out */}
          <div class="browsertags">
            {tags.map((tag) => (
              <button
                key={tag.value}
                type="button"
                aria-pressed={inQuery.includes(tag.value)}
                onClick={() => setPrefs({ query: toggleQueryTerm(current.query, tag.value) })}
              >
                <span class="tagname">{tag.value}</span>
                <span class="count">{tag.count.toLocaleString()}</span>
              </button>
            ))}
            {!tags.length ? <p class="hint">No tag matches that.</p> : null}
          </div>
        </Field>
      ) : null}

      <Accordion name="Folders" note={line}>
        <Roots />

        <div class="browseradd">
          <input
            type="text"
            aria-label="Folder to index"
            placeholder="Paste a folder path"
            spellcheck={false}
            value={addPath.value}
            onInput={(event) => (addPath.value = (event.currentTarget as HTMLInputElement).value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") void addRoot();
            }}
          />
          <button type="button" class="btn" disabled={addBusy.value} onClick={() => void addRoot()}>
            Add
          </button>
        </div>
        {addError.value ? (
          <div class="hint" data-bad="true">
            {addError.value}
          </div>
        ) : null}

        <div class="browserstatus">
          <span>{line}</span>
          <button type="button" class="btn small" onClick={() => void rescan(null)}>
            Rescan all
          </button>
        </div>
      </Accordion>
      {loadError.value ? (
        <div class="hint" data-bad="true">
          {loadError.value}
        </div>
      ) : null}
    </div>
  );
}

// ---------------------------------------------------------------------------
// the detail, laid over the grid
// ---------------------------------------------------------------------------

/**
 * One indexed picture, described for the Send menu. The file is fetched into a
 * data URL so the source survives the file moving, and only once a destination
 * has been picked. The seed travels with the rest: a picture picked out of the
 * browser is one you want to make again, and reproducing it is the whole reason
 * for coming here.
 */
function sendPayload(image: BrowserImage): SendPayload {
  return {
    image: async () => ({
      dataUrl: await urlToDataUrl(browserFileUrl(image.id)),
      name: image.name,
    }),
    params: image.params ? async () => image.params ?? undefined : undefined,
    infotext: image.infotext ?? undefined,
    source: "browser",
    keepSeed: true,
    batch: { prompt: image.prompt, seed: image.seed },
  };
}

/**
 * Show the file in the host's file manager. A refusal is said out loud, the
 * way the output panel's own Open folder does it: remote browsers are turned
 * away by the route, and a dead-looking button is worse than a reason.
 */
async function openFolder(image: BrowserImage): Promise<void> {
  try {
    await api.browserOpen(image.id);
  } catch (error) {
    reportError(error);
  }
}

/** Copy the picture into Lunar's templates folder, which the Folder filter lists. */
async function saveTemplate(id: number): Promise<void> {
  try {
    const { name } = await api.browserSaveTemplate(id);
    say("info", `${name} saved to the templates folder`);
    await pollOnce();
  } catch (error) {
    reportError(error);
  }
}

function copyPrompt(image: BrowserImage): void {
  navigator.clipboard
    .writeText(image.prompt)
    .then(() => say("info", "prompt copied"))
    .catch(() => say("warn", "the browser refused clipboard access"));
}

function Detail({ image }: { image: BrowserImage }) {
  return (
    <div class="browserdetail">
      <div class="head">
        <span class="name mono" title={image.path}>
          {image.name}
        </span>
        <span class="src">{image.source}</span>
        <button type="button" class="btn small" onClick={closeDetail}>
          Close
        </button>
      </div>

      <div class="shot">
        <img
          src={browserFileUrl(image.id)}
          alt={image.name}
          decoding="async"
          title="Click for full screen"
          onClick={() => (fullView.value = true)}
        />
      </div>

      <div class="meta">
        <div class="line mono">{paramsLine(image)}</div>
        {image.prompt ? <p class="prompt">{image.prompt}</p> : null}
        {image.negative ? (
          <p class="prompt neg">
            <span class="label">Negative</span>
            {image.negative}
          </p>
        ) : null}
        {image.tags ? (
          <p class="prompt">
            <span class="label">Tags</span>
            {image.tags}
          </p>
        ) : null}
        <div class="line mono path" title={image.path}>
          {image.path}
        </div>
      </div>

      <div class="acts">
        <button type="button" class="btn" onClick={() => (fullView.value = true)}>
          Full screen
        </button>
        <SendButton payload={sendPayload(image)} />
        <button
          type="button"
          class="btn"
          disabled={!image.prompt}
          onClick={() => copyPrompt(image)}
        >
          Copy prompt
        </button>
        <button type="button" class="btn" onClick={() => void openFolder(image)}>
          Open folder
        </button>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// the grid
// ---------------------------------------------------------------------------
/** How long to wait before asking for a failed thumbnail again. */
const THUMB_RETRIES = [2000, 8000];

/** One thumbnail. Until a retry works, the tile shows the file's name instead. */
function Thumb({ item }: { item: BrowserItem }) {
  const [tries, setTries] = useState(0);
  const [failed, setFailed] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const live = useRef(true);
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
      if (timer.current !== null) clearTimeout(timer.current);
    };
  }, []);

  const onError = async () => {
    setFailed(true);
    if ((await checkGone(item.id)) || !live.current || tries >= THUMB_RETRIES.length) return;
    timer.current = setTimeout(() => {
      setTries(tries + 1);
      setFailed(false);
    }, THUMB_RETRIES[tries]);
  };

  if (failed) return <span class="noimg">{item.name}</span>;
  const url = browserThumbUrl(item.id, item.mtime);
  return (
    <img
      src={tries ? `${url}${url.includes("?") ? "&" : "?"}try=${tries}` : url}
      alt={item.name}
      loading="lazy"
      decoding="async"
      onError={() => void onError()}
    />
  );
}

export function BrowserView() {
  const host = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [height, setHeight] = useState(0);
  const [scrollTop, setScrollTop] = useState(0);

  // Poll only while this tab is on screen: an index nobody is looking at does
  // not need a request every second and a half.
  useEffect(() => {
    startWatching();
    void resume();
    return stopWatching;
  }, []);

  useEffect(() => {
    const node = host.current;
    if (!node) return;
    const observer = new ResizeObserver(() => {
      setWidth(node.clientWidth);
      setHeight(node.clientHeight);
    });
    observer.observe(node);
    setWidth(node.clientWidth);
    setHeight(node.clientHeight);
    return () => observer.disconnect();
  }, []);

  // Back on the row the grid was left on. Only once the grid has a width: the
  // rows are not their real height before that, and a scroll set against the
  // wrong height lands somewhere else.
  const restored = useRef(false);
  useEffect(() => {
    const node = host.current;
    if (!node || restored.current || !width) return;
    restored.current = true;
    node.scrollTop = savedScroll();
    setScrollTop(node.scrollTop);
  }, [width]);

  const filters = prefs.value;
  const tile = filters.tile;
  // A size kept from the old slider sits between two names: the nearer one
  // reads as chosen, so the row never shows nothing picked.
  const nearest = TILE_SIZES.reduce((best, size) =>
    Math.abs(size.tile - tile) < Math.abs(best.tile - tile) ? size : best,
  );
  const count = total.value;
  const cols = useMemo(() => columnsFor(width, tile, GAP), [width, tile]);
  const window_ = useMemo(
    () =>
      visibleRange({
        scrollTop,
        viewportH: height,
        tile,
        gap: GAP,
        cols,
        total: count,
        overscanRows: OVERSCAN,
      }),
    [scrollTop, height, tile, cols, count],
  );

  useEffect(() => {
    ensureRange(window_.startIndex, window_.endIndex);
  }, [window_.startIndex, window_.endIndex, count]);

  // Arrows walk the grid while a picture is open, and Esc steps back out: out
  // of full screen first, then out of the detail. Only then: with nothing open
  // the keystrokes belong to whatever has the caret, and a caret in a text box
  // keeps its arrows even while a picture is open behind it.
  const open = detail.value;
  const walking = !!open || detailBusy.value;
  useEffect(() => {
    if (!walking) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.altKey || event.metaKey) return;
      const on = event.target as HTMLElement | null;
      if (on && (on.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(on.tagName))) return;
      if (event.key === "Escape") {
        event.preventDefault();
        if (fullView.value) fullView.value = false;
        else closeDetail();
        return;
      }
      const at = selected.value;
      if (at === null) return;
      // Full screen shows one picture and no rows, so only left and right move.
      if (fullView.value && (event.key === "ArrowUp" || event.key === "ArrowDown")) return;
      const next = moveSelection(at, event.key, cols, total.value);
      if (next === at) return;
      event.preventDefault();
      void openDetail(next);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [walking, cols]);

  // The grid follows the selection, so the tile is on screen when the detail
  // is shut again rather than a few hundred rows behind it.
  const at = selected.value;
  useEffect(() => {
    const node = host.current;
    if (!node || at === null || !height) return;
    const top = Math.floor(at / cols) * (tile + GAP);
    if (top < node.scrollTop) node.scrollTop = top;
    else if (top + tile > node.scrollTop + height) node.scrollTop = top + tile - height;
  }, [at, cols, tile, height]);

  const cache = pages.value;
  const tiles = [];
  for (let index = window_.startIndex; index < window_.endIndex; index += 1) {
    const item = itemAt(cache, index);
    if (!item) {
      tiles.push(<div key={`hole-${index}`} class="browsertile empty" />);
      continue;
    }
    tiles.push(
      <button
        key={item.id}
        type="button"
        class="browsertile"
        aria-current={selected.value === index ? "true" : undefined}
        title={item.relpath}
        onClick={() => void openDetail(index)}
        onContextMenu={(event) => {
          event.preventDefault();
          selected.value = index;
          menu.value = { x: event.clientX, y: event.clientY, index, id: item.id };
        }}
      >
        <Thumb key={item.mtime} item={item} />
      </button>,
    );
  }

  return (
    <div class="output browser">
      {/* what narrows the answer sits on the answer: the filters, the order
          and the tile size, on one line over the grid they change */}
      <div class="browserbar">
        <span class="hint tally">
          {count.toLocaleString()} {count === 1 ? "result" : "results"}
        </span>
        <Select
          label="Folder"
          value={String(filters.root)}
          options={[
            { id: "0", label: "All folders" },
            ...roots.value.map((root) => ({ id: String(root.id), label: root.path })),
          ]}
          onChange={(value) => setPrefs({ root: Number(value) || 0 })}
        />
        <Select
          label="Source"
          value={filters.source}
          options={[
            { id: "", label: "Any source" },
            ...facetSources.value.map((facet) => ({
              id: facet.value,
              label: `${facet.value} (${facet.count})`,
            })),
          ]}
          onChange={(value) => setPrefs({ source: value })}
        />
        <Select
          label="Model"
          value={filters.model}
          options={[
            { id: "", label: "Any model" },
            ...facetModels.value.map((facet) => ({
              id: facet.value,
              label: `${facet.value} (${facet.count})`,
            })),
          ]}
          onChange={(value) => setPrefs({ model: value })}
        />
        <Select
          label="Sort"
          value={filters.sort}
          options={SORTS.map((item) => ({ id: item.id, label: item.label }))}
          onChange={(value) => setPrefs({ sort: value as BrowserPrefs["sort"] })}
        />
        <div class="seg sizes" role="group" aria-label="Thumbnail size">
          {TILE_SIZES.map((size) => (
            <button
              key={size.label}
              type="button"
              class="btn"
              title={size.title}
              aria-pressed={size === nearest}
              onClick={() => setPrefs({ tile: size.tile })}
            >
              {size.label}
            </button>
          ))}
        </div>
      </div>

      <div
        class="browsergrid"
        ref={host}
        onScroll={(event) => {
          const top = (event.currentTarget as HTMLDivElement).scrollTop;
          setScrollTop(top);
          if (restored.current) rememberScroll(top);
        }}
      >
        <div style={{ height: `${window_.padTop}px` }} />
        <div
          class="browserrows"
          style={{ gridTemplateColumns: `repeat(${cols}, ${tile}px)`, gap: `${GAP}px` }}
        >
          {tiles}
        </div>
        <div style={{ height: `${window_.padBottom}px` }} />
      </div>

      {!count && !status.value?.scanning ? (
        <p class="empty-note">
          Nothing matches. Add a folder under Folders on the left, or clear the search.
        </p>
      ) : null}

      {open ? <Detail image={open} /> : null}
      {detailBusy.value && !open ? <div class="hint">Reading...</div> : null}
    </div>
  );
}

/**
 * What the Browser lays over the whole window: the full screen picture and the
 * right-click list. Rendered by the app beside the page rather than inside the
 * grid's panel, because that panel is cut to its chamfer and would cut these
 * off with it.
 */
export function BrowserOverlays() {
  const open = detail.value;
  const shown = menu.value;

  useEffect(() => {
    if (!shown) return;
    const shut = () => (menu.value = null);
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") shut();
    };
    addEventListener("mousedown", shut);
    addEventListener("keydown", key);
    addEventListener("blur", shut);
    addEventListener("wheel", shut, { passive: true });
    return () => {
      removeEventListener("mousedown", shut);
      removeEventListener("keydown", key);
      removeEventListener("blur", shut);
      removeEventListener("wheel", shut);
    };
  }, [shown]);

  // Leaving the tab takes the list with it.
  useEffect(() => () => void (menu.value = null), []);

  return (
    <>
      {open && fullView.value ? (
        <FullView
          src={browserFileUrl(open.id)}
          name={open.name}
          resetKey={String(open.id)}
          onClose={() => (fullView.value = false)}
          caption={
            <>
              {open.name} &nbsp;&middot;&nbsp; &larr; &rarr; to browse &nbsp;&middot;&nbsp; wheel
              to zoom &nbsp;&middot;&nbsp; Esc to close
            </>
          }
          tools={
            <>
              <CleanJpgButton id={open.id} />
              <SendButton class="lbbtn" payload={sendPayload(open)} />
            </>
          }
        />
      ) : null}
      {shown ? <TileMenu menu={shown} onDone={() => (menu.value = null)} /> : null}
    </>
  );
}

// ---------------------------------------------------------------------------
// the right-click menu on a tile
// ---------------------------------------------------------------------------
interface Menu {
  x: number;
  y: number;
  index: number;
  id: number;
}

/** The tile that was right-clicked, and where. One list at a time. */
const menu = signal<Menu | null>(null);

/** The widest and tallest the list gets, so it can be kept on screen. */
const MENU_W = 190;
const MENU_H = 197;

/**
 * Everything the detail pane can do with a picture, without opening it first.
 * The send-to actions need the picture's whole metadata read, which a tile
 * does not carry, so each one fetches it and then makes the same call the
 * detail pane's button makes.
 */
function TileMenu({ menu, onDone }: { menu: Menu; onDone: () => void }) {
  const withImage = (act: (image: BrowserImage) => void | Promise<void>) => () => {
    onDone();
    void api
      .browserImage(menu.id)
      .then(act)
      .catch(reportError);
  };

  const show = (full: boolean) => () => {
    onDone();
    void openDetail(menu.index).then(() => {
      if (full) fullView.value = true;
    });
  };

  const left = Math.max(4, Math.min(menu.x, innerWidth - MENU_W - 4));
  const top = Math.max(4, Math.min(menu.y, innerHeight - MENU_H - 4));

  return (
    <div
      class="ctxmenu"
      role="menu"
      style={{ left: `${left}px`, top: `${top}px`, width: `${MENU_W}px` }}
      // a press inside is a choice, not a click away
      onMouseDown={(event) => event.stopPropagation()}
      onContextMenu={(event) => event.preventDefault()}
    >
      <button type="button" role="menuitem" onClick={show(false)}>
        Open
      </button>
      <button type="button" role="menuitem" onClick={show(true)}>
        Full screen
      </button>
      <button
        type="button"
        role="menuitem"
        onClick={withImage((image) =>
          openSendMenu(sendPayload(image), { x: menu.x, y: menu.y }),
        )}
      >
        Send...
      </button>
      <button
        type="button"
        role="menuitem"
        onClick={() => {
          onDone();
          void saveTemplate(menu.id);
        }}
      >
        Save as template
      </button>
      <button type="button" role="menuitem" onClick={withImage(copyPrompt)}>
        Copy prompt
      </button>
      <button type="button" role="menuitem" onClick={withImage(openFolder)}>
        Open folder
      </button>
    </div>
  );
}

/**
 * Save a metadata-free JPG copy (quality 90) through a "Save as" dialog on
 * the computer running Lunar. Hidden when Lunar is used from another device.
 */
function CleanJpgButton({ id }: { id: number }) {
  const [available, setAvailable] = useState(false);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let active = true;
    void folderPickerAvailable().then((ok) => { if (active) setAvailable(ok); });
    return () => { active = false; };
  }, []);
  if (!available) return null;
  const run = async () => {
    if (busy) return;
    setBusy(true);
    try {
      const { path } = await api.browserCleanJpg(id);
      if (path) say("info", `Saved ${path}`);
    } catch (error) {
      reportError(error);
    } finally {
      setBusy(false);
    }
  };
  return (
    <button type="button" class="lbbtn" disabled={busy}
      title="Save a copy as JPG (quality 90) with all metadata removed" onClick={() => void run()}>
      {busy ? "Saving..." : "Save as JPG"}
    </button>
  );
}
