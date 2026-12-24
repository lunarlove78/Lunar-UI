/**
 * The completion popup that hangs off the caret in a prompt box.
 *
 * The logic that decides *what* to write lives in `lib/tagcomplete.ts`; this
 * file is the parts that need a DOM: where the caret actually is on screen,
 * which row is selected, and the keys the list claims while it is open -- Tab
 * and Enter accept, the arrows walk, Escape closes. The one exception is the
 * "add to my tags" row: only Tab takes it, and Enter closes the list and stays
 * the textarea's new line.
 *
 * Every route it uses is optional. On a server that has not got them the
 * popup simply never opens, the way the token counter hides itself.
 */

import type { JSX } from "preact";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import { MISSING, api, type TagItem } from "../lib/api";
import { flashLabel, settingValue } from "../lib/store";
import {
  DEFAULT_TAG_SETTINGS,
  applyCompletion,
  isCompleteWord,
  matchedLength,
  shortCount,
  tokenAt,
  type TagSettings,
} from "../lib/tagcomplete";

/** The list only opens for typing: this long after the last keystroke it stays shut. */
const TYPED_WINDOW_MS = 2000;

/** The key a quick-add confirmation flashes under. */
export const TAGADD_FLASH = "tag-added";

// ---------------------------------------------------------------------------
// settings
// ---------------------------------------------------------------------------
function flag(key: string, fallback: boolean): boolean {
  const value = settingValue(`tagcomplete.${key}`);
  return typeof value === "boolean" ? value : fallback;
}

function number(key: string, fallback: number): number {
  const value = settingValue(`tagcomplete.${key}`);
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function text(key: string, fallback: string): string {
  const value = settingValue(`tagcomplete.${key}`);
  return typeof value === "string" ? value : fallback;
}

function tagSettings(): TagSettings {
  return {
    replaceUnderscores: flag("replace_underscores", DEFAULT_TAG_SETTINGS.replaceUnderscores),
    underscoreExclusions: text("underscore_exclusions", ""),
    escapeParentheses: flag("escape_parentheses", DEFAULT_TAG_SETTINGS.escapeParentheses),
    appendComma: flag("append_comma", DEFAULT_TAG_SETTINGS.appendComma),
    appendSpace: flag("append_space", DEFAULT_TAG_SETTINGS.appendSpace),
  };
}

// ---------------------------------------------------------------------------
// where the caret is, in pixels
//
// A textarea will not say, so the usual trick: a hidden div wearing the same
// type and width, filled with the text up to the caret, and a marker measured
// inside it.
// ---------------------------------------------------------------------------
const MIRRORED = [
  "fontFamily",
  "fontSize",
  "fontWeight",
  "fontStyle",
  "letterSpacing",
  "lineHeight",
  "textTransform",
  "wordSpacing",
  "textIndent",
  "paddingTop",
  "paddingRight",
  "paddingBottom",
  "paddingLeft",
  "borderTopWidth",
  "borderRightWidth",
  "borderBottomWidth",
  "borderLeftWidth",
  "boxSizing",
] as const;

interface Point {
  left: number;
  top: number;
  line: number;
}

function caretPoint(box: HTMLTextAreaElement, caret: number): Point {
  const style = getComputedStyle(box);
  const line = parseFloat(style.lineHeight) || parseFloat(style.fontSize) * 1.4;

  const mirror = document.createElement("div");
  for (const property of MIRRORED) {
    mirror.style[property] = style[property];
  }
  mirror.style.position = "absolute";
  mirror.style.visibility = "hidden";
  mirror.style.whiteSpace = "pre-wrap";
  mirror.style.overflowWrap = "break-word";
  mirror.style.width = `${box.clientWidth}px`;
  mirror.style.top = "0";
  mirror.style.left = "-9999px";
  mirror.textContent = box.value.slice(0, caret);

  const marker = document.createElement("span");
  marker.textContent = "​";
  mirror.appendChild(marker);
  document.body.appendChild(mirror);
  const left = marker.offsetLeft;
  const top = marker.offsetTop;
  mirror.remove();

  return { left, top: top - box.scrollTop, line };
}

// ---------------------------------------------------------------------------
// the popup
// ---------------------------------------------------------------------------
/** Rows are 20px and the panel pads 5px: enough to know which way to open. */
const ROW = 20;
const PAD = 10;
const WIDTH = 296;

interface Query {
  word: string;
  items: TagItem[];
  /** the query is long enough to be worth adding, but nothing matched */
  addable: boolean;
}

export interface TagCompleteBinding {
  ref: (element: HTMLTextAreaElement | null) => void;
  onInput: () => void;
  onKeyDown: (event: JSX.TargetedKeyboardEvent<HTMLTextAreaElement>) => void;
  onKeyUp: (event: JSX.TargetedKeyboardEvent<HTMLTextAreaElement>) => void;
  onClick: () => void;
  onBlur: () => void;
  onScroll: () => void;
}

export interface TagComplete {
  bind: TagCompleteBinding;
  popup: JSX.Element | null;
}

/**
 * Wire completion into one textarea.
 *
 * `write` is how the caller puts text back where it came from -- `setField`
 * for the prompt boxes -- so the signals stay the single source of truth and
 * the caret is set on the element directly, before Preact diffs the value in.
 */
export function useTagComplete(write: (value: string) => void): TagComplete {
  const box = useRef<HTMLTextAreaElement | null>(null);
  const [query, setQuery] = useState<Query | null>(null);
  const [point, setPoint] = useState<Point | null>(null);
  const [active, setActive] = useState(0);

  const supported = useRef(true);
  const timer = useRef<ReturnType<typeof setTimeout>>();
  const inflight = useRef<AbortController | null>(null);
  const lastTyped = useRef(0);
  const settings = tagSettings();

  const close = useCallback(() => {
    clearTimeout(timer.current);
    inflight.current?.abort();
    inflight.current = null;
    setQuery(null);
    setPoint(null);
    setActive(0);
  }, []);

  useEffect(() => close, [close]);

  /** Look at the caret and, after the delay, ask the server about it. */
  const probe = useCallback(() => {
    const element = box.current;
    if (!element || !supported.current || !flag("enabled", true)) return close();
    // clicks, arrows and focus never open it; only recent typing does
    if (Date.now() - lastTyped.current >= TYPED_WINDOW_MS) return close();

    const caret = element.selectionStart ?? 0;
    if ((element.selectionEnd ?? caret) !== caret) return close();
    const token = tokenAt(element.value, caret);
    const least = Math.max(1, number("min_chars", 2));
    if (token === null || token.text.trim().length < least) return close();

    const word = token.text.trim();
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      inflight.current?.abort();
      const controller = new AbortController();
      inflight.current = controller;
      void (async () => {
        try {
          const found = await api.tagSearch(
            word,
            Math.max(1, number("max_results", 5)),
            controller.signal,
          );
          if (controller.signal.aborted) return;
          if (found === MISSING) {
            supported.current = false;
            close();
            return;
          }
          const items = found.items ?? [];
          // the word is already finished, or the typing was too long ago
          if (isCompleteWord(word, items) || Date.now() - lastTyped.current >= TYPED_WINDOW_MS) {
            close();
            return;
          }
          if (!items.length && word.length < 2) {
            close();
            return;
          }
          setQuery({ word, items, addable: !items.length });
          setActive(0);
          setPoint(caretPoint(element, caret));
        } catch {
          /* a completion list is never worth an error */
        }
      })();
    }, Math.max(0, number("delay_ms", 100)));
  }, [close]);

  const accept = useCallback(
    (item: TagItem) => {
      const element = box.current;
      if (!element) return;
      const caret = element.selectionStart ?? 0;
      const edit = applyCompletion(element.value, caret, item, settings);
      close();
      if (!edit) return;
      write(edit.text);
      element.value = edit.text;
      element.setSelectionRange(edit.start, edit.end);
      void api.tagUsed(item.name).catch(() => undefined);
    },
    [close, settings, write],
  );

  const addToMine = useCallback(
    (tag: string) => {
      if (!tag.trim()) return;
      close();
      void (async () => {
        try {
          const done = await api.addMyTag(tag.trim());
          flashLabel(
            TAGADD_FLASH,
            done === MISSING ? "my tags is not available" : `added ${tag.trim()}`,
          );
        } catch {
          flashLabel(TAGADD_FLASH, "could not add that tag");
        }
      })();
    },
    [close],
  );

  const rows = query ? (query.addable ? 1 : query.items.length) : 0;

  const onKeyDown = useCallback(
    (event: JSX.TargetedKeyboardEvent<HTMLTextAreaElement>) => {
      const element = box.current;

      // Ctrl+Alt+S adds the selection, or the word at the caret, to my tags.
      if ((event.ctrlKey || event.metaKey) && event.altKey && event.key.toLowerCase() === "s") {
        if (!element) return;
        const from = element.selectionStart ?? 0;
        const to = element.selectionEnd ?? from;
        const picked =
          to > from ? element.value.slice(from, to) : (tokenAt(element.value, from)?.text ?? "");
        event.preventDefault();
        event.stopPropagation();
        addToMine(picked);
        return;
      }

      // Ctrl+Up/Down is the app's weight adjust: leave it alone and shut the list.
      if ((event.ctrlKey || event.metaKey) && (event.key === "ArrowUp" || event.key === "ArrowDown")) {
        close();
        return;
      }

      if (!query || !rows) return;

      // Ctrl+Enter is Generate, wherever it is pressed. Get out of its way.
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        close();
        return;
      }

      const take = () => {
        event.preventDefault();
        event.stopPropagation();
      };

      if (event.key === "ArrowDown") {
        take();
        setActive((index) => (index + 1) % rows);
        return;
      }
      if (event.key === "ArrowUp") {
        take();
        setActive((index) => (index - 1 + rows) % rows);
        return;
      }
      if (event.key === "Escape") {
        take();
        close();
        return;
      }
      if (event.key === "Tab") {
        take();
        if (query.addable) addToMine(query.word);
        else accept(query.items[Math.min(active, query.items.length - 1)]);
        return;
      }
      if (event.key === "Enter") {
        // Enter accepts a match, and the list is gone by the next press, so
        // that one is the new line. The add row is Tab's alone: it shows up
        // for any word the lists do not know, and must not eat a new line.
        // Shift+Enter is always the textarea's.
        if (query.addable || event.shiftKey || event.altKey || event.isComposing) {
          close();
          return;
        }
        take();
        accept(query.items[Math.min(active, query.items.length - 1)]);
      }
    },
    [accept, active, addToMine, close, query, rows],
  );

  const onKeyUp = useCallback(
    (event: JSX.TargetedKeyboardEvent<HTMLTextAreaElement>) => {
      // Moving the caret out of the token closes the list; typing re-asks.
      if (event.ctrlKey || event.metaKey) return;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight" || event.key === "Home" || event.key === "End") {
        probe();
      }
    },
    [probe],
  );

  const bind: TagCompleteBinding = {
    ref: (element) => {
      box.current = element;
    },
    onInput: () => {
      lastTyped.current = Date.now();
      probe();
    },
    onKeyDown,
    onKeyUp,
    onClick: probe,
    onBlur: close,
    onScroll: close,
  };

  if (!query || !point || !rows) return { bind, popup: null };

  // Open downwards unless the list would fall out of the box.
  const element = box.current;
  const height = rows * ROW + PAD;
  const below = point.top + point.line + 2;
  const room = element ? element.clientHeight : below + height;
  const flip = below + height > room && point.top > height;
  const top = flip ? Math.max(0, point.top - height - 2) : below;
  // A narrow box (the hires pair) gets a narrower list rather than one that
  // hangs off the side of it.
  const width = element ? Math.max(180, Math.min(WIDTH, element.clientWidth)) : WIDTH;
  const left = element ? Math.max(0, Math.min(point.left, element.clientWidth - width)) : point.left;

  const popup = (
    <div class="tagpop" style={{ left: `${left}px`, top: `${top}px`, width: `${width}px` }}>
      {query.addable ? (
        <button
          type="button"
          class="tagrow tagadd"
          aria-selected={true}
          onMouseDown={(event) => {
            event.preventDefault();
            addToMine(query.word);
          }}
        >
          + add "{query.word}" to my tags
        </button>
      ) : (
        query.items.map((item, index) => (
          <Row
            key={`${item.source}:${item.name}:${item.alias ?? ""}`}
            item={item}
            word={query.word}
            selected={index === active}
            onPick={() => accept(item)}
          />
        ))
      )}
    </div>
  );

  return { bind, popup };
}

/** One line: what it is called, what kind of tag it is, how common it is. */
function Row({
  item,
  word,
  selected,
  onPick,
}: {
  item: TagItem;
  word: string;
  selected: boolean;
  onPick: () => void;
}) {
  const subject = item.alias ?? item.name;
  const lit = matchedLength(item, word);
  const category = typeof item.category === "number" ? item.category : -1;

  return (
    <button
      type="button"
      class="tagrow"
      aria-selected={selected}
      data-src={item.source}
      title={item.replacement ?? item.description ?? item.name}
      onMouseDown={(event) => {
        event.preventDefault();
        onPick();
      }}
    >
      <span class="tagmark" data-cat={category} data-src={item.source} />
      <span class="tagname">
        <b>{subject.slice(0, lit)}</b>
        {subject.slice(lit)}
        {item.alias ? <span class="tagalias"> &rarr; {item.name}</span> : null}
        {item.replacement ? <span class="tagalias"> &rarr; {item.replacement}</span> : null}
      </span>
      <span class="tagcount">
        {item.source === "dict" ? "dict" : shortCount(item.count)}
      </span>
    </button>
  );
}
