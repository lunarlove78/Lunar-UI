/**
 * Wildcards: named word lists that `__Name__` in a prompt draws from.
 *
 * One button in the tool row beside the prompt boxes, and a list that drops
 * under it, built like the saved prompts list: one line per wildcard, the name
 * and its words. Pressing a line puts `__Name__` at the caret of the prompt
 * box that was last in use; the tune mark edits it, the cross deletes it, and
 * the plus opens a box at the top of the list to add one.
 *
 * Each line also carries the card's own Seed box. Blank is random: the card
 * draws from each image's seed. A number makes it draw the same words on
 * every image; the dice puts it back to random.
 *
 * The server keeps the lists in config/wildcards.json and reads them itself
 * when it builds a job, so what is shown here is only ever for editing.
 */

import { signal } from "@preact/signals";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import { api, isMissing, type Wildcard } from "../lib/api";
import { fields, promptFocus, reportError, setField } from "../lib/store";
import { cardSeedText, parseCardSeed } from "../lib/wildcardseed";
import { useDismiss } from "./dismiss";
import { Cross, Dice, Plus, Tune } from "./icons";

const wildcards = signal<Wildcard[]>([]);
/** Null until the first read; false when the server has no such route. */
const available = signal<boolean | null>(null);

/** The same rule the server enforces. */
const NAME = /^[A-Za-z0-9_]+$/;

async function load(): Promise<void> {
  try {
    const answer = await api.wildcards();
    if (isMissing(answer)) {
      available.value = false;
      return;
    }
    available.value = true;
    wildcards.value = answer.wildcards;
  } catch (error) {
    reportError(error);
  }
}

async function store(next: Wildcard[]): Promise<boolean> {
  try {
    wildcards.value = (await api.writeWildcards(next)).wildcards;
    return true;
  } catch (error) {
    reportError(error);
    return false;
  }
}

/** Words typed as "red, deep blue, green", blanks dropped. */
export function splitWords(text: string): string[] {
  return text
    .split(",")
    .map((word) => word.trim().replace(/\s+/g, " "))
    .filter(Boolean);
}

/** What is wrong with *name*, or null. `editing` is the name being changed. */
export function nameProblem(name: string, list: Wildcard[], editing: string | null): string | null {
  if (!name) return null;
  if (!NAME.test(name)) return "Letters, digits and _ only";
  const key = name.toLowerCase();
  const clash = list.some(
    (item) => item.name.toLowerCase() === key && item.name.toLowerCase() !== editing?.toLowerCase(),
  );
  return clash ? "That name is taken" : null;
}

/**
 * `__name__` into the prompt box last used, at its caret (or over its
 * selection), and the caret left after it.
 */
function insert(name: string): void {
  const which = promptFocus.value;
  const token = `__${name}__`;
  const text = fields.value[which];
  const box = document.querySelector<HTMLTextAreaElement>(`textarea[data-prompt="${which}"]`);
  const start = box ? box.selectionStart : text.length;
  const end = box ? box.selectionEnd : text.length;
  setField(which, text.slice(0, start) + token + text.slice(end));
  if (!box) return;
  const caret = start + token.length;
  requestAnimationFrame(() => {
    box.focus();
    box.setSelectionRange(caret, caret);
  });
}

function Editor({ item, onDone }: { item: Wildcard | null; onDone: () => void }) {
  const [name, setName] = useState(item?.name ?? "");
  const [words, setWords] = useState(item ? item.words.join(", ") : "");
  const [busy, setBusy] = useState(false);
  const field = useRef<HTMLInputElement>(null);

  useEffect(() => field.current?.focus(), []);

  const clean = name.trim();
  const problem = nameProblem(clean, wildcards.value, item?.name ?? null);
  const list = splitWords(words);
  const ready = !!clean && !problem && list.length > 0 && !busy;

  const commit = async () => {
    if (!ready) return;
    setBusy(true);
    // Editing the name or words keeps the card's seed.
    const entry: Wildcard = { name: clean, words: list, seed: item?.seed ?? null };
    const next = item
      ? wildcards.value.map((other) => (other.name === item.name ? entry : other))
      : [...wildcards.value, entry];
    if (await store(next)) onDone();
    setBusy(false);
  };

  // Ctrl+Enter saves, and goes no further: it is Generate everywhere else.
  const keys = (event: KeyboardEvent) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      event.stopPropagation();
      void commit();
    }
  };

  return (
    <div class="pmedit" onKeyDown={keys}>
      <input
        ref={field}
        aria-label="Wildcard name"
        placeholder="Name, used as __Name__"
        value={name}
        maxLength={64}
        spellcheck={false}
        onInput={(event) => setName((event.currentTarget as HTMLInputElement).value)}
      />
      {problem ? <p class="wcproblem">{problem}</p> : null}
      <textarea
        aria-label="Words"
        placeholder="Words, separated by commas"
        rows={4}
        value={words}
        onInput={(event) => setWords((event.currentTarget as HTMLTextAreaElement).value)}
      />
      <div class="pmeditacts">
        <button type="button" class="btn" disabled={!ready} onClick={() => void commit()}>
          Save
        </button>
        <button type="button" class="btn" onClick={onDone}>
          Cancel
        </button>
      </div>
    </div>
  );
}

/** Seed writes waiting their turn, so each builds on the list the last one stored. */
let seedQueue: Promise<unknown> = Promise.resolve();

/** The card named *name* with its seed set to *seed* (null = random), stored. */
function setSeed(name: string, seed: number | null): Promise<unknown> {
  seedQueue = seedQueue.then(() => {
    // read the list only now: an earlier write in the queue may have changed it
    const current = wildcards.value.find((other) => other.name === name);
    if (!current || (current.seed ?? null) === seed) return;
    return store(wildcards.value.map((other) => (other.name === name ? { ...other, seed } : other)));
  });
  return seedQueue;
}

/**
 * Esc for the seed box being typed in, if any: the popup's Esc handler asks it
 * first, as the handler runs before the box sees the key. True when it undid
 * a draft, so the popup stays open.
 */
let seedEscape: (() => boolean) | null = null;

/**
 * The card's own seed. Typed text is kept while the box has focus and stored
 * on Enter or on leaving it; text that is not a seed puts the box back.
 */
function SeedBox({ item }: { item: Wildcard }) {
  const shown = cardSeedText(item.seed);
  const [text, setText] = useState(shown);

  useEffect(() => setText(shown), [shown]);

  const commit = () => {
    const seed = parseCardSeed(text);
    if (seed === undefined) {
      setText(shown);
      return;
    }
    setText(cardSeedText(seed));
    void setSeed(item.name, seed);
  };

  // what is typed and stored now, for Esc, which is handed out once on focus
  const latest = useRef({ text, shown });
  latest.current = { text, shown };
  const escape = () => {
    if (latest.current.text === latest.current.shown) return false;
    setText(latest.current.shown);
    return true;
  };

  const keys = (event: KeyboardEvent) => {
    if (event.key === "Enter") {
      event.preventDefault();
      event.stopPropagation();
      (event.currentTarget as HTMLInputElement).blur();
    }
  };

  return (
    <input
      class="wcseed"
      type="text"
      inputMode="numeric"
      placeholder="Random"
      title={`Seed for ${item.name}: blank draws per image, a number draws the same words every time`}
      aria-label={`Seed for ${item.name}`}
      spellcheck={false}
      value={text}
      onInput={(event) => setText((event.currentTarget as HTMLInputElement).value)}
      onFocus={() => (seedEscape = escape)}
      onBlur={() => {
        seedEscape = null;
        commit();
      }}
      onKeyDown={keys}
    />
  );
}

function Menu({ onClose, toggle }: { onClose: () => void; toggle: HTMLElement | null }) {
  /** The editor's subject: "new", a wildcard's name, or nothing open. */
  const [editing, setEditing] = useState<string | null>(null);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    void load();
  }, []);

  const backOut = useCallback(() => {
    if (seedEscape?.()) return true;
    if (editing === null) return false;
    setEditing(null);
    return true;
  }, [editing]);
  useDismiss(box, toggle, onClose, backOut);

  const remove = async (item: Wildcard) => {
    if (!confirm(`Delete the wildcard "${item.name}"?`)) return;
    await store(wildcards.value.filter((other) => other.name !== item.name));
  };

  const items = wildcards.value;
  const target = promptFocus.value === "prompt" ? "prompt" : "negative prompt";

  return (
    <div class="pmenu wcmenu" ref={box} role="dialog" aria-label="Wildcards">
      <div class="pmhead">
        <span>Wildcards, into the {target}</span>
        <button
          type="button"
          class="icon-btn"
          title="Add a wildcard"
          aria-label="Add a wildcard"
          aria-pressed={editing === "new"}
          onClick={() => setEditing(editing === "new" ? null : "new")}
        >
          <Plus size={15} />
        </button>
      </div>

      {editing === "new" ? <Editor key="new" item={null} onDone={() => setEditing(null)} /> : null}

      {available.value === false ? (
        <p class="pmempty">Restart Lunar to use wildcards.</p>
      ) : items.length ? (
        <ul class="pmlist">
          {items.map((item) =>
            editing === item.name ? (
              <li key={item.name} class="wcediting">
                <Editor key={item.name} item={item} onDone={() => setEditing(null)} />
              </li>
            ) : (
              <li key={item.name}>
                <button
                  type="button"
                  class="pmpick"
                  title={`Insert __${item.name}__`}
                  onClick={() => insert(item.name)}
                >
                  <span class="wcname">{item.name}</span>
                  <span class="wcwords">{item.words.join(", ")}</span>
                </button>
                <SeedBox item={item} />
                <button
                  type="button"
                  class="icon-btn"
                  title="Back to random"
                  aria-label={`Back to random for ${item.name}`}
                  disabled={item.seed === null || item.seed === undefined}
                  onClick={() => void setSeed(item.name, null)}
                >
                  <Dice size={14} />
                </button>
                <button
                  type="button"
                  class="icon-btn"
                  title={`Edit ${item.name}`}
                  aria-label={`Edit ${item.name}`}
                  onClick={() => setEditing(item.name)}
                >
                  <Tune size={14} />
                </button>
                <button
                  type="button"
                  class="icon-btn pmdel"
                  title={`Delete ${item.name}`}
                  aria-label={`Delete ${item.name}`}
                  onClick={() => void remove(item)}
                >
                  <Cross size={13} />
                </button>
              </li>
            ),
          )}
        </ul>
      ) : available.value && editing === null ? (
        <p class="pmempty">No wildcards yet. Use + to add one.</p>
      ) : null}
    </div>
  );
}

export function WildcardsButton() {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const close = useCallback(() => setOpen(false), []);

  return (
    <span class="wcwrap">
      <button
        ref={button}
        type="button"
        class="btn"
        title="Wildcards: __Name__ in a prompt draws one word per image"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        Wildcards
      </button>
      {open ? <Menu toggle={button.current} onClose={close} /> : null}
    </span>
  );
}
