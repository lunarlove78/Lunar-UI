/**
 * Prompts: named pieces of prompt text, kept for pasting back in.
 *
 * One button on the sub-tab row, beside LoRA sets, and a list that drops
 * under it over the form. The list is one line per
 * prompt -- the name, and a copy mark beside it -- because that is all it is
 * for: finding the piece you want and taking it. The plus opens a box at the
 * top of the same list to paste or type a new one into.
 *
 * It closes on any press outside it, the way every other list here does.
 */

import { signal } from "@preact/signals";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import { api, isMissing, type SavedPrompt } from "../lib/api";
import { copyText } from "../lib/clipboard";
import { reportError, say } from "../lib/store";
import { useDismiss } from "./dismiss";
import { Copy, Cross, Folder, Plus, Save } from "./icons";
import { IconButton } from "./controls";

export const saved = signal<SavedPrompt[]>([]);
/** Null until the first read; false when the server has no such route. */
const available = signal<boolean | null>(null);

async function load(): Promise<void> {
  try {
    const answer = await api.savedPrompts();
    if (isMissing(answer)) {
      available.value = false;
      return;
    }
    available.value = true;
    saved.value = answer.prompts;
  } catch (error) {
    reportError(error);
  }
}

async function copy(item: SavedPrompt): Promise<void> {
  if (await copyText(item.text)) say("info", `copied ${item.name}`);
  else say("warn", "the browser refused clipboard access");
}

function Editor({ onDone }: { onDone: () => void }) {
  const [name, setName] = useState("");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const field = useRef<HTMLInputElement>(null);

  useEffect(() => field.current?.focus(), []);

  const clean = name.trim();
  const taken = !!clean && saved.value.some((item) => item.name.toLowerCase() === clean.toLowerCase());
  const ready = !!clean && !!text.trim() && !busy;

  const commit = async () => {
    if (!ready) return;
    setBusy(true);
    try {
      const answer = await api.writeSavedPrompt(clean, text);
      saved.value = answer.prompts;
      onDone();
    } catch (error) {
      reportError(error);
    } finally {
      setBusy(false);
    }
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
        aria-label="Name"
        placeholder="Name"
        value={name}
        maxLength={80}
        onInput={(event) => setName((event.currentTarget as HTMLInputElement).value)}
      />
      <textarea
        aria-label="Prompt to save"
        placeholder="Paste or type a prompt"
        rows={5}
        value={text}
        onInput={(event) => setText((event.currentTarget as HTMLTextAreaElement).value)}
      />
      <div class="pmeditacts">
        <button type="button" class="btn" disabled={!ready} onClick={() => void commit()}>
          {taken ? "Overwrite" : "Save"}
        </button>
        <button type="button" class="btn" onClick={onDone}>
          Cancel
        </button>
      </div>
    </div>
  );
}

export function SavedPromptMenu({ onClose, toggle, onPick }: {
  onClose: () => void; toggle: HTMLElement | null; onPick?: (text: string) => void;
}) {
  const [adding, setAdding] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    void load();
  }, []);

  const backOut = useCallback(() => {
    if (!adding) return false;
    setAdding(false);
    return true;
  }, [adding]);
  useDismiss(box, toggle, onClose, backOut);

  const remove = async (item: SavedPrompt) => {
    if (!confirm(`Delete the saved prompt "${item.name}"?`)) return;
    try {
      saved.value = (await api.deleteSavedPrompt(item.name)).prompts;
    } catch (error) {
      reportError(error);
    }
  };

  const items = saved.value;

  return (
    <div class="pmenu" ref={box} role="dialog" aria-label="Saved prompts">
      <div class="pmhead">
        <span>Prompts</span>
        <button
          type="button"
          class="icon-btn"
          title="Save a new prompt"
          aria-label="Save a new prompt"
          aria-pressed={adding}
          onClick={() => setAdding(!adding)}
        >
          <Plus size={15} />
        </button>
      </div>

      {adding ? <Editor onDone={() => setAdding(false)} /> : null}

      {available.value === false ? (
        <p class="pmempty">Restart Lunar to use saved prompts.</p>
      ) : items.length ? (
        <ul class="pmlist">
          {items.map((item) => (
            <li key={item.name}>
              {onPick ? <button type="button" class="pmname prompt-pick" title={item.text}
                onClick={() => { onPick(item.text); onClose(); }}>{item.name}</button> :
                <span class="pmname" title={item.text}>{item.name}</span>}
              <button
                type="button"
                class="icon-btn"
                title={`Copy ${item.name}`}
                aria-label={`Copy ${item.name}`}
                onClick={() => void copy(item)}
              >
                <Copy size={14} />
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
          ))}
        </ul>
      ) : available.value && !adding ? (
        <p class="pmempty">Nothing saved yet. Use + to add one.</p>
      ) : null}
    </div>
  );
}

export function PromptsButton() {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const close = useCallback(() => setOpen(false), []);

  return (
    <span class="subpopwrap">
      <button
        ref={button}
        type="button"
        class="subpop"
        title="Saved prompts"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        Prompts
      </button>
      {open ? <SavedPromptMenu toggle={button.current} onClose={close} /> : null}
    </span>
  );
}

/** A small name form shared by prompt saves and whole batch sets. */
export function SaveNamePopover({ title, toggle, onClose, onSave, names = [] }: {
  title: string; toggle: HTMLElement | null; onClose: () => void;
  onSave: (name: string) => Promise<void>; names?: readonly string[];
}) {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const field = useRef<HTMLInputElement>(null);
  useDismiss(box, toggle, onClose);
  useEffect(() => field.current?.focus(), []);
  const clean = name.trim();
  const taken = names.some((item) => item.toLowerCase() === clean.toLowerCase());
  const commit = async () => {
    if (!clean || busy) return;
    setBusy(true); setError("");
    try { await onSave(clean); onClose(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setBusy(false); }
  };
  return <div class="pmenu batch-name-popover" ref={box} role="dialog" aria-label={title}>
    <div class="pmhead"><span>{title}</span></div>
    <form class="pmedit" onSubmit={(event) => { event.preventDefault(); void commit(); }}
      onKeyDown={(event) => { if (event.key === "Enter") event.stopPropagation(); }}>
      <input ref={field} aria-label="Name" placeholder="Name" value={name} maxLength={80} disabled={busy}
        onInput={(event) => setName(event.currentTarget.value)} />
      <div class="pmeditacts">
        <button type="submit" class="btn" disabled={!clean || busy}>{taken ? "Overwrite" : "Save"}</button>
        <button type="button" class="btn" disabled={busy} onClick={onClose}>Cancel</button>
      </div>
      {error ? <p class="axisbad" role="alert">{error}</p> : null}
    </form>
  </div>;
}

export function PromptActions({ text, onPick }: { text: string; onPick: (text: string) => void }) {
  const [open, setOpen] = useState<"load" | "save" | null>(null);
  const wrapper = useRef<HTMLSpanElement>(null);
  const close = useCallback(() => setOpen(null), []);
  return <span class="subpopwrap batch-prompt-actions" ref={wrapper}>
    <IconButton label="Load saved prompt" pressed={open === "load"} onClick={() => setOpen(open === "load" ? null : "load")}><Folder /></IconButton>
    <IconButton label="Save prompt" disabled={!text.trim()} pressed={open === "save"} onClick={() => {
      void load(); setOpen(open === "save" ? null : "save");
    }}><Save /></IconButton>
    {open === "load" ? <SavedPromptMenu toggle={wrapper.current} onClose={close} onPick={onPick} /> : null}
    {open === "save" ? <SaveNamePopover title="Save prompt" toggle={wrapper.current} onClose={close}
      names={saved.value.map((item) => item.name)} onSave={async (name) => {
        saved.value = (await api.writeSavedPrompt(name, text)).prompts;
      }} /> : null}
  </span>;
}
