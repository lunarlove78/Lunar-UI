/**
 * LoRA sets: the LoRAs in the bar and their weights, kept under a name.
 *
 * A button on the sub-tab row, beside the tab the LoRAs are picked on, and a
 * list that drops under it. Choosing a set takes out whatever the bar holds
 * and puts the set in its place, weights and all: a set is a starting point
 * you return to, not something added on top. The plus keeps what the bar
 * holds now.
 */

import { signal } from "@preact/signals";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import { api, isMissing, type LoraSet } from "../lib/api";
import { fields, reportError, setField } from "../lib/store";
import { useDismiss } from "./dismiss";
import { Cross, Plus } from "./icons";

const sets = signal<LoraSet[]>([]);
/** Null until the first read; false when the server has no such route. */
const available = signal<boolean | null>(null);

async function load(): Promise<void> {
  try {
    const answer = await api.loraSets();
    if (isMissing(answer)) {
      available.value = false;
      return;
    }
    available.value = true;
    sets.value = answer.sets;
  } catch (error) {
    reportError(error);
  }
}

/** "ink 0.8, line art 1" -- what a set holds, for its tooltip. */
function summary(item: LoraSet): string {
  return item.loras.map((lora) => `${lora.stem} ${lora.weight}`).join(", ");
}

function Saver({ onDone }: { onDone: () => void }) {
  const held = fields.value.loras;
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const field = useRef<HTMLInputElement>(null);

  useEffect(() => field.current?.focus(), []);

  const clean = name.trim();
  const taken = !!clean && sets.value.some((item) => item.name.toLowerCase() === clean.toLowerCase());
  const ready = !!clean && held.length > 0 && !busy;

  const commit = async () => {
    if (!ready) return;
    setBusy(true);
    try {
      sets.value = (await api.writeLoraSet(clean, held)).sets;
      onDone();
    } catch (error) {
      reportError(error);
    } finally {
      setBusy(false);
    }
  };

  if (!held.length) {
    return <p class="pmempty">Pick some LoRAs first; a set keeps the ones in the bar.</p>;
  }

  return (
    <div class="pmedit">
      <input
        ref={field}
        aria-label="Set name"
        placeholder="Name this set"
        value={name}
        maxLength={80}
        onInput={(event) => setName((event.currentTarget as HTMLInputElement).value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            event.stopPropagation();
            void commit();
          }
        }}
      />
      <p class="pmheld">{held.map((lora) => `${lora.stem} ${lora.weight}`).join(", ")}</p>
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

function Menu({ onClose, toggle }: { onClose: () => void; toggle: HTMLElement | null }) {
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

  const use = (item: LoraSet) => {
    setField(
      "loras",
      item.loras.map((lora) => ({ ...lora })),
    );
    onClose();
  };

  const remove = async (item: LoraSet) => {
    if (!confirm(`Delete the LoRA set "${item.name}"?`)) return;
    try {
      sets.value = (await api.deleteLoraSet(item.name)).sets;
    } catch (error) {
      reportError(error);
    }
  };

  const items = sets.value;

  return (
    <div class="pmenu" ref={box} role="dialog" aria-label="LoRA sets">
      <div class="pmhead">
        <span>LoRA sets</span>
        <button
          type="button"
          class="icon-btn"
          title="Save the LoRAs in the bar as a set"
          aria-label="Save the LoRAs in the bar as a set"
          aria-pressed={adding}
          onClick={() => setAdding(!adding)}
        >
          <Plus size={15} />
        </button>
      </div>

      {adding ? <Saver onDone={() => setAdding(false)} /> : null}

      {available.value === false ? (
        <p class="pmempty">Restart Lunar to use LoRA sets.</p>
      ) : items.length ? (
        <ul class="pmlist">
          {items.map((item) => (
            <li key={item.name}>
              <button
                type="button"
                class="pmpick"
                title={`Replace the bar with: ${summary(item)}`}
                onClick={() => use(item)}
              >
                <span class="pmname">{item.name}</span>
                <span class="pmcount">{item.loras.length}</span>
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
        <p class="pmempty">No sets yet. Use + to keep the LoRAs in the bar.</p>
      ) : null}
    </div>
  );
}

export function LoraSetsButton() {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const close = useCallback(() => setOpen(false), []);

  return (
    <span class="subpopwrap">
      <button
        ref={button}
        type="button"
        class="subpop"
        title="Saved groups of LoRAs and weights"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        LoRA sets
      </button>
      {open ? <Menu toggle={button.current} onClose={close} /> : null}
    </span>
  );
}
