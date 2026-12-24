/**
 * The preset menu at the right end of the tab strip.
 *
 * It rides in the tab bar rather than in the form because it is about the tab,
 * not about any one field, and because the form below it is long: a control
 * that swaps the whole of it has to stay in sight wherever you have scrolled
 * to. It is one button, named for the preset the tab is on, and everything
 * else -- picking another, saving, the default, deleting -- is in the list it
 * opens, so the strip carries one word instead of a row of them.
 */

import { useEffect, useRef, useState } from "preact/hooks";
import {
  deleteGenPreset,
  genPresetDefaults,
  genPresets,
  genPresetSelected,
  presetNames,
  saveGenPreset,
  selectGenPreset,
  setGenPresetDefault,
  type SeedTab,
} from "../lib/store";
import { Caret } from "./icons";

type Asking = "save" | "delete" | null;

function Menu({
  tab,
  selected,
  toggle,
  onClose,
}: {
  tab: SeedTab;
  selected: string;
  toggle: HTMLElement | null;
  onClose: () => void;
}) {
  const [asking, setAsking] = useState<Asking>(null);
  const [name, setName] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const field = useRef<HTMLInputElement>(null);

  const names = presetNames(tab);
  const fallback = genPresetDefaults.value[tab];
  const isDefault = !!selected && selected === fallback;

  // Any press outside closes it; the button that opened it keeps its own click.
  // Esc is caught on the way down, so it shuts the list and nothing else.
  useEffect(() => {
    const away = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (!target || box.current?.contains(target) || toggle?.contains(target)) return;
      onClose();
    };
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      event.preventDefault();
      if (asking) setAsking(null);
      else onClose();
    };
    addEventListener("pointerdown", away, true);
    addEventListener("keydown", key, true);
    return () => {
      removeEventListener("pointerdown", away, true);
      removeEventListener("keydown", key, true);
    };
  }, [toggle, asking]);

  useEffect(() => {
    // Focus first: the caret is almost always in a prompt box when Save is
    // clicked, and select() alone does not take it off a textarea everywhere.
    if (asking === "save") {
      field.current?.focus();
      field.current?.select();
    }
  }, [asking]);

  const pick = (which: string) => {
    selectGenPreset(tab, which);
    onClose();
  };

  const commit = async () => {
    if (!name.trim()) return;
    if (await saveGenPreset(tab, name)) onClose();
  };

  const clean = name.trim();

  return (
    <div class="ctxmenu presetmenu" ref={box} role="menu" aria-label="Presets">
      <button
        type="button"
        role="menuitemradio"
        aria-checked={!selected}
        onClick={() => pick("")}
      >
        No preset
      </button>
      {names.map((which) => (
        <button
          key={which}
          type="button"
          role="menuitemradio"
          aria-checked={which === selected}
          title={which}
          onClick={() => pick(which)}
        >
          <span class="pname">{which}</span>
          {which === fallback ? <span class="pdefault">default</span> : null}
        </button>
      ))}

      <hr />

      {asking === "save" ? (
        <div class="presetask">
          <input
            ref={field}
            aria-label="Preset name"
            placeholder="Name this preset"
            value={name}
            onInput={(event) => setName((event.currentTarget as HTMLInputElement).value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                void commit();
              }
            }}
          />
          <div class="presetacts">
            <button type="button" class="btn" disabled={!clean} onClick={() => void commit()}>
              {clean && clean in genPresets.value[tab] ? "Overwrite" : "Save"}
            </button>
            <button type="button" class="btn" onClick={() => setAsking(null)}>
              Cancel
            </button>
          </div>
        </div>
      ) : asking === "delete" && selected ? (
        <div class="presetask">
          <span class="presetq">Delete {selected}?</span>
          <div class="presetacts">
            <button
              type="button"
              class="btn"
              onClick={() => {
                onClose();
                void deleteGenPreset(tab, selected);
              }}
            >
              Delete
            </button>
            <button type="button" class="btn" onClick={() => setAsking(null)}>
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <>
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setName(selected);
              setAsking("save");
            }}
          >
            Save...
          </button>
          <button
            type="button"
            role="menuitem"
            disabled={!selected}
            title={isDefault ? "This tab starts from this preset" : "Start this tab from this preset"}
            onClick={() => {
              onClose();
              void setGenPresetDefault(tab, isDefault ? null : selected);
            }}
          >
            {isDefault ? "Clear default" : "Set default"}
          </button>
          <button
            type="button"
            role="menuitem"
            disabled={!selected}
            onClick={() => setAsking("delete")}
          >
            Delete...
          </button>
        </>
      )}
    </div>
  );
}

export function GenPresetBar({ tab }: { tab: SeedTab }) {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);

  const chosen = genPresetSelected.value[tab];
  // A preset deleted in another window is no longer a thing the button can name.
  const selected = chosen && chosen in genPresets.value[tab] ? chosen : "";

  return (
    <div class="presets">
      <button
        ref={button}
        type="button"
        class="presetbtn"
        title="Presets for this tab: load, save, set default, delete"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <span class="pname">{selected || "No preset"}</span>
        <Caret size={13} />
      </button>
      {open ? (
        <Menu
          tab={tab}
          selected={selected}
          toggle={button.current}
          onClose={() => setOpen(false)}
        />
      ) : null}
    </div>
  );
}
