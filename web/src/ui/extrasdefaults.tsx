/**
 * Defaults for the Extras tab: the upscalers, the scale and the rest of its
 * knobs, kept so the tab opens the way you last told it to.
 *
 * It sits where the preset menu sits on the generation tabs and looks the
 * same, but it holds one thing rather than a list: Extras has a handful of
 * knobs and nobody keeps more than one way of setting them.
 */

import { signal } from "@preact/signals";
import { useCallback, useRef, useState } from "preact/hooks";
import { DEFAULT_EXTRAS, type ExtrasParams } from "../lib/extras";
import { forget, load, mergeKnown, save } from "../lib/persist";
import { extrasParams, say } from "../lib/store";
import { useDismiss } from "./dismiss";
import { Caret } from "./icons";

export const EXTRAS_DEFAULT_KEY = "extrasDefault";

const saved = signal<ExtrasParams | null>(load<ExtrasParams | null>(EXTRAS_DEFAULT_KEY, null));

/** What the tab starts from: the saved default over the built-in one. */
export function extrasStart(): ExtrasParams {
  return mergeKnown(DEFAULT_EXTRAS, saved.peek());
}

function Menu({ toggle, onClose }: { toggle: HTMLElement | null; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  useDismiss(box, toggle, onClose);
  const have = saved.value !== null;

  const keep = () => {
    const value = { ...extrasParams.value };
    save(EXTRAS_DEFAULT_KEY, value);
    saved.value = value;
    say("info", "Extras will start from these settings");
    onClose();
  };

  const restore = () => {
    extrasParams.value = extrasStart();
    onClose();
  };

  const drop = () => {
    forget(EXTRAS_DEFAULT_KEY);
    saved.value = null;
    say("info", "Extras will start from the built-in settings");
    onClose();
  };

  return (
    <div class="ctxmenu presetmenu" ref={box} role="menu" aria-label="Extras defaults">
      <button type="button" role="menuitem" onClick={keep}>
        Set these as default
      </button>
      <button type="button" role="menuitem" onClick={restore}>
        {have ? "Back to default" : "Back to built-in settings"}
      </button>
      <hr />
      <button type="button" role="menuitem" disabled={!have} onClick={drop}>
        Clear default
      </button>
    </div>
  );
}

export function ExtrasDefaults() {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const close = useCallback(() => setOpen(false), []);

  return (
    <div class="presets">
      <button
        ref={button}
        type="button"
        class="presetbtn"
        title="Defaults for this tab: keep these settings, go back to them, or clear them"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <span class="pname">{saved.value ? "Default" : "Built-in"}</span>
        <Caret size={13} />
      </button>
      {open ? <Menu toggle={button.current} onClose={close} /> : null}
    </div>
  );
}
