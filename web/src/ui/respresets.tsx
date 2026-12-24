/**
 * The size picker that sits beside the width/height swap.
 *
 * A list, not a menu: it hangs off its own button, closes on Escape or a click
 * anywhere else, and the pair the form is already on reads as chosen the same
 * way every other list in this UI marks a choice. Sixteen pairs under the three
 * shape headings, and nothing to keep or forget.
 */

import { useEffect, useRef, useState } from "preact/hooks";
import { forget } from "../lib/persist";
import { GROUPS, sameSize, sizeLabel, type Size } from "../lib/respresets";
import { fields, setFields } from "../lib/store";
import { Frames } from "./icons";

/** The key the kept-pairs list used to live under, before the list was fixed. */
const STALE_KEY = "respresets";

export function ResPresets({ disabled }: { disabled?: boolean }) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    forget(STALE_KEY);
  }, []);

  useEffect(() => {
    if (!open) return;
    const away = (event: MouseEvent) => {
      if (!box.current?.contains(event.target as Node)) setOpen(false);
    };
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("mousedown", away);
      document.removeEventListener("keydown", key);
    };
  }, [open]);

  const f = fields.value;

  const pick = (size: Size) => {
    setFields({ width: size.w, height: size.h });
    setOpen(false);
  };

  return (
    <span class="respick" ref={box}>
      <button
        type="button"
        class="headbtn"
        title="Pick a size from the list"
        aria-pressed={open}
        disabled={disabled}
        onClick={() => setOpen(!open)}
      >
        <Frames size={13} /> Sizes
      </button>
      {open && !disabled ? (
        <div class="lorapick respanel">
          {GROUPS.map((group) => (
            <div class="resgroup" key={group.label}>
              <span class="reshead">{group.label}</span>
              <div class="resrow">
                {group.sizes.map((size) => (
                  <button
                    key={sizeLabel(size)}
                    type="button"
                    title={`${group.label}, ${sizeLabel(size)}`}
                    aria-pressed={sameSize(size, f.width, f.height)}
                    onClick={() => pick(size)}
                  >
                    {sizeLabel(size)}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      ) : null}
    </span>
  );
}
