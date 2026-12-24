import type { ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { tab, training, type Tab } from "../lib/store";
import { Caret } from "./icons";

/** One section of the strip. */
export function TabButton({ id, children }: { id: Tab; children: ComponentChildren }) {
  return (
    <button
      type="button"
      role="tab"
      aria-selected={tab.value === id}
      onClick={() => (tab.value = id)}
    >
      {children}
    </button>
  );
}

const TOOLS: { id: Tab; label: string }[] = [
  { id: "extras", label: "Extras" },
  { id: "pnginfo", label: "PNG Info" },
  { id: "utility", label: "Utility" },
];

/**
 * Extras, PNG Info and Utility behind one tab. It wears the name of the one
 * in view, and its list opens on hover as well as on a press. A press only
 * ever opens it: the pointer got there by hovering, so a press that toggled
 * would close what the hover had just opened.
 */
export function ToolsTab() {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const leaving = useRef(0);
  const current = TOOLS.find((item) => item.id === tab.value);

  const hover = (event: PointerEvent, inside: boolean) => {
    if (event.pointerType !== "mouse") return;
    clearTimeout(leaving.current);
    if (inside) setOpen(true);
    else leaving.current = window.setTimeout(() => setOpen(false), 180);
  };

  useEffect(() => () => clearTimeout(leaving.current), []);

  useEffect(() => {
    if (!open) return;
    const away = (event: Event) => {
      if (!box.current?.contains(event.target as Node)) setOpen(false);
    };
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      event.preventDefault();
      if (box.current?.contains(document.activeElement)) button.current?.focus();
      setOpen(false);
    };
    addEventListener("pointerdown", away, true);
    addEventListener("focusin", away);
    addEventListener("keydown", key, true);
    return () => {
      removeEventListener("pointerdown", away, true);
      removeEventListener("focusin", away);
      removeEventListener("keydown", key, true);
    };
  }, [open]);

  return (
    <div
      class="tooltab"
      ref={box}
      onPointerEnter={(event) => hover(event, true)}
      onPointerLeave={(event) => hover(event, false)}
    >
      <button
        type="button"
        role="tab"
        ref={button}
        aria-selected={!!current}
        aria-haspopup="menu"
        aria-expanded={open}
        title="Extras, PNG Info and Utility"
        onClick={() => setOpen(true)}
      >
        {current?.label ?? "Tools"}
        <Caret size={13} />
      </button>
      {open ? (
        <div class="ctxmenu toolmenu" role="menu" aria-label="Tools">
          {TOOLS.map((item) => (
            <button
              key={item.id}
              type="button"
              role="menuitemradio"
              aria-checked={tab.value === item.id}
              onClick={() => {
                tab.value = item.id;
                setOpen(false);
              }}
            >
              {item.label}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/** Where the switch on the Train tab goes back to. */
let beforeTrain: Tab = "txt2img";

export function TrainTab() {
  return (
    <button
      type="button"
      role="tab"
      aria-selected={tab.value === "train"}
      onClick={() => {
        if (tab.value === "train") return;
        if (tab.value !== "settings") beforeTrain = tab.value;
        tab.value = "train";
      }}
    >
      Train
      {training.value?.active ? (
        <span class="trainpct">{Math.floor(training.value.percent ?? 0)}%</span>
      ) : null}
    </button>
  );
}

/** All that is left of Lunar's own controls while the trainer has the window. */
export function LeaveTrain() {
  return (
    <button
      type="button"
      role="tab"
      aria-selected={false}
      title="Back to the tab you came from"
      onClick={() => (tab.value = beforeTrain)}
    >
      Generate
    </button>
  );
}
