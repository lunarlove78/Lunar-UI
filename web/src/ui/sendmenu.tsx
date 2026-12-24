/**
 * Send, as one button and one list.
 *
 * What used to be a row of four or five arrow buttons on every tab is a single
 * control that opens the list of destinations under itself. The list is the
 * tile menu's own plain rows -- no icons, no decoration -- because it is the
 * same object: a short list of things to do with the picture, at the pointer.
 *
 * Mounted once, by the app, for every tab. It has to be: a panel like `.output`
 * is cut to its chamfer with a clip-path, and a clip-path on an ancestor cuts
 * off a fixed child too, so a list rendered inside the panel that holds the
 * button would be trimmed to the panel's edge.
 */

import type { VNode } from "preact";
import { signal } from "@preact/signals";
import { useEffect, useRef } from "preact/hooks";
import { send, sendAndRun, sendTargets, type SendPayload } from "../lib/send";
import { tab } from "../lib/store";

/** Where the list was asked for, and what it would be sending. */
interface Open {
  payload: SendPayload;
  /** The corner to hang the list from, in viewport pixels. */
  left: number;
  /** The top and bottom of what was clicked: a point has them both the same. */
  top: number;
  bottom: number;
  /** What the keyboard was on, so closing puts the focus back. */
  from: HTMLElement | null;
}

/** One list at a time, for the whole app. */
const open = signal<Open | null>(null);
/** A send is in flight, so every Send button wears the wait. */
const sending = signal(false);

/** The width of the list, and the rows it is measured in. */
const MENU_W = 216;
const ROW = 29;
const PAD = 8;
/** Clear of the window's edges, and of the control the list hangs from. */
const EDGE = 4;
const GAP = 2;

function close(): void {
  const was = open.value;
  open.value = null;
  was?.from?.focus();
}

/**
 * Open the list at a point. For a right-click menu that wants a Send entry of
 * its own: the entry closes its own list and opens this one where it stood.
 */
export function openSendMenu(payload: SendPayload, at: { x: number; y: number }): void {
  open.value = { payload, left: at.x, top: at.y, bottom: at.y, from: null };
}

/**
 * The control itself. `label` is for the rare caller that wants another word;
 * `class` is for the full size view, whose buttons are its own `lbbtn` rather
 * than the panel's `btn`.
 */
export function SendButton({
  payload,
  label = "Send",
  class: className = "btn",
  disabled,
  title = "Send this image to another tab",
}: {
  payload: SendPayload;
  label?: string;
  class?: string;
  disabled?: boolean;
  title?: string;
}) {
  return (
    <button
      type="button"
      class={className}
      title={title}
      aria-haspopup="menu"
      disabled={disabled || sending.value}
      onClick={(event) => {
        // The full size view's buttons sit on a scrim that closes on a click.
        event.stopPropagation();
        const button = event.currentTarget as HTMLButtonElement;
        const box = button.getBoundingClientRect();
        open.value = {
          payload,
          left: box.left,
          top: box.top,
          bottom: box.bottom,
          from: button,
        };
      }}
    >
      {label}
    </button>
  );
}

/** One row of the open list. */
interface Item {
  key: string;
  label: string;
  act: () => Promise<void>;
}

function itemsFor(payload: SendPayload, from: typeof tab.value): Item[] {
  const out: Item[] = [];
  for (const entry of sendTargets(from, !!payload.batch)) {
    out.push({
      key: entry.target,
      label: entry.label,
      act: () => send(payload, entry.target),
    });
    // Straight through and away: only worth offering where it was offered
    // before, which is a finished txt2img picture.
    if (entry.target === "img2img" && from === "txt2img") {
      out.push({
        key: "img2img+run",
        label: "img2img + run",
        act: () => sendAndRun(payload),
      });
    }
  }
  return out;
}

/**
 * The open list. Rendered by the app beside the page, once, for every tab.
 *
 * The list is hung under whatever was clicked, and over it when there is no
 * room below. Its height is counted in rows rather than measured, the way the
 * tile menus do it, so the first paint is already in the right place.
 */
export function SendMenuOverlay() {
  const shown = open.value;
  const here = tab.value;
  const box = useRef<HTMLDivElement>(null);

  // Leaving the tab takes the list with it: its destinations were worked out
  // from the tab it was opened on.
  useEffect(() => {
    open.value = null;
  }, [here]);

  useEffect(() => {
    if (!shown) return;
    const shut = () => close();
    // Caught on the way down and kept: Esc has other work on this page --
    // closing the full size view, interrupting a run -- and the list is the
    // thing on top, so it is the thing that closes.
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopPropagation();
      close();
    };
    addEventListener("mousedown", shut);
    addEventListener("keydown", key, true);
    addEventListener("blur", shut);
    addEventListener("resize", shut);
    addEventListener("wheel", shut, { passive: true });
    addEventListener("scroll", shut, { passive: true, capture: true });
    return () => {
      removeEventListener("mousedown", shut);
      removeEventListener("keydown", key, true);
      removeEventListener("blur", shut);
      removeEventListener("resize", shut);
      removeEventListener("wheel", shut);
      removeEventListener("scroll", shut, { capture: true });
    };
  }, [shown]);

  // The first row takes the focus, so the whole list is reachable from the
  // keyboard the moment it is open.
  useEffect(() => {
    if (!shown) return;
    const first = box.current?.querySelector("button");
    // Never scrolling anything to get there: a scroll is one of the things
    // that closes the list.
    if (first instanceof HTMLElement) first.focus({ preventScroll: true });
  }, [shown]);

  useEffect(() => () => void (open.value = null), []);

  if (!shown) return null;

  const items = itemsFor(shown.payload, here);
  const height = PAD * 2 + items.length * ROW;
  const left = Math.max(EDGE, Math.min(shown.left, innerWidth - MENU_W - EDGE));
  const under = shown.bottom + GAP;
  const top =
    under + height + EDGE <= innerHeight
      ? under
      : Math.max(EDGE, Math.min(shown.top - height - GAP, innerHeight - height - EDGE));

  /** Up and down walk the rows; Enter is the button's own. */
  const walk = (event: KeyboardEvent) => {
    const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const rows = Array.from(box.current?.querySelectorAll("button") ?? []);
    const at = rows.indexOf(document.activeElement as HTMLButtonElement);
    const next = rows[(at + step + rows.length) % rows.length];
    next?.focus();
  };

  const run = (item: Item) => () => {
    close();
    sending.value = true;
    void item.act().finally(() => (sending.value = false));
  };

  const rows: VNode[] = [];
  for (const item of items) {
    rows.push(
      <button key={item.key} type="button" role="menuitem" onClick={run(item)}>
        {item.label}
      </button>,
    );
  }

  return (
    <div
      class="ctxmenu sendmenu"
      role="menu"
      aria-label="Send this image to"
      ref={box}
      style={{ left: `${left}px`, top: `${top}px`, width: `${MENU_W}px` }}
      // a press inside is a choice, not a click away
      onMouseDown={(event) => event.stopPropagation()}
      onKeyDown={walk}
      onContextMenu={(event) => event.preventDefault()}
    >
      {rows}
    </div>
  );
}
