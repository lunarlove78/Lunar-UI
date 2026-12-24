/**
 * The checkpoint control in the top bar.
 *
 * A native `<select>` cannot hold a checkbox, so the moment favourites became
 * part of the list the list had to be drawn. Closed, this is the same box as
 * every other dropdown -- same height, same hairline, same chamfered tick --
 * and open it is one panel of rows: the starred models first, everything else
 * under a second heading, each row carrying its base type as a quiet word and
 * a real checkbox for the star.
 *
 * All the arithmetic lives in lib/modelpicker.ts; what is here is the DOM, the
 * keyboard and the popup's position.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import {
  favourites,
  nextActive,
  pickerRows,
  rowOf,
  toggleFavourite,
  typeMark,
  type PickerRow,
} from "../lib/modelpicker";
import type { ModelOption } from "../lib/modelref";

/** How far the list may grow before it scrolls instead. */
const MAX_HEIGHT = 420;

interface Anchor {
  left: number;
  top: number;
  width: number;
  height: number;
}

function Row({
  row,
  id,
  active,
  selected,
  mark,
  starred,
  onPick,
  onStar,
}: {
  row: PickerRow;
  id: string;
  active: boolean;
  selected: boolean;
  mark: string;
  starred: boolean;
  onPick: () => void;
  onStar: () => void;
}) {
  const name = row.option?.id ?? row.label;
  return (
    <div
      id={id}
      role="option"
      aria-selected={selected}
      class="mprow"
      data-active={active ? "" : undefined}
      onClick={onPick}
    >
      <span class="mpname" title={name}>
        {row.label}
      </span>
      <span class="mpmark">{mark}</span>
      {/* The star is the one thing in the row that is not the row: a click on
          it must not pick the model, and must not close the list either. */}
      <label class="check mpstar" onClick={(event) => event.stopPropagation()}>
        <input
          type="checkbox"
          aria-label={`Favourite ${name}`}
          checked={starred}
          onChange={onStar}
        />
      </label>
    </div>
  );
}

export function ModelPicker({
  label,
  value,
  options,
  arch,
  placeholder,
  disabled,
  onChange,
}: {
  label: string;
  value: string;
  options: ModelOption[];
  arch?: Record<string, string>;
  placeholder?: string;
  disabled?: boolean;
  onChange: (value: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [anchor, setAnchor] = useState<Anchor | null>(null);
  const button = useRef<HTMLButtonElement | null>(null);
  const list = useRef<HTMLDivElement | null>(null);

  const starred = favourites.value;
  const rows = pickerRows(options, starred);

  // An empty list means the catalogue has not arrived yet, not that the value
  // is gone: the worker takes a while to boot, and flashing "(missing)" at
  // every cold start would be a lie. Same rule the plain Select follows.
  const current = options.find((option) => option.id === value);
  const text = current
    ? current.label
    : !options.length
      ? (placeholder ?? value)
      : value
        ? `${value} (missing)`
        : (placeholder ?? "");

  const close = useCallback((focus = false) => {
    setOpen(false);
    setActive(-1);
    if (focus) button.current?.focus();
  }, []);

  const show = useCallback(() => {
    const box = button.current?.getBoundingClientRect();
    if (!box) return;
    // Held off the right edge: the list is at least as wide as the control, so
    // a control sitting near the rim would otherwise push it off screen.
    const left = Math.max(8, Math.min(box.left, window.innerWidth - box.width - 8));
    setAnchor({ left, top: box.bottom, width: box.width, height: box.height });
    setActive(rowOf(rows, value));
    setOpen(true);
  }, [rows, value]);

  const pick = useCallback(
    (ref: string) => {
      onChange(ref);
      close(true);
    },
    [close, onChange],
  );

  // A click anywhere else, a scroll or a resize: the popup hangs off a rect
  // taken once, so anything that moves that rect closes it rather than leaving
  // it behind. The list's own scrolling does not count -- the capture listener
  // sees it too, and closing on it would make the list unscrollable.
  useEffect(() => {
    if (!open) return;
    const onDown = (event: MouseEvent) => {
      const target = event.target as Node;
      if (button.current?.contains(target) || list.current?.contains(target)) return;
      close();
    };
    const away = () => close();
    const onScroll = (event: Event) => {
      const target = event.target as Node;
      if (target === list.current || list.current?.contains(target)) return;
      close();
    };
    document.addEventListener("mousedown", onDown);
    window.addEventListener("resize", away);
    window.addEventListener("scroll", onScroll, true);
    return () => {
      document.removeEventListener("mousedown", onDown);
      window.removeEventListener("resize", away);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [open, close]);

  // The model already picked has to be on screen when the list opens, or a
  // long list opens on somebody else's model.
  useLayoutEffect(() => {
    if (!open) return;
    const panel = list.current;
    if (!panel) return;
    const row = active >= 0 ? panel.children[active] : null;
    (row as HTMLElement | null)?.scrollIntoView({ block: "nearest" });
  }, [open, active]);

  const onKeyDown = (event: KeyboardEvent) => {
    if (!open) {
      if (event.key === "Enter" || event.key === " " || event.key === "ArrowDown") {
        event.preventDefault();
        show();
      }
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      close(true);
    } else if (event.key === "ArrowDown") {
      event.preventDefault();
      setActive(nextActive(rows, active, 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActive(nextActive(rows, active, -1));
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      const ref = rows[active]?.option?.id;
      if (ref) pick(ref);
      else close(true);
    }
  };

  const listId = "modelpicker-list";
  return (
    <>
      <button
        ref={button}
        type="button"
        class="mpbtn"
        aria-label={label}
        title={value || label}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-activedescendant={open && active >= 0 ? `${listId}-${active}` : undefined}
        disabled={disabled}
        onClick={() => (open ? close() : show())}
        onKeyDown={onKeyDown}
      >
        {text}
      </button>
      {open && anchor ? (
        <div
          ref={list}
          id={listId}
          role="listbox"
          aria-label={label}
          class="mppop"
          style={{
            left: `${anchor.left}px`,
            top: `${anchor.top + 2}px`,
            minWidth: `${anchor.width}px`,
            maxHeight: `${Math.min(MAX_HEIGHT, window.innerHeight - anchor.top - 12)}px`,
          }}
        >
          {rows.map((row, index) =>
            row.kind === "heading" ? (
              // Not an option, so it carries no option semantics -- but the
              // word itself still has to be readable, so not aria-hidden.
              <div key={`h:${row.label}`} class="mphead" role="presentation">
                {row.label}
              </div>
            ) : (
              <Row
                key={row.option!.id}
                row={row}
                id={`${listId}-${index}`}
                active={index === active}
                selected={row.option!.id === value}
                mark={typeMark(arch, row.option!.id)}
                starred={starred.includes(row.option!.id)}
                onPick={() => pick(row.option!.id)}
                onStar={() => toggleFavourite(row.option!.id)}
              />
            ),
          )}
        </div>
      ) : null}
    </>
  );
}
