import { useEffect, useId, useRef, useState } from "preact/hooks";
import type { ComponentChildren, JSX, RefObject } from "preact";
import { commitsImmediately } from "../lib/spinner";
import { shouldWheelStep, stepValue, type StepBounds } from "../lib/wheel";
import { logitPositionOf, logitValueAt, positionOf, valueAt } from "../lib/slidercurve";
import { Caret } from "./icons";

interface WheelSpec extends StepBounds {
  /** What the box currently reads, including a half-typed draft. */
  value: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}

/**
 * When the page last moved, for `shouldWheelStep`. One passive listener for
 * the whole app, in the capture phase so a scroll inside a panel counts as
 * well as the window's own; a wheel notch a box took is prevented and scrolls
 * nothing, so it never lands here and never locks the box out of the next one.
 */
let lastPageScroll: number | null = null;

if (typeof document !== "undefined") {
  document.addEventListener(
    "scroll",
    () => {
      lastPageScroll = Date.now();
    },
    { passive: true, capture: true },
  );
}

/**
 * Turn the wheel over a number box to step it, the way Forge's boxes do.
 *
 * The listener has to be attached by hand: Preact's `onWheel` is registered
 * passively, so it cannot stop the page scrolling underneath the pointer, and
 * a box that changed the value AND scrolled the panel away would be worse
 * than one that did nothing. Ctrl is left alone, because that is the
 * browser's zoom and not ours to take, and a box the page has just scrolled
 * past lets the notch through rather than taking it.
 */
export function useWheelStep(spec: WheelSpec): RefObject<HTMLInputElement> {
  const ref = useRef<HTMLInputElement>(null);
  const latest = useRef(spec);
  latest.current = spec;

  useEffect(() => {
    const element = ref.current;
    if (!element) return;

    const onWheel = (event: WheelEvent) => {
      const current = latest.current;
      if (current.disabled || event.ctrlKey || event.metaKey) return;
      if (!event.deltaY) return;
      // Nothing is prevented when the notch is not ours: the page goes on
      // scrolling as if the pointer were over plain panel.
      const moment = {
        focused: document.activeElement === element,
        now: Date.now(),
        lastPageScroll,
      };
      if (!shouldWheelStep(moment)) return;
      event.preventDefault();
      const next = stepValue(current.value, event.deltaY < 0 ? 1 : -1, {
        min: current.min,
        max: current.max,
        step: current.step,
      });
      // Committed even when it lands on the same number, so a box stopped at
      // its floor still drops whatever half-typed draft it was holding.
      current.onChange(next);
    };

    element.addEventListener("wheel", onWheel, { passive: false });
    return () => element.removeEventListener("wheel", onWheel);
  }, []);

  return ref;
}

/** A bare icon button. Always titled and labelled: no mystery glyphs. */
export function IconButton({
  label,
  onClick,
  disabled,
  children,
  pressed,
}: {
  label: string;
  onClick: () => void;
  disabled?: boolean;
  children: ComponentChildren;
  pressed?: boolean;
}) {
  return (
    <button
      type="button"
      class="icon-btn"
      title={label}
      aria-label={label}
      aria-pressed={pressed}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label?: string;
  hint?: string;
  children: ComponentChildren;
}) {
  return (
    <div class="field">
      {label ? <span class="label">{label}</span> : null}
      {children}
      {hint ? <div class="hint">{hint}</div> : null}
    </div>
  );
}

export interface SelectOption {
  id: string;
  label: string;
  /** Options naming the same group are drawn inside one native optgroup. */
  group?: string;
}

export function Select({
  label,
  value,
  options,
  onChange,
  disabled,
  placeholder,
}: {
  label: string;
  value: string;
  options: SelectOption[];
  onChange: (value: string) => void;
  disabled?: boolean;
  placeholder?: string;
}) {
  // A value the server no longer offers still has to be visible, or the box
  // silently reads as something else. But an empty list means the catalogue
  // has not arrived yet, not that the value is gone: the worker takes a while
  // to boot, and flashing "(missing)" at every cold start would be a lie.
  const known = !options.length || options.some((option) => option.id === value);

  // The ungrouped options stay where they always were, above everything, and
  // each group keeps the order its first member arrived in.
  const loose = options.filter((option) => !option.group);
  const groups = new Map<string, SelectOption[]>();
  for (const option of options) {
    if (!option.group) continue;
    const held = groups.get(option.group);
    if (held) held.push(option);
    else groups.set(option.group, [option]);
  }

  const draw = (option: SelectOption) => (
    <option key={option.id} value={option.id}>
      {option.label}
    </option>
  );

  return (
    <select
      aria-label={label}
      title={label}
      value={value}
      disabled={disabled}
      onChange={(event) => onChange((event.currentTarget as HTMLSelectElement).value)}
    >
      {!options.length && placeholder ? <option value="">{placeholder}</option> : null}
      {!known && value ? <option value={value}>{value} (missing)</option> : null}
      {loose.map(draw)}
      {[...groups].map(([name, members]) => (
        <optgroup key={name} label={name}>
          {members.map(draw)}
        </optgroup>
      ))}
    </select>
  );
}

export function Check({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label class="check">
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange((event.currentTarget as HTMLInputElement).checked)}
      />
      <span>{label}</span>
    </label>
  );
}

/**
 * A row of mutually exclusive choices, for the short lists where a select box
 * would hide three words behind a click. Built from the same `.btn` the tool
 * rows use, so the pressed state is the one the eye already knows.
 */
export function Segmented<T>({
  label,
  value,
  options,
  onChange,
  hint,
}: {
  label: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
  hint?: string;
}) {
  return (
    <div class="field">
      <span class="label">{label}</span>
      <div class="seg" role="group" aria-label={label}>
        {options.map((option) => (
          <button
            key={String(option.value)}
            type="button"
            class="btn"
            title={option.label}
            aria-pressed={option.value === value}
            onClick={() => onChange(option.value)}
          >
            {option.label}
          </button>
        ))}
      </div>
      {hint ? <div class="hint">{hint}</div> : null}
    </div>
  );
}

/** Positions on an eased track: fine enough that a step is never skipped. */
const EASED_STEPS = 1000;

/**
 * Slider plus number box. Both are live: dragging moves the number and typing
 * moves the slider. The number box keeps whatever is typed until it blurs, so
 * clearing it to retype does not snap the value back mid-keystroke.
 */
export function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  hint,
  disabled,
  after,
  eased,
  logit,
  inside,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  hint?: string;
  disabled?: boolean;
  /**
   * Dragging the track follows `lib/slidercurve.ts`: the value moves less per
   * pixel near both ends. The number box is unaffected and stays linear.
   */
  eased?: boolean;
  /**
   * For a probability: dragging the track is spaced in log-odds (see
   * `lib/slidercurve.ts`), so most of the travel goes to the two ends where a
   * model's scores bunch up. The number box stays linear.
   */
  logit?: boolean;
  /** The name is drawn inside the track instead of on a line of its own. */
  inside?: boolean;
  /**
   * A control that belongs to the label rather than to the value -- the
   * width/height swap, say. It sits on the heading line, where it costs no
   * row of its own.
   */
  after?: ComponentChildren;
}) {
  const id = useId();
  const [draft, setDraft] = useState<string | null>(null);

  const commit = (raw: string) => {
    setDraft(null);
    const parsed = parseFloat(raw);
    if (Number.isNaN(parsed)) return;
    onChange(Math.min(max, Math.max(min, parsed)));
  };

  // The wheel steps from what the box reads, which is the draft while one is
  // being typed, not from the value the draft has not been committed to yet.
  const typed = draft === null ? Number.NaN : parseFloat(draft);
  const numberRef = useWheelStep({
    value: Number.isNaN(typed) ? value : typed,
    min,
    max,
    step,
    disabled,
    onChange: (next) => {
      setDraft(null);
      onChange(next);
    },
  });

  const curved = eased || logit;
  const fraction = logit
    ? logitPositionOf(value, min, max)
    : eased
      ? positionOf(value, min, max)
      : max > min
        ? Math.min(1, Math.max(0, (value - min) / (max - min)))
        : 0;

  const range = (
    <input
      id={id}
      type="range"
      min={curved ? 0 : min}
      max={curved ? EASED_STEPS : max}
      step={curved ? 1 : step}
      value={curved ? Math.round(fraction * EASED_STEPS) : value}
      disabled={disabled}
      onInput={(event) => {
        const raw = Number((event.currentTarget as HTMLInputElement).value);
        const at = raw / EASED_STEPS;
        onChange(
          logit
            ? logitValueAt(at, min, max, step)
            : eased
              ? valueAt(at, min, max, step)
              : raw,
        );
      }}
    />
  );

  const number = (
    <input
      ref={numberRef}
      type="number"
      aria-label={label}
      min={min}
      max={max}
      step={step}
      value={draft ?? value}
      disabled={disabled}
      onInput={(event) => {
        const box = event.currentTarget as HTMLInputElement;
        // A spinner click or an arrow key is a whole step already, so it
        // goes straight through the same clamp a typed value gets; only
        // typing is held as a draft until the box blurs.
        if (commitsImmediately(event)) commit(box.value);
        else setDraft(box.value);
      }}
      // Chrome fires `change` on every spinner click as well as on blur, so
      // a browser that ever gave that `input` event an `inputType` would
      // still land here rather than leaving the step in an uncommitted
      // draft. Typing does not reach it, and a second commit of the same
      // string on blur is a no-op.
      onChange={(event) => commit((event.currentTarget as HTMLInputElement).value)}
      onBlur={(event) => commit((event.currentTarget as HTMLInputElement).value)}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          commit((event.currentTarget as HTMLInputElement).value);
        }
      }}
    />
  );

  if (inside) {
    return (
      <div class="field">
        <div class="slider">
          <div class="sltrack" style={{ "--p": fraction } as JSX.CSSProperties}>
            <label class="sllabel" for={id}>
              {label}
            </label>
            {range}
          </div>
          {number}
        </div>
      </div>
    );
  }

  return (
    <div class="field">
      {after ? (
        <div class="labelrow">
          <label class="label" for={id}>
            {label}
          </label>
          {after}
        </div>
      ) : (
        <label class="label" for={id}>
          {label}
        </label>
      )}
      <div class="slider">
        {range}
        {number}
      </div>
      {hint ? <div class="hint">{hint}</div> : null}
    </div>
  );
}

/** A plain number box that behaves the same way about drafts. */
export function NumberBox({
  label,
  value,
  min,
  max,
  step,
  onChange,
  disabled,
}: {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  onChange: (value: number) => void;
  disabled?: boolean;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = (raw: string) => {
    setDraft(null);
    const parsed = parseFloat(raw);
    if (Number.isNaN(parsed)) return;
    let next = parsed;
    if (min !== undefined) next = Math.max(min, next);
    if (max !== undefined) next = Math.min(max, next);
    onChange(next);
  };

  const typed = draft === null ? Number.NaN : parseFloat(draft);
  const ref = useWheelStep({
    value: Number.isNaN(typed) ? value : typed,
    min,
    max,
    step,
    disabled,
    onChange: (next) => {
      setDraft(null);
      onChange(next);
    },
  });

  return (
    <input
      ref={ref}
      type="number"
      aria-label={label}
      title={label}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      value={draft ?? value}
      onInput={(event) => {
        const box = event.currentTarget as HTMLInputElement;
        // same as the slider's box: the arrows step, typing drafts
        if (commitsImmediately(event)) commit(box.value);
        else setDraft(box.value);
      }}
      // same as the slider's box: `change` is the spinner's other signal
      onChange={(event) => commit((event.currentTarget as HTMLInputElement).value)}
      onBlur={(event) => commit((event.currentTarget as HTMLInputElement).value)}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          commit((event.currentTarget as HTMLInputElement).value);
        }
      }}
    />
  );
}

/**
 * An accordion whose header carries its own on/off checkbox, the way Forge's
 * Hires. fix row does. The body is present in the DOM only when
 * open — nothing here is hidden behind an animation.
 */
export function Accordion({
  name,
  note,
  noteBad,
  enabled,
  onToggleEnabled,
  children,
  defaultOpen,
  open: controlled,
  onToggle,
}: {
  name: string;
  note?: string;
  /** The note is a refusal, not a readout: it reads in the alert tier. */
  noteBad?: boolean;
  enabled?: boolean;
  onToggleEnabled?: (value: boolean) => void;
  children: ComponentChildren;
  defaultOpen?: boolean;
  /**
   * Drive the open state from outside, for a block whose panel is unmounted
   * by a tab switch. Left off, the accordion keeps its own, as every other
   * caller expects.
   */
  open?: boolean;
  onToggle?: (open: boolean) => void;
}) {
  const [local, setLocal] = useState(defaultOpen ?? false);
  const open = controlled ?? local;

  const toggle = () => {
    if (controlled === undefined) setLocal(!open);
    onToggle?.(!open);
  };

  const headerClick = (event: JSX.TargetedMouseEvent<HTMLDivElement>) => {
    // the checkbox inside the header is its own control
    if ((event.target as HTMLElement).closest(".check")) return;
    toggle();
  };

  return (
    <section class="acc" data-open={open}>
      <div
        class="head"
        role="button"
        tabIndex={0}
        aria-expanded={open}
        onClick={headerClick}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            toggle();
          }
        }}
      >
        <span class="caret">
          <Caret size={13} />
        </span>
        {onToggleEnabled ? (
          <Check label={name} checked={!!enabled} onChange={onToggleEnabled} />
        ) : (
          <span class="name">{name}</span>
        )}
        {note ? (
          <span class="note" data-bad={noteBad ? "true" : undefined}>
            {note}
          </span>
        ) : null}
      </div>
      {open ? <div class="body">{children}</div> : null}
    </section>
  );
}
