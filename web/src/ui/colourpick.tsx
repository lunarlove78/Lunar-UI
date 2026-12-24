/**
 * The Sketch tab's colour picker: hue, saturation and value sliders, a hex
 * field and the colours you last painted with. Each bar is drawn in the colours
 * it would give, so here the gradient is the control rather than decoration.
 *
 * It hangs off a swatch in the tool strip the same way the size list hangs off
 * its icon button: a panel, not a menu, closed by Escape or a click anywhere
 * else.
 *
 * Hue is kept in component state rather than read back out of the hex, so
 * dragging the value down to black and back up does not lose the hue on the
 * way.
 */

import { useEffect, useRef, useState } from "preact/hooks";
import { hexToHsv, hsvToHex, normalizeHex, withHsvField, type HSV } from "../lib/colour";
import { Slider } from "./controls";

const HUE_STOPS = "#ff0000, #ffff00, #00ff00, #00ffff, #0000ff, #ff00ff, #ff0000";

function useLiveHsv(value: string, onChange: (hex: string) => void) {
  const [hsv, setHsv] = useState<HSV>(() => hexToHsv(value) ?? { h: 0, s: 0, v: 0 });
  /** The last hex this picker sent out, so its own change is not read back. */
  const mine = useRef(value);

  useEffect(() => {
    if (value === mine.current) return;
    mine.current = value;
    const next = hexToHsv(value);
    if (next) setHsv(next);
  }, [value]);

  const emit = (next: HSV) => {
    setHsv(next);
    const hex = hsvToHex(next);
    mine.current = hex;
    onChange(hex);
  };

  return { hsv, emit };
}

export function ColourPick({
  value,
  onChange,
  recents,
}: {
  value: string;
  onChange: (hex: string) => void;
  recents: readonly string[];
}) {
  const { hsv, emit } = useLiveHsv(value, onChange);
  const [draft, setDraft] = useState<string | null>(null);

  const commit = (raw: string) => {
    setDraft(null);
    const hex = normalizeHex(raw);
    if (!hex) return;
    const next = hexToHsv(hex);
    if (next) emit(next);
  };

  /** What each bar runs through, the other two channels held where they are. */
  const stops = {
    h: HUE_STOPS,
    s: `${hsvToHex({ ...hsv, s: 0 })}, ${hsvToHex({ ...hsv, s: 1 })}`,
    v: `#000000, ${hsvToHex({ ...hsv, v: 1 })}`,
  };

  return (
    <div class="cpick">
      <div class="cpmix">
        <div class="cpbars">
          {(["h", "s", "v"] as const).map((channel) => (
            <div
              key={channel}
              title={{ h: "Hue", s: "Saturation", v: "Value" }[channel]}
              style={{ "--stops": stops[channel] } as Record<string, string>}
            >
              <Slider
                label={channel.toUpperCase()}
                value={Math.round(hsv[channel] * (channel === "h" ? 1 : 100))}
                min={0}
                max={channel === "h" ? 360 : 100}
                step={1}
                onChange={(next) => {
                  setDraft(null);
                  emit(withHsvField(hsv, channel, next));
                }}
              />
            </div>
          ))}
        </div>
        <span class="cppreview" role="img" aria-label={`Preview ${value}`} style={{ background: value }} />
      </div>

      <div class="cphex">
        <input
          class="mono"
          type="text"
          aria-label="Colour, as hex"
          spellcheck={false}
          value={draft ?? value}
          onInput={(event) => setDraft((event.currentTarget as HTMLInputElement).value)}
          onBlur={(event) => commit((event.currentTarget as HTMLInputElement).value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              commit((event.currentTarget as HTMLInputElement).value);
            }
          }}
        />
      </div>

      {recents.length ? (
        <div class="cprecent" role="group" aria-label="Recent colours">
          {recents.map((hex) => (
            <button
              key={hex}
              type="button"
              title={hex}
              aria-label={hex}
              aria-pressed={hex === value}
              style={{ background: hex }}
              onClick={() => {
                const next = hexToHsv(hex);
                if (next) emit(next);
              }}
            />
          ))}
        </div>
      ) : null}
    </div>
  );
}

/**
 * The swatch that carries the current colour and opens the picker under it.
 */
export function ColourSwatch({
  value,
  onChange,
  recents,
  disabled,
}: {
  value: string;
  onChange: (hex: string) => void;
  recents: readonly string[];
  disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLSpanElement>(null);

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

  return (
    <span class="cpwrap" ref={box}>
      <button
        type="button"
        class="cpswatch"
        title={`Colour ${value}`}
        aria-label={`Colour ${value}`}
        aria-expanded={open}
        disabled={disabled}
        style={{ "--swatch": value } as Record<string, string>}
        onClick={() => setOpen(!open)}
      />
      {open && !disabled ? <ColourPick value={value} onChange={onChange} recents={recents} /> : null}
    </span>
  );
}
