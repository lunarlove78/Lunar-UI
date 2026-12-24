/**
 * The theme editor: the top block of Settings -> User interface.
 *
 * Eighteen colours and three optional overrides, grouped by what they do, each a
 * native colour input beside
 * the hex it holds. Every change lands on the document at once — the page the
 * editor sits on IS the preview — and is written to the server 400ms after the
 * last keystroke, so dragging a picker does not post a hundred times.
 *
 * The sample panel beside the groups exists for the colours the Settings page
 * does not itself show: the Generate fill, a Stop button, the selection tint,
 * the brush. Hovering a row outlines the parts of the sample it governs.
 */

import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { api } from "../lib/api";
import { reportError, say } from "../lib/store";
import {
  applyColors,
  BUILTIN_PRESETS,
  clearOptional,
  contrastRatio,
  defaultColors,
  isBuiltin,
  isOptionalKey,
  mergeColors,
  normaliseHex,
  optionalFallback,
  THEME_GROUPS,
  type AnyThemeKey,
  type ThemeColors,
} from "../lib/theme";
import { Check, Slider } from "./controls";
import { Halt, Revert } from "./icons";

const SAVE_DEBOUNCE_MS = 400;
/** How strongly the inpaint mask shows over the picture; mirrors MASK_ALPHA. */
const BRUSH_ALPHA = 0.45;

/** Which tokens each part of the sample is standing in for. */
function lit(hot: AnyThemeKey | null, ...keys: AnyThemeKey[]): "true" | undefined {
  return hot && keys.includes(hot) ? "true" : undefined;
}

function Sample({ hot }: { hot: AnyThemeKey | null }) {
  const [amount, setAmount] = useState(7);
  const [on, setOn] = useState(true);
  const [stopping, setStopping] = useState(false);

  return (
    <div class="themed-sample" data-lit={lit(hot, "panel")}>
      <div class="themed-surfaces" data-lit={lit(hot, "ink", "panel-hi", "panel-lift")}>
        <i style={{ background: "var(--ink)" }} title="Page" />
        <i style={{ background: "var(--panel-hi)" }} title="Raised panel" />
        <i style={{ background: "var(--panel-lift)" }} title="Highest surface" />
      </div>

      <p class="themed-line" data-lit={lit(hot, "bone")}>
        Primary text
      </p>
      <p class="themed-line themed-dim" data-lit={lit(hot, "dim")}>
        Secondary text
      </p>
      <p class="themed-line themed-quiet" data-lit={lit(hot, "quiet")}>
        Quiet text{" "}
        <span class="themed-select" data-lit={lit(hot, "select")}>
          selected
        </span>
      </p>

      <hr class="themed-rule" data-lit={lit(hot, "faint")} />

      <div data-lit={lit(hot, "bone", "work", "line")}>
        <Slider label="Steps" value={amount} min={1} max={30} step={1} onChange={setAmount} />
      </div>
      <div class="themed-check" data-lit={lit(hot, "bone", "line")}>
        <Check label="Restore faces" checked={on} onChange={setOn} />
      </div>

      <div class="runrow">
        <button
          type="button"
          class={`generate${stopping ? " stop" : ""}`}
          data-lit={lit(hot, "bone", "gen-bg", "gen-fg", "btn-bg", "btn-fg", "btn-hover", "alert")}
          onClick={() => setStopping(!stopping)}
        >
          {stopping ? "Stop" : "Generate"}
        </button>
        <span class="halt" aria-hidden="true" data-lit={lit(hot, "halt-bg", "alert", "btn-fg")}>
          <Halt size={16} />
        </span>
      </div>

      <div class="themed-status">
        <span class="themed-ok" data-lit={lit(hot, "calm")}>
          Done in 4.2s
        </span>
        <span class="themed-bad" data-lit={lit(hot, "alert")}>
          Out of memory
        </span>
      </div>

      <div class="themed-swatches">
        <i
          class="themed-brush"
          data-lit={lit(hot, "brush")}
          title="Inpaint brush"
          style={{
            background: `color-mix(in srgb, var(--brush) ${BRUSH_ALPHA * 100}%, var(--panel-lift))`,
          }}
        />
        <i
          class="themed-scrim"
          data-lit={lit(hot, "scrim-color")}
          title="Lightbox backdrop"
        />
      </div>
    </div>
  );
}

export function ThemeEditor() {
  const [colors, setColors] = useState<ThemeColors>(defaultColors);
  const [presets, setPresets] = useState<Record<string, ThemeColors>>({});
  const [builtins, setBuiltins] =
    useState<Record<string, ThemeColors>>(BUILTIN_PRESETS);
  /** The preset the current colours were loaded from; Revert goes back to it. */
  const [loaded, setLoaded] = useState<{ name: string; colors: ThemeColors } | null>(null);
  const [name, setName] = useState("");
  /** Half-typed hex, per key, so a field can be cleared without snapping back. */
  const [drafts, setDrafts] = useState<Partial<Record<AnyThemeKey, string>>>({});
  const [asking, setAsking] = useState<"overwrite" | "delete" | null>(null);
  const [hot, setHot] = useState<AnyThemeKey | null>(null);
  const [ready, setReady] = useState(false);

  const timer = useRef<number | null>(null);

  useEffect(() => {
    let live = true;
    api
      .themes()
      .then((data) => {
        if (!live) return;
        const merged = mergeColors(data.colors);
        const saved = Object.fromEntries(
          Object.entries(data.presets ?? {}).map(([key, value]) => [key, mergeColors(value)]),
        );
        const shipped =
          data.builtins && Object.keys(data.builtins).length
            ? Object.fromEntries(
                Object.entries(data.builtins).map(([key, value]) => [key, mergeColors(value)]),
              )
            : BUILTIN_PRESETS;
        setColors(merged);
        setPresets(saved);
        setBuiltins(shipped);
        // Name the set if it IS one of the presets, so the box does not read
        // "Custom" for colours that have not been touched since they were
        // loaded, and so Revert has somewhere to go.
        const wanted = JSON.stringify(merged);
        const match = Object.entries({ ...shipped, ...saved }).find(
          ([, value]) => JSON.stringify(value) === wanted,
        );
        if (match) {
          setLoaded({ name: match[0], colors: match[1] });
          if (!isBuiltin(match[0])) setName(match[0]);
        }
        setReady(true);
      })
      .catch((error) => {
        reportError(error);
        setReady(true);
      });
    return () => {
      live = false;
      if (timer.current !== null) clearTimeout(timer.current);
    };
  }, []);

  /** Apply at once, save once the typing stops. */
  const commit = (next: ThemeColors) => {
    setColors(next);
    applyColors(next);
    if (timer.current !== null) clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      timer.current = null;
      api.writeThemeColors(next).catch(reportError);
    }, SAVE_DEBOUNCE_MS);
  };

  const setOne = (key: AnyThemeKey, hex: string) => commit({ ...colors, [key]: hex });

  const everyPreset = useMemo(
    () => ({ ...builtins, ...presets }),
    [builtins, presets],
  );

  const load = (which: string) => {
    const found = everyPreset[which];
    if (!found) return;
    setAsking(null);
    setDrafts({});
    setLoaded({ name: which, colors: found });
    setName(isBuiltin(which) ? "" : which);
    commit({ ...found });
  };

  const save = async (confirmed: boolean) => {
    const clean = name.trim();
    if (!clean) return;
    if (isBuiltin(clean)) {
      say("warn", `${clean} is a built-in preset; give this one another name`);
      return;
    }
    if (!confirmed && clean in presets) {
      setAsking("overwrite");
      return;
    }
    setAsking(null);
    try {
      const body = await api.writeThemePreset(clean, colors);
      setPresets(
        Object.fromEntries(
          Object.entries(body.presets ?? {}).map(([key, value]) => [key, mergeColors(value)]),
        ),
      );
      setLoaded({ name: clean, colors: { ...colors } });
      say("info", `saved the preset "${clean}"`);
    } catch (error) {
      reportError(error);
    }
  };

  const remove = async () => {
    const which = loaded?.name;
    if (!which || isBuiltin(which)) return;
    setAsking(null);
    try {
      const body = await api.deleteThemePreset(which);
      setPresets(
        Object.fromEntries(
          Object.entries(body.presets ?? {}).map(([key, value]) => [key, mergeColors(value)]),
        ),
      );
      setLoaded(null);
      setName("");
      say("info", `deleted the preset "${which}"`);
    } catch (error) {
      reportError(error);
    }
  };

  const selected = loaded?.name ?? "";
  const deletable = !!selected && !isBuiltin(selected) && selected in presets;
  const revertable = !!loaded && JSON.stringify(loaded.colors) !== JSON.stringify(colors);
  // Edited colours are no longer the preset they came from, so the box says
  // Custom. Revert and Delete still act on the preset that was loaded.
  const shown = revertable ? "" : selected;

  return (
    <section class="themed" aria-label="Theme">
      <div class="themed-bar">
        <select
          aria-label="Preset"
          title="Load a preset"
          value={shown}
          onChange={(event) => load((event.currentTarget as HTMLSelectElement).value)}
        >
          {shown ? null : <option value="">Custom</option>}
          {Object.keys(builtins).map((which) => (
            <option key={which} value={which}>
              {which} (built in)
            </option>
          ))}
          {Object.keys(presets)
            .sort((a, b) => a.localeCompare(b))
            .map((which) => (
              <option key={which} value={which}>
                {which}
              </option>
            ))}
        </select>

        <input
          aria-label="Preset name"
          placeholder="Save as"
          value={name}
          onInput={(event) => {
            setName((event.currentTarget as HTMLInputElement).value);
            setAsking(null);
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              void save(false);
            }
          }}
        />
        <button type="button" class="btn" disabled={!name.trim()} onClick={() => void save(false)}>
          Save
        </button>
        <button
          type="button"
          class="btn"
          disabled={!revertable}
          title={loaded ? `Back to the colours of "${loaded.name}"` : "Nothing to revert to"}
          onClick={() => loaded && commit({ ...loaded.colors })}
        >
          <span class="btn-ico">
            <Revert size={13} /> Revert
          </span>
        </button>
        <button
          type="button"
          class="btn"
          disabled={!deletable}
          title={deletable ? `Delete the preset "${selected}"` : "Built-in presets stay"}
          onClick={() => setAsking("delete")}
        >
          Delete
        </button>
      </div>

      {asking ? (
        <div class="themed-ask">
          <span>
            {asking === "overwrite"
              ? `Replace the preset "${name.trim()}"?`
              : `Delete the preset "${selected}"?`}
          </span>
          <button
            type="button"
            class="btn"
            onClick={() => (asking === "overwrite" ? void save(true) : void remove())}
          >
            Yes
          </button>
          <button type="button" class="btn" onClick={() => setAsking(null)}>
            No
          </button>
        </div>
      ) : null}

      <div class="themed-body" aria-busy={!ready}>
        <Sample hot={hot} />

        <div class="themed-groups">
          {THEME_GROUPS.map((group) => (
            <div class="themed-group" key={group.id}>
              <div class="themed-gname">{group.label}</div>
              {group.rows.map((row) => {
                const optional = isOptionalKey(row.key) ? row.key : null;
                const set = colors[row.key];
                // An optional token that is not set still has to show a colour:
                // the one the CSS default lands on, which is what is on screen.
                const value =
                  set ?? (optional ? optionalFallback(optional, colors) : colors.bone);
                const draft = drafts[row.key];
                const bad = draft !== undefined && normaliseHex(draft) === null;
                const ratio = row.text ? contrastRatio(value, colors.panel) : null;
                return (
                  <div
                    class="themed-row"
                    key={row.key}
                    onMouseEnter={() => setHot(row.key)}
                    onMouseLeave={() => setHot((was) => (was === row.key ? null : was))}
                    onFocusIn={() => setHot(row.key)}
                  >
                    <span class="themed-name">{row.label}</span>
                    <input
                      type="color"
                      class="themed-swatch"
                      aria-label={row.label}
                      title={row.label}
                      value={value}
                      onInput={(event) => {
                        const hex = normaliseHex((event.currentTarget as HTMLInputElement).value);
                        if (!hex) return;
                        setDrafts((was) => ({ ...was, [row.key]: undefined }));
                        setOne(row.key, hex);
                      }}
                    />
                    <input
                      class="themed-hex mono"
                      aria-label={`${row.label} hex`}
                      spellcheck={false}
                      data-bad={bad ? "true" : undefined}
                      value={draft ?? value}
                      onInput={(event) => {
                        const typed = (event.currentTarget as HTMLInputElement).value;
                        setDrafts((was) => ({ ...was, [row.key]: typed }));
                        const hex = normaliseHex(typed);
                        if (hex) setOne(row.key, hex);
                      }}
                      onBlur={() => setDrafts((was) => ({ ...was, [row.key]: undefined }))}
                    />
                    {/* An override can be given back: the same Revert mark the
                        bar uses, in the slot a contrast ratio would sit in, and
                        dead while there is nothing set to give back. */}
                    {optional ? (
                      <button
                        type="button"
                        class="themed-unset"
                        disabled={set === undefined}
                        title={
                          set === undefined
                            ? `${row.label} is not set: the button uses its usual colour`
                            : `Unset ${row.label}`
                        }
                        aria-label={`Unset ${row.label}`}
                        onClick={() => {
                          setDrafts((was) => ({ ...was, [row.key]: undefined }));
                          commit(clearOptional(colors, optional));
                        }}
                      >
                        <Revert size={12} />
                      </button>
                    ) : (
                      <span class="themed-ratio" data-bad={ratio !== null && ratio < 4.5 ? "true" : undefined}>
                        {ratio === null ? "" : `${ratio.toFixed(1)}:1`}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
