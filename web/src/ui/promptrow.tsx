import { signal } from "@preact/signals";
import type { ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { api, isMissing, MISSING, type TokenCount } from "../lib/api";
import { DEFAULT_FIELDS, type Fields } from "../lib/fields";
import { load, save } from "../lib/persist";
import { promptTags } from "../lib/prompt";
import { myTagKey, myTagNames } from "../lib/mytags";
import { MyTagsPanel, myTagsText, refreshMyTags } from "./mytags";
import { chunkPieces } from "../lib/promptchunks";
import { findMatches, findSegments, stepMatch } from "../lib/promptfind";
import {
  clampPromptFont,
  PROMPT_FONT_DEFAULT,
  PROMPT_FONT_KEY,
  PROMPT_FONT_MAX,
  PROMPT_FONT_MIN,
  PROMPT_FONT_STEP,
} from "../lib/promptfont";
import {
  currentModel,
  fields,
  fieldsTab,
  flashLabel,
  generate,
  genTab,
  initImage,
  interrupt,
  loadModels,
  skip,
  percent,
  progress,
  promptFocus,
  promptHeight,
  reportError,
  runningTab,
  saveFlash,
  saveSetting,
  say,
  setField,
  setFields,
  setPromptHeight,
  settingValue,
  tab,
  validationDrafts,
  validationMode,
  waiting,
  xyzBlocker,
  xyzCell,
} from "../lib/store";
import { Chunks, Halt, Search, TagComplete, Tune, TextLarger, TextSmaller } from "./icons";
import { useTagComplete } from "./tagcomplete";
import { WildcardsButton } from "./wildcards";
import {
  ImageDrop,
  ImageInfoActions,
  ImageInfoPanel,
  LastParams,
  useDragArming,
} from "./imageinfo";

/**
 * "N/75", the way A1111 writes it: the limit grows in 75-token chunks. The
 * count comes from the server so it matches the tokenizer that will actually
 * run. When `/api/tokens` is not on this build, the counter stays hidden
 * rather than showing a number it cannot stand behind.
 */
function useTokenCount(text: string, chunk: number): TokenCount | null {
  const [count, setCount] = useState<TokenCount | null>(null);
  const supported = useRef(true);

  useEffect(() => {
    if (!supported.current) return;
    if (!text.trim()) {
      setCount(null);
      return;
    }
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const result = await api.tokens(text, chunk);
        if (cancelled) return;
        if (result === MISSING) {
          supported.current = false;
          setCount(null);
          return;
        }
        setCount(result);
      } catch {
        /* a counter is not worth a visible error */
      }
    }, 800);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [text, chunk]);

  return count;
}

/**
 * Tokens per chunk for the model that is loaded: what the server should cut
 * the prompt on. An older server, or nothing loaded, leaves it at CLIP's 75 --
 * the counter has always assumed that -- and a family that says `null` chunks
 * not at all, which asks for no marks.
 */
const DEFAULT_CHUNK = 75;

/**
 * Whether the chunk tints are drawn at all. One tick for both boxes: the marks
 * are one reading aid rather than a per-box setting, and the choice is kept so
 * a reload does not put them back.
 */
const TINT_KEY = "chunk-tint";
const chunkTint = signal(load(TINT_KEY, true));

function setChunkTint(on: boolean): void {
  chunkTint.value = on;
  save(TINT_KEY, on);
}

/**
 * How big every prompt box draws its text. One size for all of them, for the
 * same reason the tints are one setting: this is how you read a prompt, not a
 * property of one box. The number reaches the CSS as a custom property so the
 * textarea and the tint backdrop under it cannot drift apart.
 */
const promptFont = signal(clampPromptFont(load(PROMPT_FONT_KEY, PROMPT_FONT_DEFAULT)));

function nudgeFont(by: number): void {
  const next = clampPromptFont(promptFont.value + by);
  if (next === promptFont.value) return;
  promptFont.value = next;
  save(PROMPT_FONT_KEY, next);
}

/** Whether the tag popup is armed; the quick toggle writes the real setting. */
function tagCompleteOn(): boolean {
  return settingValue("tagcomplete.enabled") !== false;
}

/**
 * One tool in the counter well: a bare glyph at the counter's own weight, lit
 * when it is on. No tile and no tick -- there is no room for either in 22px,
 * and the colour carries the state the way the rest of the well does.
 */
function Tool({
  label,
  on,
  disabled,
  onClick,
  children,
}: {
  label: string;
  on?: boolean;
  disabled?: boolean;
  onClick: () => void;
  children: ComponentChildren;
}) {
  return (
    <button
      type="button"
      class="tool"
      title={label}
      aria-label={label}
      aria-pressed={on === undefined ? undefined : on}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

function chunkSize(): number {
  const size = currentModel.value?.arch?.chunk_tokens;
  if (size === undefined) return DEFAULT_CHUNK;
  return size === null ? 0 : Math.max(0, size);
}

/** How many of a prompt's tags the confirm box names before it trails off. */
const PREVIEW_TAGS = 12;

/** The range a remembered prompt-box height is allowed to be, in px. */
const MIN_PROMPT_HEIGHT = 40;
const MAX_PROMPT_HEIGHT = 1200;

function PromptBox({
  label,
  which,
  rows,
}: {
  label: string;
  which: "prompt" | "negative_prompt";
  rows: number;
}) {
  const text = fields.value[which];
  const chunk = chunkSize();
  const count = useTokenCount(text, chunk);
  const complete = useTagComplete((value) => setField(which, value));
  const box = useRef<HTMLTextAreaElement | null>(null);
  const backdrop = useRef<HTMLDivElement | null>(null);
  const finder = useRef<HTMLInputElement | null>(null);
  const pieces = chunk > 0 && chunkTint.value ? chunkPieces(text, count?.chunks) : [];
  const height = promptHeight(which);

  // Find in prompt, per box: the two boxes hold different writing, so each
  // keeps its own query rather than sharing one and jumping between them.
  const [finding, setFinding] = useState(false);
  const [query, setQuery] = useState("");
  const [at, setAt] = useState(0);
  const matches = finding ? findMatches(text, query) : [];
  // Editing the text under a search can leave the index past the end; the
  // count is recomputed every render, so it is clamped on the way out.
  const current = matches.length ? Math.min(at, matches.length - 1) : -1;
  const segments = findSegments(text, pieces, matches, current);

  // One key per box per tab, so the button that was pressed is the one that
  // reports back and the other box stays as it was.
  const [myTagsOpen, setMyTagsOpen] = useState(false);
  const myTagsToggle = useRef<HTMLSpanElement>(null);
  useEffect(() => { void refreshMyTags().catch(reportError); }, []);
  const have = myTagNames(myTagsText.value);
  const removable = promptTags(text).filter((tag) => have.has(myTagKey(tag)));
  const removeKey = `removeall:${fieldsTab.value}:${which}`;
  const removeFlash = saveFlash.value?.key === removeKey ? saveFlash.value.text : null;
  const removeAll = async () => {
    try {
      await refreshMyTags();
      const names = myTagNames(myTagsText.value);
      const tags = promptTags(text).filter((tag) => names.has(myTagKey(tag)));
      if (!tags.length) return;
      if (!window.confirm(`Remove ${tags.length} ${tags.length === 1 ? "tag" : "tags"} from My tags?\n${tags.join(", ")}`)) return;
      const done = await api.removeMyTags(tags);
      if (isMissing(done)) {
        flashLabel(removeKey, "not available");
        return;
      }
      flashLabel(removeKey, `removed ${done.removed}`);
      await refreshMyTags();
    } catch (error) {
      reportError(error);
    }
  };

  const addKey = `addall:${fieldsTab.value}:${which}`;
  const addFlash = saveFlash.value?.key === addKey ? saveFlash.value.text : null;

  /**
   * Put every tag this box names into My tags, minus the ones already there.
   * The confirm box is the safety net: this writes a file on the server, and a
   * fat prompt can carry a hundred names.
   */
  const addAll = async () => {
    const tags = promptTags(text);
    if (!tags.length) {
      flashLabel(addKey, "nothing new");
      return;
    }
    try {
      const mine = await api.myTags();
      if (isMissing(mine)) {
        flashLabel(addKey, "not available");
        return;
      }
      const have = myTagNames(mine.text);
      const fresh = tags.filter((tag) => !have.has(myTagKey(tag)));
      if (!fresh.length) {
        flashLabel(addKey, "nothing new");
        return;
      }
      const shown = fresh.slice(0, PREVIEW_TAGS).join(", ");
      const more = fresh.length > PREVIEW_TAGS ? ", ..." : "";
      const word = fresh.length === 1 ? "tag" : "tags";
      if (!window.confirm(`Add ${fresh.length} ${word} to My tags?\n${shown}${more}`)) return;
      const done = await api.addMyTags(fresh);
      if (isMissing(done)) {
        flashLabel(addKey, "not available");
        return;
      }
      flashLabel(addKey, `added ${done.added}`);
      await refreshMyTags();
    } catch (error) {
      reportError(error);
    }
  };

  /**
   * Hold the backdrop exactly over the text: the textarea's own content box,
   * so a vertical scrollbar narrows both of them by the same amount and the
   * lines wrap in the same places, and scrolled to the same place.
   */
  const align = () => {
    const area = box.current;
    const layer = backdrop.current;
    if (!area || !layer) return;
    // clientWidth/Height leave out the border and the scrollbar; the layer
    // carries the same 1px border, transparent, so the text starts level.
    layer.style.width = `${area.clientWidth + 2}px`;
    layer.style.height = `${area.clientHeight + 2}px`;
    layer.scrollTop = area.scrollTop;
    layer.scrollLeft = area.scrollLeft;
  };

  /**
   * Remember a height the user dragged the box to.
   *
   * Only an INLINE height counts: that is what the native resize handle writes,
   * so a box that is still the stock three rows keeps following the layout when
   * the window changes size. `setPromptHeight` drops a write that says what is
   * already stored, which is what keeps the stored height, the inline style and
   * the observer from chasing each other.
   */
  const heightTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const noteHeight = () => {
    const area = box.current;
    // a box grown by its own text is not a height anybody chose
    if (!area || !area.style.height || area.style.minHeight) return;
    const raw = Math.round(area.offsetHeight);
    if (!raw) return;
    const clamped = Math.min(MAX_PROMPT_HEIGHT, Math.max(MIN_PROMPT_HEIGHT, raw));
    clearTimeout(heightTimer.current);
    heightTimer.current = setTimeout(() => setPromptHeight(which, clamped), 200);
  };

  /**
   * Grow the box with its text once the text reaches the bottom, and give the
   * height back as it shrinks.
   *
   * Held in min-height rather than height, so the height the box was dragged
   * to (or its stock rows) is still what it falls back to, and is never
   * overwritten by a grow. Capped at most of the window, past which the box
   * scrolls the way it always has.
   */
  const fit = () => {
    const area = box.current;
    if (!area) return;
    area.style.minHeight = "";
    const frame = area.offsetHeight - area.clientHeight;
    const need = area.scrollHeight + frame;
    if (need <= area.offsetHeight) return;
    const cap = Math.max(MIN_PROMPT_HEIGHT, Math.round(innerHeight * 0.6));
    area.style.minHeight = `${Math.min(need, cap)}px`;
  };

  /**
   * Bring the hit Enter is sitting on into view.
   *
   * The textarea cannot be asked to scroll to a character, so the backdrop
   * answers for it: the marked span is a real element in a layer that wraps
   * exactly as the text does, so its offset within that layer IS the offset of
   * the text under it. Only scroll when the hit is off screen, so stepping
   * through matches on one line does not jog the box.
   */
  const showCurrent = () => {
    const area = box.current;
    const hit = backdrop.current?.querySelector<HTMLElement>('[data-current="true"]');
    if (!area || !hit) return;
    const top = hit.offsetTop;
    const bottom = top + hit.offsetHeight;
    if (top < area.scrollTop) area.scrollTop = top;
    else if (bottom > area.scrollTop + area.clientHeight) {
      area.scrollTop = bottom - area.clientHeight;
    }
    align();
  };

  /** Shut the search down: no query, no marks, and the box gets the caret. */
  const closeFind = () => {
    setFinding(false);
    setQuery("");
    setAt(0);
    box.current?.focus();
  };

  // the text can change from outside the box too: a preset, a read, a send
  useEffect(fit, [text, promptFont.value, height]);
  // after every render (the text, the count, a fresh element) and whenever the
  // user drags the box taller
  useEffect(align);
  // the marks move with the query and with the step, so the scroll follows both
  useEffect(showCurrent, [query, current, finding]);
  // the field only exists once the search is open, so the focus follows the render
  useEffect(() => {
    if (finding) finder.current?.focus();
  }, [finding]);
  useEffect(() => {
    const area = box.current;
    if (!area || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      align();
      noteHeight();
    });
    observer.observe(area);
    return () => {
      observer.disconnect();
      clearTimeout(heightTimer.current);
    };
  }, []);

  return (
    <div class="promptbox" style={{ "--prompt-font": `${promptFont.value}px` }}>
      <div class="chunks" aria-hidden="true" ref={backdrop}>
        {segments.map((piece, index) => (
          <span
            key={index}
            data-tint={piece.chunk >= 0 && piece.chunk % 2 === 1}
            data-hit={piece.hit || undefined}
            data-current={piece.current || undefined}
          >
            {piece.text}
          </span>
        ))}
      </div>
      <textarea
        aria-label={label}
        placeholder={label}
        rows={rows}
        // a height the user dragged to, kept across reloads; nothing stored
        // leaves the box at its stock row count
        style={height ? { height: `${height}px` } : {}}
        value={text}
        data-prompt={which}
        ref={(element) => {
          box.current = element;
          complete.bind.ref(element);
        }}
        onFocus={() => (promptFocus.value = which)}
        onInput={(event) => {
          setField(which, (event.currentTarget as HTMLTextAreaElement).value);
          complete.bind.onInput();
          fit();
          align();
        }}
        onKeyDown={complete.bind.onKeyDown}
        onKeyUp={complete.bind.onKeyUp}
        onClick={complete.bind.onClick}
        onBlur={complete.bind.onBlur}
        onScroll={() => {
          complete.bind.onScroll();
          align();
        }}
      />
      {complete.popup}
      <span class="counterwrap">
        {/* The tools are always there: half of them are how you get OUT of a
            state (the text too small to read, the search still on), so they
            cannot come and go with whether the box has anything in it. */}
        {finding ? (
          <span class="find">
            <input
              class="mono"
              aria-label="Find in prompt"
              placeholder="Find"
              spellcheck={false}
              value={query}
              ref={finder}
              onInput={(event) => {
                setQuery((event.currentTarget as HTMLInputElement).value);
                setAt(0);
              }}
              onKeyDown={(event) => {
                if (event.key === "Escape") {
                  event.preventDefault();
                  closeFind();
                  return;
                }
                if (event.key !== "Enter") return;
                event.preventDefault();
                // The focus stays here: stepping is what Enter is for, and a
                // caret in the textarea would only lose the query.
                setAt(stepMatch(current, matches.length, event.shiftKey ? -1 : 1));
              }}
            />
            <span class="counter">
              {matches.length ? `${current + 1}/${matches.length}` : "0"}
            </span>
          </span>
        ) : null}
        <Tool
          label="Find in prompt"
          on={finding}
          onClick={() => {
            if (finding) {
              closeFind();
              return;
            }
            setFinding(true);
          }}
        >
          <Search size={13} />
        </Tool>
        <Tool
          label="Smaller text"
          disabled={promptFont.value <= PROMPT_FONT_MIN}
          onClick={() => nudgeFont(-PROMPT_FONT_STEP)}
        >
          <TextSmaller size={13} />
        </Tool>
        <Tool
          label="Larger text"
          disabled={promptFont.value >= PROMPT_FONT_MAX}
          onClick={() => nudgeFont(PROMPT_FONT_STEP)}
        >
          <TextLarger size={13} />
        </Tool>
        {/* the tint toggle belongs to the marks, so it is only there when a
            model chunks its prompt and there is something to mark */}
        {count && chunk > 0 ? (
          <Tool
            label="Chunk highlighting"
            on={chunkTint.value}
            onClick={() => setChunkTint(!chunkTint.value)}
          >
            <Chunks size={13} />
          </Tool>
        ) : null}
        <Tool
          label="Tag autocomplete"
          on={tagCompleteOn()}
          onClick={() => void saveSetting("tagcomplete.enabled", !tagCompleteOn())}
        >
          <TagComplete size={13} />
        </Tool>
        <span class="mytagswrap" ref={myTagsToggle}>
          <Tool label="My tags" on={myTagsOpen} onClick={() => setMyTagsOpen(!myTagsOpen)}>
            <Tune size={13} />
          </Tool>
          {myTagsOpen ? <MyTagsPanel toggle={myTagsToggle.current} onClose={() => setMyTagsOpen(false)} /> : null}
        </span>
        {/* Every tag in the box, into My tags. Text, not a tool: it reads as
            part of the well the counter sits in until the pointer is on it. */}
        {text.trim() ? (
          <button
            type="button"
            class="addall"
            title="Add every tag in this box to My tags"
            onClick={() => void addAll()}
          >
            <span>{addFlash ?? "Add all"}</span>
          </button>
        ) : null}
        {removable.length ? (
          <button type="button" class="addall" title="Remove this box's tags from My tags" onClick={() => void removeAll()}>
            <span>{removeFlash ?? "Remove all"}</span>
          </button>
        ) : removeFlash ? <span class="counter" role="status">{removeFlash}</span> : null}
        {count ? (
          <span
            class="counter"
            data-over={count.tokens > count.limit}
            // A family that does not chunk its prompt ignores BREAK, and the
            // absent chunk marks are the only other hint of that.
            title={
              chunk > 0 ? undefined : "this model does not chunk its prompt: BREAK is ignored"
            }
          >
            {count.tokens}/{count.limit}
          </span>
        ) : null}
      </span>
    </div>
  );
}

/**
 * The big button, and the progress readout it turns into.
 *
 * One component for Generate and for Extras' Upscale: while this tab's own job
 * runs it is Interrupt with the step count, and while it does not it is the
 * brass fill behind its own label. The server runs one job at a time but takes
 * a queue of them, so a run started on another tab leaves this button live: the
 * click posts a job that waits its turn, and the count shows how many do.
 */
export function RunButton({
  label,
  disabled,
  title,
  onRun,
}: {
  label: string;
  disabled?: boolean;
  title: string;
  onRun: () => void;
}) {
  const { step, steps } = progress.value;
  const cell = xyzCell.value;

  // The button belongs to the tab it is sitting on: Extras' Upscale and each
  // generation tab's Generate all read their own tab's run, never another's.
  if (runningTab.value === genTab.value) {
    const stop = (
      <button
        type="button"
        class="generate stop"
        title="Stop now. The batch being made is thrown away."
        onClick={() => void interrupt()}
      >
        <span class="face">
          <span>Interrupt</span>
          <span class="count">
            {/* a plot reads as "which picture, then how far into it" */}
            {cell ? `${cell.cell} / ${cell.cells} · ` : ""}
            {step}/{steps || "—"}
          </span>
        </span>
      </button>
    );
    // An upscale has no half-made picture worth keeping, so Extras only stops.
    if (genTab.value === "extras") return stop;
    return (
      <div class="runsplit">
        {stop}
        <button
          type="button"
          class="generate skip"
          title="Stop sampling this batch and save it as it stands. Later batches still run."
          onClick={() => void skip()}
        >
          Skip
        </button>
      </div>
    );
  }

  return (
    <button type="button" class="generate" disabled={disabled} onClick={onRun} title={title}>
      {/* the button IS the progress readout: the brass fill runs the full
          track, square-capped, so nothing rounds off mid-transition */}
      <span class="track" style={{ width: `${percent.value}%` }} />
      <span class="face">
        <span>{label}</span>
        <span class="count">{waiting.value > 0 ? `+${waiting.value}` : "Ctrl ↵"}</span>
      </span>
    </button>
  );
}

/**
 * Drop everything the worker holds. A square to the right of Generate, where
 * the run is, wearing its own colour (`--halt-bg`, the alert tone until a
 * theme says otherwise) so it is never mistaken for the run itself.
 */
function HaltButton() {
  const halt = async () => {
    try {
      const result = await api.stopUnload();
      say("info", result.path === "hard" ? "worker killed and respawned" : "unloaded");
    } catch (error) {
      reportError(error);
    } finally {
      // Nothing is loaded any more (or the worker is brand new): the arch
      // readout has to say so instead of naming the model that just went.
      await loadModels();
    }
  };

  return (
    <button
      type="button"
      class="halt"
      onClick={() => void halt()}
      title="Stop & Unload All: unload every model and free the VRAM"
      aria-label="Stop and unload all"
    >
      <Halt size={18} />
    </button>
  );
}

export function PromptRow() {
  const arming = useDragArming();

  // A picture tab has nothing to work on until an image is loaded, so the
  // button says why it is dead rather than failing at the server.
  const noSource =
    (tab.value === "img2img" || tab.value === "inpaint") && initImage.value === null;
  // A plot that cannot be built must not be posted, and the button is where
  // the reason belongs -- not a toast after the click.
  const blocked = xyzBlocker.value;

  return (
    <div class="promptrow" {...arming}>
      <div>
        <PromptBox label="Prompt" which="prompt" rows={3} />
        <PromptBox label="Negative prompt" which="negative_prompt" rows={3} />
      </div>

      <div class="actions">
        <div class="runrow">
          <RunButton
            label={tab.value === "validation" && validationMode.value === "all"
              ? `Run all (${validationDrafts.value.length})` : "Generate"}
            disabled={noSource || blocked !== null}
            onRun={() => void generate()}
            title={
              noSource
                ? "Load a source image first: img2img needs a picture to work from"
                : (blocked ?? "Generate (Ctrl+Enter)")
            }
          />
          <HaltButton />
        </div>

        {/* the last output's parameters, the wildcards, the well, then
            what to do with what the well found, on one row */}
        <div class="toolrow">
          <LastParams />
          <WildcardsButton />
          <ImageDrop />
          <ImageInfoActions />
        </div>

        {/* what the well found sits directly under it, in this column */}
        <ImageInfoPanel />
      </div>
    </div>
  );
}

/** Reset everything the form holds. Exported for the settings tab's reload. */
export function resetFields(): void {
  setFields({ ...DEFAULT_FIELDS } as Partial<Fields>);
}
