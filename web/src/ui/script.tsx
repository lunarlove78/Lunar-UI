/**
 * The Script block: the X/Y/Z plot, and on txt2img the character reference.
 *
 * It sits under the seed on both generation tabs because that is what it
 * operates on -- the request the tab was already going to post. Nothing in
 * here is a second form; each axis names a field above it and lists the
 * values to sweep it through.
 */

import { Fragment, type ComponentChildren, type RefObject } from "preact";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import {
  AXIS_LABELS,
  AXIS_NAMES,
  AXIS_SHORT,
  axesFor,
  axisById,
  describe,
  joinValues,
  NO_LORA,
  splitValues,
  type AxisName,
  type EnumList,
} from "../lib/xyz";
import {
  loadNetworks,
  networks,
  referenceImage,
  referenceOn,
  scriptOpen,
  setScriptOpen,
  setXyzAxis,
  setXyzLoraWeight,
  setXyzLoraAxisWeight,
  setXyzOption,
  setXyzScript,
  swapXyzAxes,
  tab,
  xyz,
  xyzAvailable,
  xyzContext,
  xyzFreeLoras,
  xyzOverlapLoras,
  xyzValidation,
} from "../lib/store";
import { formatWeight } from "../lib/prompt";
import { Accordion, Check, Field, IconButton, NumberBox, Select } from "./controls";
import { useDismiss } from "./dismiss";
import { ReferencePanel } from "./reference";
import { Caret, Check as Tick, Cross, Folder, Revert, Swap } from "./icons";

const SCRIPTS = [
  { id: "none", label: "None" },
  { id: "xyz", label: "X/Y/Z plot" },
];
const TXT2IMG_SCRIPTS = [...SCRIPTS, { id: "reference", label: "Character reference" }];

/** What to type, shown per axis kind rather than explained in a paragraph. */
const PLACEHOLDER: Record<string, string> = {
  int: "10, 20, 30-50 (+5)",
  float: "1-3 [5]",
  enum: "one, another",
  text: "search, first, second",
};

/** The folder a LoRA sits in, from the server's own relative name. */
function folderOf(id: string): string {
  const parts = id.replace(/\\/g, "/").split("/");
  return parts.slice(0, -1).join("/");
}

interface Group {
  folder: string;
  items: { id: string; label: string }[];
}

/** LoRAs by folder, top folder first; one group holding everything otherwise. */
function groupsOf(options: EnumList, byFolder: boolean): Group[] {
  if (!byFolder) return [{ folder: "", items: [...options] }];
  const groups = new Map<string, Group>();
  for (const item of options) {
    const folder = folderOf(item.id);
    const group = groups.get(folder) ?? { folder, items: [] };
    group.items.push(item);
    groups.set(folder, group);
  }
  return [...groups.values()].sort((a, b) =>
    a.folder === "" ? -1 : b.folder === "" ? 1 : a.folder.localeCompare(b.folder),
  );
}

function Popup({ box, toggle, onClose, children }: {
  box: RefObject<HTMLDivElement>;
  toggle: HTMLElement | null;
  onClose: () => void;
  children: ComponentChildren;
}) {
  useDismiss(box, toggle, onClose);
  return (
    <div class="enumpick" ref={box} role="dialog">
      {children}
    </div>
  );
}

/**
 * The value box of a list axis -- sampler, scheduler, checkpoint, VAE,
 * upscaler, LoRA -- as a set of choices rather than words to type: the box
 * shows what is chosen, and pressing it opens the list to choose from. Typing
 * a sampler from memory is how a plot ends up asking for one that is not
 * there. LoRAs come grouped by folder, and a folder's name picks the whole
 * folder.
 */
function EnumPick({ name, label, values, options, lora }: {
  name: AxisName;
  label: string;
  values: string;
  options: EnumList;
  lora: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const field = useRef<HTMLDivElement>(null);
  const filter = useRef<HTMLInputElement>(null);
  const close = useCallback(() => setOpen(false), []);

  useEffect(() => {
    if (open) filter.current?.focus();
  }, [open]);

  const chosen = splitValues(values);
  const held = new Set(chosen.map((value) => value.toLowerCase()));
  const write = (next: string[]) => setXyzAxis(name, { values: joinValues(next) });

  const toggle = (value: string) => {
    const folded = value.toLowerCase();
    write(
      held.has(folded)
        ? chosen.filter((item) => item.toLowerCase() !== folded)
        : [...chosen, value],
    );
  };

  /** Every name in the group in, or every one out when they are all in. */
  const toggleGroup = (group: Group) => {
    const names = group.items.map((item) => item.label);
    if (names.every((value) => held.has(value.toLowerCase()))) {
      const out = new Set(names.map((value) => value.toLowerCase()));
      write(chosen.filter((value) => !out.has(value.toLowerCase())));
    } else {
      write([...chosen, ...names.filter((value) => !held.has(value.toLowerCase()))]);
    }
  };

  const wanted = search.trim().toLowerCase();
  const shown = wanted
    ? options.filter(
        (item) =>
          item.label.toLowerCase().includes(wanted) || item.id.toLowerCase().includes(wanted),
      )
    : options;
  const groups = groupsOf(shown, lora);
  const headed = groups.length > 1 || (groups.length === 1 && groups[0].folder !== "");

  return (
    <div class="enumwrap">
      {/* Each chosen value is its own button, and pressing it takes that value
          off the axis; the box around them, or the caret, opens the list. */}
      <div
        ref={field}
        class="axisvals"
        data-open={open ? "true" : undefined}
        onClick={(event) => {
          // the box's own surface, not one of the buttons in it
          const target = event.target as HTMLElement;
          if (target === event.currentTarget || target.classList.contains("axischips")) {
            setOpen(!open);
          }
        }}
      >
        <span class="axischips">
          {chosen.map((value) => {
            const shown = lora && value.toLowerCase() === NO_LORA.toLowerCase() ? "No LoRA" : value;
            return (
              <button
                key={value}
                type="button"
                class="axischip"
                title={`Take ${shown} off this axis`}
                aria-label={`Remove ${shown}`}
                onClick={() => toggle(value)}
              >
                <span>{shown}</span>
                <Cross size={10} />
              </button>
            );
          })}
          {!chosen.length ? <span class="axisnone">Pick from the list</span> : null}
        </span>
        <button
          type="button"
          class="axisopen"
          aria-haspopup="dialog"
          aria-expanded={open}
          aria-label={`${AXIS_LABELS[name]} axis values`}
          title={open ? "Close the list" : `Pick ${label} values`}
          onClick={() => setOpen(!open)}
        >
          <Caret size={12} />
        </button>
      </div>
      {open ? (
        <Popup box={box} toggle={field.current} onClose={close}>
          <div class="enumhead">
            <input
              ref={filter}
              type="search"
              aria-label={`Filter the ${label} list`}
              placeholder="Filter"
              value={search}
              onInput={(event) => setSearch((event.currentTarget as HTMLInputElement).value)}
            />
            <button
              type="button"
              title={wanted ? "Add every one that matches" : `Every ${label} there is`}
              onClick={() =>
                write([
                  ...chosen,
                  ...shown.map((item) => item.label).filter((value) => !held.has(value.toLowerCase())),
                ])
              }
            >
              All
            </button>
            <button type="button" title="Clear this axis" onClick={() => write([])}>
              None
            </button>
          </div>
          <ul class="enumlist">
            {lora && !wanted ? (
              <li>
                <button
                  type="button"
                  aria-pressed={held.has(NO_LORA.toLowerCase())}
                  title="A cell with no LoRA, to compare the others against"
                  onClick={() => toggle(NO_LORA)}
                >
                  <Tick size={12} />
                  <span>No LoRA</span>
                </button>
              </li>
            ) : null}
            {groups.map((group) => (
              <Fragment key={group.folder}>
                {headed ? (
                  <li class="enumfolder">
                    <button
                      type="button"
                      aria-pressed={group.items.every((item) => held.has(item.label.toLowerCase()))}
                      title={`Every LoRA in ${group.folder || "the top folder"}`}
                      onClick={() => toggleGroup(group)}
                    >
                      <Folder size={13} />
                      <span>{group.folder || "Top folder"}</span>
                      <span class="enumcount">{group.items.length}</span>
                    </button>
                  </li>
                ) : null}
                {group.items.map((item) => (
                  <li key={item.id} data-nested={headed ? "true" : undefined}>
                    <button
                      type="button"
                      aria-pressed={held.has(item.label.toLowerCase())}
                      title={item.id}
                      onClick={() => toggle(item.label)}
                    >
                      <Tick size={12} />
                      <span>{item.label}</span>
                    </button>
                  </li>
                ))}
              </Fragment>
            ))}
            {!shown.length ? <li class="enumempty">Nothing matches.</li> : null}
          </ul>
        </Popup>
      ) : null}
    </div>
  );
}

/**
 * The value box of a typed axis. One line to start with, and it grows a line
 * at a time as the list gets longer, so a long sweep is all on screen rather
 * than scrolled sideways out of sight. Enter does not break the line: the
 * values are a comma list, and a line break in it would read as part of one.
 */
function AxisText({ name, label, kind, values, error, disabled }: {
  name: AxisName;
  label: string;
  kind: string;
  values: string;
  error: boolean;
  disabled: boolean;
}) {
  const box = useRef<HTMLTextAreaElement>(null);

  const fit = () => {
    const element = box.current;
    if (!element) return;
    element.style.height = "auto";
    // the border is outside scrollHeight and inside the height
    element.style.height = `${element.scrollHeight + 2}px`;
  };

  useEffect(fit, [values, disabled]);

  return (
    <textarea
      ref={box}
      class="axistext"
      rows={1}
      aria-label={`${AXIS_LABELS[name]} axis values`}
      aria-invalid={error ? "true" : undefined}
      title={disabled ? undefined : `${label} values`}
      disabled={disabled}
      placeholder={PLACEHOLDER[kind] ?? ""}
      value={values}
      onKeyDown={(event) => {
        if (event.key === "Enter" && !event.ctrlKey && !event.metaKey) event.preventDefault();
      }}
      onInput={(event) => {
        setXyzAxis(name, { values: (event.currentTarget as HTMLTextAreaElement).value });
        fit();
      }}
    />
  );
}

function AxisRow({ name }: { name: AxisName }) {
  const axis = xyz.value[name];
  const context = xyzContext.value;
  const error = xyzValidation.value.errors[name];
  const definition = axisById(axis.type);

  // An axis picked on the other tab stays in the list rather than vanishing,
  // so the row can say what is wrong instead of silently reading as Nothing.
  const offered = axesFor(context.mode);
  const options = definition && !offered.includes(definition) ? [definition, ...offered] : offered;

  const catalogue = definition?.source ? (context.enums[definition.source] ?? []) : [];

  // The card grid loads the LoRA list when it is opened, and this axis can be
  // picked without ever going there.
  const wantsLoras = definition?.id === "lora";
  useEffect(() => {
    if (wantsLoras && networks.value.lora === null) void loadNetworks("lora");
  }, [wantsLoras]);

  return (
    <>
      <div class="axisrow">
        <span class="axiskey" aria-hidden="true">
          {AXIS_LABELS[name]}
        </span>
        <Select
          label={`${AXIS_LABELS[name]} axis`}
          value={axis.type}
          options={options.map((item) => ({ id: item.id, label: item.label }))}
          onChange={(value) => setXyzAxis(name, { type: value })}
        />
        {/* A list axis is chosen from its list once the list has arrived;
            until then -- the worker still booting -- it can still be typed. */}
        {definition?.kind === "enum" && catalogue.length ? (
          <EnumPick
            name={name}
            label={definition.label}
            values={axis.values}
            options={catalogue}
            lora={wantsLoras}
          />
        ) : (
          <AxisText
            name={name}
            label={definition?.label ?? ""}
            kind={definition?.kind ?? "none"}
            values={axis.values}
            error={!!error}
            disabled={!definition || definition.kind === "none"}
          />
        )}
      </div>
      {error ? <p class="axisbad">{error}</p> : null}
    </>
  );
}

function SwapButton({ a, b }: { a: AxisName; b: AxisName }) {
  return (
    <button
      type="button"
      class="btn"
      title={`Swap the ${AXIS_LABELS[a]} and ${AXIS_LABELS[b]} axes`}
      onClick={() => swapXyzAxes(a, b)}
    >
      {/* the initials, because three full names would not fit on three
          buttons; the title carries them in full */}
      <span class="swapface">
        {AXIS_SHORT[a]}
        <Swap size={13} />
        {AXIS_SHORT[b]}
      </span>
    </button>
  );
}

/**
 * What the bar's own LoRAs weigh inside the plot.
 *
 * The LoRAs an axis names are the plot's variable and are not here: their
 * weight is whatever the axis says. The rest sit in every cell at one weight,
 * and that is often not the weight the bar wants for a single picture -- a
 * sweep is easier to read with the style turned down. The override lives in
 * the plot only; the bar keeps the number you set on it.
 */
function LoraWeights() {
  const free = xyzFreeLoras.value;
  const axis = AXIS_NAMES.some((name) => xyz.value[name].type === "lora");
  if (!free.length && !axis) return null;
  const held = xyz.value.loraWeights;

  return (
    <>
      {free.length ? (
        <Field label="LoRA weight in plot">
          {free.map((entry) => {
            const weight = held[entry.stem] ?? entry.weight;
            return (
              <div class="axislora" key={entry.stem}>
                <span class="axisloraname" title={entry.name}>
                  {entry.stem}
                </span>
                <NumberBox
                  label={`${entry.stem} weight in the plot`}
                  value={weight}
                  min={-5}
                  max={5}
                  step={0.05}
                  onChange={(value) => setXyzLoraWeight(entry.stem, value)}
                />
                {/* only once it says something other than the bar does */}
                {weight !== entry.weight ? (
                  <IconButton
                    label={`Back to ${formatWeight(entry.weight)}, the bar's own weight`}
                    onClick={() => setXyzLoraWeight(entry.stem, null)}
                  >
                    <Revert size={13} />
                  </IconButton>
                ) : null}
              </div>
            );
          })}
        </Field>
      ) : null}
      {axis ? (
        <Field label="LoRA axis weight">
          <NumberBox
            label="LoRA axis weight"
            value={xyz.value.loraAxisWeight}
            min={-5}
            max={5}
            step={0.05}
            onChange={setXyzLoraAxisWeight}
          />
        </Field>
      ) : null}
    </>
  );
}

export function ScriptPanel() {
  // Inpaint cannot plot: a grid of cells over a hand-painted mask is not
  // something the script can vary, and the backend takes the other two tabs
  // only. The block is absent there rather than present and dead.
  if (!xyzAvailable.value) return null;

  const state = xyz.value;
  const result = xyzValidation.value;
  const on = state.script === "xyz";
  const referring = referenceOn.value;
  const unready = referring && !referenceImage.value;
  const txt2img = tab.value === "txt2img";

  return (
    <Accordion
      name="Script"
      note={
        on ? describe(result) : unready ? "needs a picture" : referring ? "Character reference" : undefined
      }
      noteBad={unready || (on && result.summary !== null)}
      open={scriptOpen.value}
      onToggle={setScriptOpen}
    >
      <Field label="Script">
        <Select
          label="Script"
          // the choice is shared by both tabs, but only txt2img has a reference
          value={!txt2img && state.script === "reference" ? "none" : state.script}
          options={txt2img ? TXT2IMG_SCRIPTS : SCRIPTS}
          onChange={(value) => setXyzScript(value as typeof state.script)}
        />
      </Field>

      {referring ? <ReferencePanel /> : null}

      {on ? (
        <>
          <div class="axes">
            {AXIS_NAMES.map((name) => (
              <AxisRow key={name} name={name} />
            ))}
          </div>

          <div class="axisopts">
            <SwapButton a="x" b="y" />
            <SwapButton a="y" b="z" />
            <SwapButton a="x" b="z" />
          </div>

          <LoraWeights />

          <div class="axisopts">
            <Check
              label="Legend"
              checked={state.options.draw_legend}
              onChange={(value) => setXyzOption("draw_legend", value)}
            />
            <Check
              label="Vary seeds"
              checked={state.options.keep_random_seeds}
              onChange={(value) => setXyzOption("keep_random_seeds", value)}
            />
            <Check
              label="Save cells"
              checked={state.options.save_cells}
              onChange={(value) => setXyzOption("save_cells", value)}
            />
            <Check
              label="Sub-grids"
              checked={state.options.include_subgrids}
              onChange={(value) => setXyzOption("include_subgrids", value)}
            />
          </div>

          <p class="hint axisnote">
            {/* the one rule the boxes cannot show: a random seed is shared
                across the plot unless Vary seeds says otherwise */}
            {state.options.keep_random_seeds
              ? "Every cell draws its own random seed."
              : "A random seed is drawn once and every cell shares it."}
          </p>
          {/* a LoRA in the tab and on the plot: the plot's weight is the one
              each of its cells gets, so the tab's is not what you will see */}
          {xyzOverlapLoras.value.length ? (
            <p class="hint axisnote">
              {`In the LoRA tab and on the plot: ${xyzOverlapLoras.value
                .map((entry) => entry.stem)
                .join(", ")}. The plot's weight wins in its cells.`}
            </p>
          ) : null}
        </>
      ) : null}
    </Accordion>
  );
}
