import { useState } from "preact/hooks";
import { SIZE_MODES } from "../lib/img2img";
import { SCALE_MAX, SCALE_MIN, SCALE_STEP, sizeLabel } from "../lib/resize";
import { cappedSize, type Size } from "../lib/upscale";
import {
  activeOutput,
  activeSeed,
  activeUpscale,
  checkpoints,
  fields,
  genTab,
  img2imgScale,
  img2imgSize,
  img2imgSizeMode,
  initImage,
  inpaintSizeLocked,
  samplers,
  setImg2ImgScale,
  setImg2ImgSizeMode,
  schedulers,
  setField,
  setFields,
  setSeedField,
  settingValue,
  setUpscaleParam,
  showRescaleCfg,
  upscalers,
  useInitImageSize,
} from "../lib/store";
import { Accordion, Check, Field, IconButton, NumberBox, Segmented, Select, Slider } from "./controls";
import { viewedSeed } from "../lib/outputs";
import { Dice, Recycle, Swap } from "./icons";
import { ResPresets } from "./respresets";
import { ScriptPanel } from "./script";
import { useTagComplete } from "./tagcomplete";
import { UpscaleFields } from "./upscalefields";

const setting = settingValue;

/** Whether the tab in view works from a source picture, so it resizes to one. */
function onPicture(): boolean {
  return genTab.value === "img2img" || genTab.value === "inpaint";
}

function SeedRow() {
  const f = activeSeed.value;
  // The picture being looked at, not the one made last: clicking back through
  // the strip and reusing a seed should give that picture's.
  const last = viewedSeed(activeOutput.value) ?? activeOutput.value.lastSeed;
  const [extra, setExtra] = useState(
    f.subseed_strength > 0 || f.seed_resize_from_w > 0 || f.seed_resize_from_h > 0,
  );

  return (
    <div class="panel">
      <div class="field">
        <span class="label">Seed</span>
        <div class="row">
          <NumberBox
            label="Seed"
            value={f.seed}
            min={-1}
            step={1}
            onChange={(v) => setSeedField("seed", v)}
          />
          <IconButton label="Randomise the seed" onClick={() => setSeedField("seed", -1)}>
            <Dice />
          </IconButton>
          <IconButton
            label="Use the selected image's seed"
            disabled={last === null}
            onClick={() => last !== null && setSeedField("seed", last)}
          >
            <Recycle />
          </IconButton>
          <Check label="Extra" checked={extra} onChange={setExtra} />
        </div>
      </div>

      {extra ? (
        <>
          <div class="field">
            <span class="label">Variation seed</span>
            <div class="row">
              <NumberBox
                label="Variation seed"
                value={f.subseed}
                min={-1}
                step={1}
                onChange={(v) => setSeedField("subseed", v)}
              />
              <IconButton
                label="Randomise the variation seed"
                onClick={() => setSeedField("subseed", -1)}
              >
                <Dice />
              </IconButton>
              <IconButton
                label="Use the selected image's seed as the variation seed"
                disabled={last === null}
                onClick={() => last !== null && setSeedField("subseed", last)}
              >
                <Recycle />
              </IconButton>
            </div>
          </div>
          <Slider
            label="Variation strength"
            value={f.subseed_strength}
            min={0}
            max={1}
            step={0.01}
            onChange={(v) => setSeedField("subseed_strength", v)}
          />
          <div class="grid2">
            <Field label="Resize seed from width">
              <NumberBox
                label="Resize seed from width"
                value={f.seed_resize_from_w}
                min={0}
                max={4096}
                step={8}
                onChange={(v) => setSeedField("seed_resize_from_w", v)}
              />
            </Field>
            <Field label="Resize seed from height">
              <NumberBox
                label="Resize seed from height"
                value={f.seed_resize_from_h}
                min={0}
                max={4096}
                step={8}
                onChange={(v) => setSeedField("seed_resize_from_h", v)}
              />
            </Field>
          </div>
        </>
      ) : null}
    </div>
  );
}

function HiresFix() {
  const f = fields.value;
  const showSampler = setting("ui.show_hires_sampler") === true;
  const showPrompts = setting("ui.show_hires_prompts") === true;
  // The second pass takes tags too, so it gets the same completion.
  const hrComplete = useTagComplete((value) => setField("hr_prompt", value));
  const hrNegComplete = useTagComplete((value) => setField("hr_negative_prompt", value));

  const targetW = f.hr_resize_x || Math.floor((f.width * f.hr_scale) / 8) * 8;
  const targetH = f.hr_resize_y || Math.floor((f.height * f.hr_scale) / 8) * 8;

  return (
    <Accordion
      name="Hires. fix"
      enabled={f.enable_hr}
      onToggleEnabled={(v) => setField("enable_hr", v)}
      note={f.enable_hr ? `${f.width}×${f.height} → ${targetW}×${targetH}` : undefined}
    >
      <Field label="Upscaler">
        <Select
          label="Upscaler"
          value={f.hr_upscaler}
          options={upscalers.value.map((item) => ({ id: item.id, label: item.label }))}
          onChange={(v) => setField("hr_upscaler", v)}
        />
      </Field>
      <Slider
        label="Hires steps"
        value={f.hr_steps}
        min={0}
        max={150}
        step={1}
        hint="0 uses the same step count as the first pass"
        onChange={(v) => setField("hr_steps", v)}
      />
      <Slider
        label="Denoising strength"
        value={f.hr_denoising_strength}
        min={0}
        max={1}
        step={0.05}
        onChange={(v) => setField("hr_denoising_strength", v)}
      />
      <Slider
        label="Upscale by"
        value={f.hr_scale}
        min={1}
        max={4}
        step={0.05}
        onChange={(v) => setField("hr_scale", v)}
      />
      <div class="grid2">
        <Field label="Resize width to">
          <NumberBox
            label="Resize width to"
            value={f.hr_resize_x}
            min={0}
            max={4096}
            step={64}
            onChange={(v) => setField("hr_resize_x", v)}
          />
        </Field>
        <Field label="Resize height to">
          <NumberBox
            label="Resize height to"
            value={f.hr_resize_y}
            min={0}
            max={4096}
            step={64}
            onChange={(v) => setField("hr_resize_y", v)}
          />
        </Field>
      </div>

      {showSampler ? (
        <>
          <Field label="Hires checkpoint">
            <Select
              label="Hires checkpoint"
              value={f.hr_checkpoint}
              options={[
                { id: "", label: "Use same checkpoint" },
                ...checkpoints.value.map((name) => ({ id: name, label: name })),
              ]}
              onChange={(v) => setField("hr_checkpoint", v)}
            />
          </Field>
          <div class="grid2">
            <Field label="Hires sampling method">
              <Select
                label="Hires sampling method"
                value={f.hr_sampler}
                options={[
                  { id: "", label: "Use same sampler" },
                  ...samplers.value.map((item) => ({ id: item.id, label: item.label })),
                ]}
                onChange={(v) => setField("hr_sampler", v)}
              />
            </Field>
            <Field label="Hires schedule type">
              <Select
                label="Hires schedule type"
                value={f.hr_scheduler}
                options={[
                  { id: "", label: "Use same schedule" },
                  ...schedulers.value.map((item) => ({ id: item.id, label: item.label })),
                ]}
                onChange={(v) => setField("hr_scheduler", v)}
              />
            </Field>
          </div>
          <Slider
            label="Hires CFG scale"
            value={f.hr_cfg_scale}
            min={0}
            max={30}
            step={0.5}
            hint="0 uses the first pass value"
            onChange={(v) => setField("hr_cfg_scale", v)}
          />
          <Slider
            label="Hires rescale CFG"
            value={f.hr_rescale_cfg}
            min={-1}
            max={1}
            step={0.05}
            hint="-1 uses the first pass value"
            onChange={(v) => setField("hr_rescale_cfg", v)}
          />
        </>
      ) : null}

      {showPrompts ? (
        <>
          <Field label="Hires prompt">
            <div class="tcanchor">
              <textarea
                aria-label="Hires prompt"
                rows={2}
                placeholder="blank uses the main prompt"
                value={f.hr_prompt}
                ref={hrComplete.bind.ref}
                onInput={(event) => {
                  setField("hr_prompt", (event.currentTarget as HTMLTextAreaElement).value);
                  hrComplete.bind.onInput();
                }}
                onKeyDown={hrComplete.bind.onKeyDown}
                onKeyUp={hrComplete.bind.onKeyUp}
                onClick={hrComplete.bind.onClick}
                onBlur={hrComplete.bind.onBlur}
                onScroll={hrComplete.bind.onScroll}
              />
              {hrComplete.popup}
            </div>
          </Field>
          <Field label="Hires negative prompt">
            <div class="tcanchor">
              <textarea
                aria-label="Hires negative prompt"
                rows={2}
                placeholder="blank uses the main negative prompt"
                value={f.hr_negative_prompt}
                ref={hrNegComplete.bind.ref}
                onInput={(event) => {
                  setField(
                    "hr_negative_prompt",
                    (event.currentTarget as HTMLTextAreaElement).value,
                  );
                  hrNegComplete.bind.onInput();
                }}
                onKeyDown={hrNegComplete.bind.onKeyDown}
                onKeyUp={hrNegComplete.bind.onKeyUp}
                onClick={hrNegComplete.bind.onClick}
                onBlur={hrNegComplete.bind.onBlur}
                onScroll={hrNegComplete.bind.onScroll}
              />
              {hrNegComplete.popup}
            </div>
          </Field>
        </>
      ) : null}
    </Accordion>
  );
}

/**
 * What the Upscale pass will be handed: the picture the rest of the form is
 * about to make. On txt2img that is the second pass's size when Hires. fix is
 * on and the first pass's otherwise; on a picture tab it is whatever
 * "Resize by" worked out, or the boxes.
 */
function upscaleSource(): Size | null {
  const f = fields.value;
  if (onPicture()) {
    if (img2imgSizeMode.value === "by") return img2imgSize.value;
    return { width: f.width, height: f.height };
  }
  if (!f.enable_hr) return { width: f.width, height: f.height };
  return {
    width: f.hr_resize_x || Math.floor((f.width * f.hr_scale) / 8) * 8,
    height: f.hr_resize_y || Math.floor((f.height * f.hr_scale) / 8) * 8,
  };
}

/**
 * The upscale pass, after everything else: it happens to the finished
 * picture, so it reads last and starts off. The knobs are Extras' own, so a
 * pass set up here and a pass set up there mean the same thing.
 */
function UpscaleBlock() {
  const params = activeUpscale.value;
  const source = upscaleSource();
  // The header reads the way Hires. fix's does -- "from → to", tight around
  // the ×, so the two notes are one sentence in two blocks.
  const result = cappedSize(source, params);
  const note =
    params.enabled && result
      ? `${source ? `${source.width}×${source.height} → ` : ""}${result.width}×${result.height}`
      : undefined;

  return (
    <Accordion
      name="Upscale"
      enabled={params.enabled}
      onToggleEnabled={(v) => setUpscaleParam("enabled", v)}
      note={note}
    >
      <UpscaleFields
        params={params}
        source={source}
        /* the shared fields write the settings; only the header writes the
           switch, so the narrower key type is the same key either way */
        onChange={(key, value) => setUpscaleParam(key, value as never)}
        emptyNote="load a source image"
      />
    </Accordion>
  );
}

export function Params() {
  const f = fields.value;
  const picture = onPicture();
  // "Resize by" hands the size to the source image, so the two boxes and the
  // swap that trades them have nothing to say.
  // Inpaint over the whole picture works at the picture's size, so there the
  // numbers are read-only and "Resize by" is not on offer.
  const locked = inpaintSizeLocked(genTab.value);
  const by = picture && !locked && img2imgSizeMode.value === "by";

  // Both size controls ride the Width heading, tight together: they are one
  // pair of hands on the same two numbers, and neither costs a row.
  const swap = locked ? (
    <span class="headnote" title="Set Inpaint area to Only masked to choose a size">
      follows the picture
    </span>
  ) : (
    <>
      <button
        type="button"
        class="headbtn"
        title="Swap width and height"
        disabled={by}
        onClick={() => setFields({ width: f.height, height: f.width })}
      >
        <Swap size={13} /> Swap
      </button>
      <ResPresets disabled={by} />
      {/* on a picture tab only, and on the heading line, so it costs no row:
          the numbers follow the source on import and this puts them back */}
      {picture ? (
        <button
          type="button"
          class="headbtn"
          title="Set width and height to the source image's size"
          disabled={by || !initImage.value}
          onClick={() => useInitImageSize()}
        >
          Use image size
        </button>
      ) : null}
    </>
  );

  return (
    <div>
      <div class="panel">
        {picture && !locked ? (
          <Segmented
            label="Size"
            value={img2imgSizeMode.value}
            options={SIZE_MODES}
            onChange={(v) => setImg2ImgSizeMode(v)}
          />
        ) : null}

        <div class="grid2">
          {by ? (
            <Slider
              label="Scale"
              value={img2imgScale.value}
              min={SCALE_MIN}
              max={SCALE_MAX}
              step={SCALE_STEP}
              disabled={img2imgSize.value === null}
              onChange={(v) => setImg2ImgScale(v)}
            />
          ) : (
            <Slider
              label="Width"
              after={swap}
              value={f.width}
              min={64}
              max={4096}
              step={8}
              disabled={locked}
              onChange={(v) => setField("width", v)}
            />
          )}
          <Slider
            label="Batch count"
            value={f.batch_count}
            min={1}
            max={100}
            step={1}
            onChange={(v) => setField("batch_count", v)}
          />
        </div>

        <div class="grid2">
          {by ? (
            <Field label="Resulting size">
              {/* a span, not a paragraph: a paragraph's own margins pushed the
                  readout 13px below the box in the next column and made the
                  row taller than every other row in the panel */}
              <span class="hint mono">{sizeLabel(img2imgSize.value)}</span>
            </Field>
          ) : (
            <Slider
              label="Height"
              value={f.height}
              min={64}
              max={4096}
              step={8}
              disabled={locked}
              onChange={(v) => setField("height", v)}
            />
          )}
          <Slider
            label="Batch size"
            value={f.batch_size}
            min={1}
            max={8}
            step={1}
            onChange={(v) => setField("batch_size", v)}
          />
        </div>

        <div class="grid2">
          <Field label="Sampling method">
            <Select
              label="Sampling method"
              value={f.sampler}
              options={samplers.value.map((item) => ({ id: item.id, label: item.label }))}
              onChange={(v) => setField("sampler", v)}
            />
          </Field>
          <Field label="Schedule type">
            <Select
              label="Schedule type"
              value={f.scheduler}
              options={schedulers.value.map((item) => ({ id: item.id, label: item.label }))}
              onChange={(v) => setField("scheduler", v)}
            />
          </Field>
        </div>

        <div class="grid2">
          <Slider
            label="Sampling steps"
            value={f.steps}
            min={1}
            max={150}
            step={1}
            onChange={(v) => setField("steps", v)}
          />
          <Slider
            label="CFG scale"
            value={f.cfg_scale}
            min={1}
            max={30}
            step={0.5}
            onChange={(v) => setField("cfg_scale", v)}
          />
        </div>

        {/* Hidden unless the setting asks for it; while hidden the job sends
            0 whatever the form still remembers. */}
        {showRescaleCfg.value ? (
          <Slider
            label="Rescale CFG"
            value={f.rescale_cfg}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) => setField("rescale_cfg", v)}
          />
        ) : null}
      </div>

      <SeedRow />

      {/* the script operates on the request the rest of this form describes,
          so it reads last, on whichever tab is asking */}
      <ScriptPanel />

      {/* A picture tab has no second pass: the hires block is a txt2img thing
          and none of its fields travel with an img2img or Inpaint job. */}
      {picture ? null : <HiresFix />}

      <UpscaleBlock />
    </div>
  );
}
