/**
 * The knobs of an upscale pass, in one place.
 *
 * Extras is a whole tab built around this pass; txt2img and img2img each
 * carry it as an accordion at the foot of the form. Three copies of the same
 * eight controls would have drifted, so there is one, and the caller only
 * supplies the values, the writer and the picture the pass will start from.
 *
 * No panel of its own: Extras wraps it in one, the accordion is already a box.
 */

import {
  EXTRAS_RESIZE_MODES,
  SCALE_MAX,
  SCALE_MIN,
  SCALE_STEP,
  SIDE_MAX,
  SIDE_MIN,
  upscaler2Options,
  upscalerOptions,
} from "../lib/extras";
import {
  MAX_SIDE_MAX,
  MAX_SIDE_MIN,
  MAX_SIDE_STEP,
  upscaleSizeLabel,
  type Size,
  type UpscaleSettings,
} from "../lib/upscale";
import { upscalers as upscalerList } from "../lib/store";
import { Check, Field, NumberBox, Segmented, Select, Slider } from "./controls";

export function UpscaleFields({
  params,
  source,
  onChange,
  emptyNote = "load an image",
}: {
  params: UpscaleSettings;
  /** What the pass will be handed, or null when nothing is loaded yet. */
  source: Size | null;
  onChange: <K extends keyof UpscaleSettings>(key: K, value: UpscaleSettings[K]) => void;
  /** What the readout says instead of a size when there is nothing to size. */
  emptyNote?: string;
}) {
  const options = upscalerOptions(upscalerList.value);
  const second = upscaler2Options(upscalerList.value);
  const result = upscaleSizeLabel(source, params);

  return (
    <>
      <Segmented
        label="Resize"
        value={params.resize_mode}
        options={EXTRAS_RESIZE_MODES}
        onChange={(value) => onChange("resize_mode", value)}
      />

      {params.resize_mode === 1 ? (
        <>
          <div class="grid2">
            <Field label="Width">
              <NumberBox
                label="Width"
                value={params.upscaling_resize_w}
                min={SIDE_MIN}
                max={SIDE_MAX}
                step={8}
                onChange={(value) => onChange("upscaling_resize_w", Math.round(value))}
              />
            </Field>
            <Field label="Height">
              <NumberBox
                label="Height"
                value={params.upscaling_resize_h}
                min={SIDE_MIN}
                max={SIDE_MAX}
                step={8}
                onChange={(value) => onChange("upscaling_resize_h", Math.round(value))}
              />
            </Field>
          </div>
          <Field hint="Off fits the picture to the box instead of trimming it.">
            <Check
              label="Crop to fit"
              checked={params.upscaling_crop}
              onChange={(value) => onChange("upscaling_crop", value)}
            />
          </Field>
        </>
      ) : (
        <div class="grid2">
          <Slider
            label="Upscale by"
            value={params.upscaling_resize}
            min={SCALE_MIN}
            max={SCALE_MAX}
            step={SCALE_STEP}
            onChange={(value) => onChange("upscaling_resize", value)}
          />
          <Field label="Max resolution" hint="Longest side in pixels. 0 is no cap.">
            <NumberBox
              label="Max resolution"
              value={params.max_side}
              min={MAX_SIDE_MIN}
              max={MAX_SIDE_MAX}
              step={MAX_SIDE_STEP}
              onChange={(value) => onChange("max_side", Math.max(0, Math.round(value)))}
            />
          </Field>
        </div>
      )}

      <Field label="Result">
        <span class="hint mono">{result ?? emptyNote}</span>
      </Field>

      <div class="grid2">
        <Field label="Upscaler 1">
          <Select
            label="Upscaler 1"
            value={params.upscaler_1}
            options={options}
            onChange={(value) => onChange("upscaler_1", value)}
          />
        </Field>
        <Field label="Upscaler 2">
          <Select
            label="Upscaler 2"
            value={params.upscaler_2}
            options={second}
            onChange={(value) => onChange("upscaler_2", value)}
          />
        </Field>
      </div>

      <Slider
        label="Upscaler 2 visibility"
        value={params.extras_upscaler_2_visibility}
        min={0}
        max={1}
        step={0.01}
        disabled={params.upscaler_2 === "None"}
        hint="How much of the second upscaler is blended over the first."
        onChange={(value) => onChange("extras_upscaler_2_visibility", value)}
      />
    </>
  );
}
