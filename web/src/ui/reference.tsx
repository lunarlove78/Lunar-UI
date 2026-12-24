/** The Character reference script: one picture that steers who is in the image. */

import { useRef } from "preact/hooks";
import { boxFrom, MEDIA, STRENGTHS, strengthOf, withMedium } from "../lib/reference";
import {
  clearReference,
  loadReference,
  reference,
  referenceBox,
  referenceImage,
  setReference,
} from "../lib/store";
import { Field, Segmented, Select, Slider } from "./controls";
import { ImageWell } from "./imagewell";

/** The picture, and the box dragged over the details worth keeping. */
function Picture() {
  const image = referenceImage.value;
  const box = referenceBox.value;
  const from = useRef<[number, number] | null>(null);

  if (!image) {
    return (
      <ImageWell
        label="Drop a picture of one character, click to pick one, or paste with Ctrl+V"
        onFile={(file) => void loadReference(file)}
      />
    );
  }

  const point = (event: PointerEvent): [number, number] => {
    const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
    return [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height];
  };
  const percent = (value: number) => `${value * 100}%`;

  return (
    <>
      <div class="refbox">
        <div
          class="refpic"
          onPointerDown={(event) => {
            if (event.button !== 0 || !event.isPrimary) return;
            event.currentTarget.setPointerCapture(event.pointerId);
            from.current = point(event);
          }}
          onPointerMove={(event) => {
            if (!from.current || !event.isPrimary) return;
            const next = boxFrom(from.current, point(event));
            if (next) referenceBox.value = next;
          }}
          onLostPointerCapture={() => {
            from.current = null;
          }}
        >
          <img src={image.url} alt={image.name} draggable={false} />
          {box ? (
            <div
              class="refsel"
              style={{
                left: percent(box[0]),
                top: percent(box[1]),
                width: percent(box[2] - box[0]),
                height: percent(box[3] - box[1]),
              }}
            />
          ) : null}
        </div>
      </div>
      <div class="axisopts">
        <button type="button" class="btn small" onClick={clearReference}>
          Remove picture
        </button>
        <button
          type="button"
          class="btn small"
          disabled={!box}
          onClick={() => {
            referenceBox.value = null;
          }}
        >
          Clear box
        </button>
        {box ? null : <span class="hint">Drag a box over details to keep, such as the face.</span>}
      </div>
    </>
  );
}

export function ReferencePanel() {
  const settings = reference.value;
  const boxed = referenceBox.value !== null;

  return (
    <div class="refpanel">
      <Picture />

      {boxed ? (
        <>
          <Segmented
            label="Boxed details"
            value={settings.follow}
            options={[
              { value: true, label: "Free" },
              { value: false, label: "Fixed" },
            ]}
            onChange={(follow) => setReference({ follow })}
            hint={
              settings.follow
                ? "They can move, for a new angle or expression."
                : "They stay where they are in the picture."
            }
          />
          <Slider
            label="Detail strength"
            value={settings.detail}
            min={0}
            max={1}
            step={0.01}
            onChange={(detail) => setReference({ detail })}
          />
        </>
      ) : null}

      <Segmented
        label="Strength"
        value={strengthOf(settings)}
        // New expression works on boxed details and does nothing without them
        options={STRENGTHS.filter((item) => boxed || item.value !== "expression")}
        onChange={(value) => setReference(STRENGTHS.find((item) => item.value === value)?.set ?? {})}
      />

      <Field
        label="Output style"
        hint={
          settings.medium === "prompt"
            ? undefined
            : "Adds style tags to your prompt, and 3D tags to the negative, for this run only."
        }
      >
        <Select
          label="Output style"
          value={settings.medium}
          options={MEDIA}
          onChange={(medium) => setReference(withMedium(medium))}
        />
      </Field>

      <div class="grid3">
        <Slider
          label="Character"
          value={settings.character}
          min={0}
          max={1}
          step={0.01}
          onChange={(character) => setReference({ character })}
        />
        <Slider
          label="Reference style"
          value={settings.style}
          min={0}
          max={1}
          step={0.01}
          onChange={(style) => setReference({ style })}
        />
        <Slider
          label="Color"
          value={settings.color}
          min={0}
          max={1}
          step={0.01}
          onChange={(color) => setReference({ color })}
        />
      </div>
      <div class="grid2">
        <Slider
          label="Start"
          value={settings.start}
          min={0}
          max={0.8}
          step={0.01}
          onChange={(start) => setReference({ start })}
          hint="Higher gives your prompt more say over the pose."
        />
        <Slider
          label="Layout"
          value={settings.layout}
          min={0}
          max={0.6}
          step={0.01}
          onChange={(layout) => setReference({ layout })}
          hint="Borrows the picture's framing. Lower it if the old pose or background shows."
        />
      </div>

      <p class="hint">
        SDXL checkpoints only. Images take longer and use more VRAM. Presets save these settings, not
        the picture.
      </p>
    </div>
  );
}
