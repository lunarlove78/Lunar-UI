/**
 * Extras: make one picture bigger.
 *
 * No prompt, no seed, no sampler and no checkpoint -- so no prompt row and no
 * form. The left column is the picture, the two ways of asking for a size and
 * the two upscalers; the right column is the same gallery the generation tabs
 * use, pointed at its own bucket.
 */

import {
  clearExtrasImage,
  extrasImage,
  extrasParams,
  fileToDataUrl,
  loadExtrasImage,
  reportError,
  runExtras,
  setExtrasParam,
} from "../lib/store";
import { ImageWell } from "./imagewell";
import { RunButton } from "./promptrow";
import { UpscaleFields } from "./upscalefields";

async function take(file: File): Promise<void> {
  try {
    await loadExtrasImage(await fileToDataUrl(file), file.name);
  } catch (error) {
    reportError(error);
  }
}

// ---------------------------------------------------------------------------
// the picture
// ---------------------------------------------------------------------------
function ExtrasSource() {
  const source = extrasImage.value;
  if (!source) {
    return (
      <ImageWell
        label="Drop an image, click to pick one, or paste with Ctrl+V"
        onFile={(file) => void take(file)}
      />
    );
  }

  return (
    <div class="srcbox srcstill">
      <img src={source.url} alt={source.name} />
      <button
        type="button"
        class="btn srcclear"
        title="Remove the image"
        onClick={clearExtrasImage}
      >
        Remove
      </button>
      <span class="srcmeta mono" title={source.name}>
        {source.width}&times;{source.height}
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// the knobs
// ---------------------------------------------------------------------------
function ExtrasControls() {
  const source = extrasImage.value;

  return (
    <div class="panel">
      <UpscaleFields
        params={extrasParams.value}
        source={source}
        onChange={(key, value) => setExtrasParam(key, value)}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------
export function ExtrasPanel() {
  const source = extrasImage.value;

  return (
    <div class="i2i">
      <ExtrasSource />

      <div class="extrasrun">
        <RunButton
          label="Upscale"
          disabled={!source}
          onRun={() => void runExtras()}
          title={
            source
              ? "Upscale this image (Ctrl+Enter)"
              : "Load an image first: Extras needs a picture to work on"
          }
        />
      </div>

      <ExtrasControls />
    </div>
  );
}
