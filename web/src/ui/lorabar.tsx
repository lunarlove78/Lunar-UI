/**
 * The extra networks a job is carrying, on the sub-tab row.
 *
 * A LoRA used to be a tag you typed and then had to find again to change; here
 * it is a name with a weight box, visible from both sub-tabs, so the files a
 * job is using are readable at a glance and removable in one click. The tags
 * themselves are written when the request is built, which is why nothing in
 * here touches the prompt.
 *
 * It rides on the sub-tab row for the same reason the preset cluster rides on
 * the tab row: it belongs to the form under it, and a bar of its own would
 * cost a strip of height on every screen, selected or not.
 */

import { useEffect } from "preact/hooks";
import { isMissing } from "../lib/networks";
import { fields, loadNetworks, networks, setField } from "../lib/store";
import { NumberBox } from "./controls";

export function LoraBar() {
  const { loras, embeddings } = fields.value;
  const catalogue = networks.value.lora;
  const wantsCatalogue = loras.length > 0 && catalogue === null;

  // Whether a name is missing can only be said once the catalogue is in; the
  // LoRA sheet is the usual way it gets loaded, and an imported prompt can fill
  // the bar without it ever being opened.
  useEffect(() => {
    if (wantsCatalogue) void loadNetworks("lora");
  }, [wantsCatalogue]);

  // Nothing selected is the usual case, and the row must be exactly as tall
  // then as it was before the bar existed.
  if (!loras.length && !embeddings.length) return null;

  const setWeight = (name: string, weight: number) =>
    setField(
      "loras",
      loras.map((entry) => (entry.name === name ? { ...entry, weight } : entry)),
    );

  const dropLora = (name: string) =>
    setField(
      "loras",
      loras.filter((entry) => entry.name !== name),
    );

  const dropEmbedding = (name: string) =>
    setField(
      "embeddings",
      embeddings.filter((entry) => entry.name !== name),
    );

  return (
    <div class="lorabar" aria-label="Selected networks">
      {loras.map((entry) => {
        const gone = isMissing(entry, catalogue);
        return (
          <span key={entry.name} class="loraheld" data-missing={gone ? "true" : undefined}>
            <span
              class="loraname"
              title={
                gone
                  ? `${entry.name}: not in your LoRA folders, so it is left out when you generate`
                  : entry.name
              }
            >
              {entry.stem}
            </span>
            {gone ? <span class="loramiss">missing</span> : null}
            <NumberBox
              label={`Weight for ${entry.stem}`}
              value={entry.weight}
              min={-5}
              max={5}
              step={0.05}
              onChange={(value) => setWeight(entry.name, value)}
            />
            <button
              type="button"
              class="loradrop"
              aria-label={`Remove ${entry.stem}`}
              onClick={() => dropLora(entry.name)}
            >
              &times;
            </button>
          </span>
        );
      })}

      {embeddings.map((entry) => (
        <span key={entry.name} class="loraheld">
          <span class="loraname" title={entry.name}>
            {entry.stem}
          </span>
          {/* which box it goes in, said in the quiet tier rather than by a
              second control: it is decided at the click and read here */}
          {entry.negative ? <span class="loraside">neg</span> : null}
          <button
            type="button"
            class="loradrop"
            aria-label={`Remove ${entry.stem}`}
            onClick={() => dropEmbedding(entry.name)}
          >
            &times;
          </button>
        </span>
      ))}
    </div>
  );
}
