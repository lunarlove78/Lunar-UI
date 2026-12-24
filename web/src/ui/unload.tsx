import { useState } from "preact/hooks";
import { api } from "../lib/api";
import { loadModels, reportError, say, type Tab } from "../lib/store";

export type UnloadScope = "gen" | "tagger";

const GEN_TABS: ReadonlySet<Tab> = new Set<Tab>([
  "txt2img",
  "img2img",
  "inpaint",
  "sketch",
  "extras",
  "validation",
]);

/** Which models a tab's unload button is about, or null where it has none. */
export function unloadScope(tab: Tab): UnloadScope | null {
  if (tab === "tagger") return "tagger";
  return GEN_TABS.has(tab) ? "gen" : null;
}

/**
 * Unload one side's models and leave the other side's, and any training run,
 * alone. Stop & Unload All beside Generate is still the one that stops a job.
 */
export function UnloadButton({ scope }: { scope: UnloadScope }) {
  const [busy, setBusy] = useState(false);
  const which = scope === "gen" ? "generation" : "tagger";

  const run = async () => {
    setBusy(true);
    try {
      await api.unload(scope);
      say("info", `${which} models unloaded`);
      if (scope === "gen") await loadModels();
    } catch (error) {
      reportError(error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <button
      type="button"
      class="unloadbtn"
      disabled={busy}
      onClick={() => void run()}
      title={`Unload all ${which} models and free their VRAM`}
    >
      Unload models
    </button>
  );
}
