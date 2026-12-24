/** One input folder for both Tagger forms, migrated before either loads. */
import { signal } from "@preact/signals";
import { load, save } from "./persist";

export function migratedFolder(tag: unknown, resize: unknown): string {
  const input = (value: unknown) => {
    const dir = (value as { input_dir?: unknown } | null)?.input_dir;
    return typeof dir === "string" && dir.trim() ? dir : "";
  };
  return input(tag) || input(resize);
}

export const datasetFolder = signal(load("datasetFolder", migratedFolder(
  load("taggerConfig", {}), load("resizeForm", {}),
)));
save("datasetFolder", datasetFolder.value);

export function setDatasetFolder(dir: string): void {
  datasetFolder.value = dir;
  save("datasetFolder", dir);
}
