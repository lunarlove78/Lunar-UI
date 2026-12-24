import { afterEach, describe, expect, it, vi } from "vitest";
import { migratedFolder } from "./datasetfolder";

afterEach(() => { vi.unstubAllGlobals(); });
describe("shared dataset folder", () => {
  it("migrates Tag before Resize and tolerates malformed old forms", () => {
    expect(migratedFolder({ input_dir: "tag" }, { input_dir: "resize" })).toBe("tag");
    expect(migratedFolder({ input_dir: " " }, { input_dir: "resize" })).toBe("resize");
    expect(migratedFolder(null, { input_dir: 42 })).toBe("");
  });
  it("persists the migration and keeps an intentionally cleared shared folder", async () => {
    vi.resetModules();
    const saved = new Map([["lunar.taggerConfig", '{"input_dir":"tag"}'], ["lunar.resizeForm", '{"input_dir":"resize"}']]);
    vi.stubGlobal("localStorage", { getItem: (key: string) => saved.get(key) ?? null, setItem: (key: string, value: string) => saved.set(key, value) });
    const first = await import("./datasetfolder");
    expect(first.datasetFolder.value).toBe("tag");
    first.setDatasetFolder("");
    vi.resetModules();
    const next = await import("./datasetfolder");
    expect(next.datasetFolder.value).toBe("");
  });
});
