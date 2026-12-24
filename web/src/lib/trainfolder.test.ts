import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "./api";
import { datasetFolder } from "./datasetfolder";
import type { TaggerScanResult } from "./tagger";
import {
  byFolder, checkTrainFolder, folderSummary, recountTrainFolder, trainFolder, trainFolderError, trainFolderRevision,
} from "./trainfolder";

function scan(input_dir: string, count = 2): TaggerScanResult {
  return { ok: true, input_dir, count, with_txt: 0, sample: [], notes: [], folders: [{ name: "1_x", count }] };
}

afterEach(() => {
  vi.restoreAllMocks();
  datasetFolder.value = "";
  trainFolder.value = null;
  trainFolderError.value = "";
});

describe("the shared train folder", () => {
  it("only lets the last path asked about in", async () => {
    let first!: (value: TaggerScanResult) => void;
    vi.spyOn(api, "taggerScan").mockImplementation(({ input_dir }) =>
      input_dir === "D:/old" ? new Promise((resolve) => { first = resolve; }) : Promise.resolve(scan(input_dir)));
    datasetFolder.value = "D:/old";
    const slow = checkTrainFolder();
    datasetFolder.value = " D:/new ";
    await checkTrainFolder();
    first(scan("D:/old"));
    await slow;
    expect(trainFolder.value?.input_dir).toBe("D:/new");
  });

  it("closes the folder and says why when it cannot be used", async () => {
    trainFolder.value = scan("D:/set");
    vi.spyOn(api, "taggerScan").mockRejectedValue(new Error("No dataset folders found."));
    datasetFolder.value = "D:/typo";
    await checkTrainFolder();
    expect(trainFolder.value).toBeNull();
    expect(trainFolderError.value).toBe("No dataset folders found.");
  });

  it("recounts without making the tabs read again, and stays open once empty", async () => {
    trainFolder.value = scan("D:/set");
    const revision = trainFolderRevision.value;
    const spy = vi.spyOn(api, "taggerScan").mockResolvedValue(scan("D:/set", 1));
    await recountTrainFolder();
    expect(trainFolder.value?.count).toBe(1);
    spy.mockRejectedValue(new Error("No dataset folders found."));
    await recountTrainFolder();
    expect(trainFolder.value).toMatchObject({ input_dir: "D:/set", count: 0 });
    expect(trainFolderRevision.value).toBe(revision);
  });

  it("counts and groups by folder", () => {
    expect(folderSummary(scan("", 1))).toBe("1 folder, 1 image");
    expect(folderSummary({ count: 0, folders: [] })).toBe("0 folders, 0 images");
    const groups = byFolder([{ rel: "1_a/x.png" }, { rel: "1_a/y.png" }, { rel: "2_b/x.png" }]);
    expect(groups.map((group) => [group.folder, group.items.length])).toEqual([["1_a", 2], ["2_b", 1]]);
  });
});
