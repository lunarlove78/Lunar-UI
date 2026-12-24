/** The one folder box the Tagger's tabs share, at the right end of their bar. */
import { useEffect, useRef } from "preact/hooks";
import { datasetFolder, setDatasetFolder } from "../lib/datasetfolder";
import {
  checkTrainFolder, folderSummary, recountTrainFolder, trainFolder, trainFolderBusy, trainFolderError,
} from "../lib/trainfolder";
import { IconButton } from "./controls";
import { Refresh } from "./icons";

/** How long typing has to pause before the path is looked at. */
const SETTLE_MS = 500;

export function TrainFolderBox() {
  const timer = useRef<ReturnType<typeof setTimeout>>();
  const check = () => {
    clearTimeout(timer.current);
    timer.current = undefined;
    void checkTrainFolder();
  };
  useEffect(() => {
    if (trainFolder.value) void recountTrainFolder();
    else void checkTrainFolder();
    return () => { if (timer.current !== undefined) check(); };
  }, []);

  return (
    <div class="trainfolder">
      <input
        type="text"
        aria-label="Train folder"
        aria-describedby="trainfolder-note"
        aria-invalid={!!trainFolderError.value}
        placeholder="Path to the train folder"
        title="The folder that holds your numbered folders, such as 1_mychar. Same path as in Train."
        spellcheck={false}
        autocomplete="off"
        value={datasetFolder.value}
        onInput={(event) => {
          setDatasetFolder(event.currentTarget.value);
          clearTimeout(timer.current);
          timer.current = setTimeout(check, SETTLE_MS);
        }}
        onKeyDown={(event) => { if (event.key === "Enter") check(); }}
      />
      <IconButton label="Read the folder again" disabled={trainFolderBusy.value || !datasetFolder.value.trim()} onClick={check}>
        <Refresh />
      </IconButton>
    </div>
  );
}

/** What the path turned out to hold, under the bar. */
export function TrainFolderNote() {
  const found = trainFolder.value;
  const error = trainFolderError.value;
  return (
    <div class="trainfolder-note" id="trainfolder-note" role="status" data-bad={!!error}>
      {error ? error : found ? (
        <>
          <span class="found" title={found.folders.map((item) => `${item.name}: ${item.count}`).join("\n")}>{folderSummary(found)}</span>
          {found.notes.map((note) => <span key={note}>{note}</span>)}
        </>
      ) : trainFolderBusy.value ? "Reading the folder" : "Enter the folder that holds your numbered folders, such as 1_mychar."}
    </div>
  );
}
