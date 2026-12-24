import { useEffect } from "preact/hooks";
import {
  arrowDirection,
  arrowsBlocked,
  galleryTabOf,
  lightboxAction,
  nextSelection,
} from "./lib/arrows";
import { startLive } from "./lib/live";
import { adjustWeight, moveChunk } from "./lib/prompt";
import { viewedIndex, viewedList } from "./lib/outputs";
import {
  generate,
  genTab,
  lightbox,
  loadEngineLists,
  loadGenPresets,
  loadModels,
  loadSchema,
  loadSettings,
  notice,
  outputs,
  saveImages,
  selectViewed,
  setField,
  setSubTab,
  subTab,
  tab,
} from "./lib/store";
import { BrowserOverlays, BrowserPanel, BrowserView } from "./ui/browser";
import { ExtrasPanel } from "./ui/extras";
import { GenPresetBar } from "./ui/genpresets";
import { carriesFiles } from "./ui/imagewell";
import { Img2ImgPanel } from "./ui/img2img";
import { PngInfoPanel, PngInfoParams } from "./ui/pnginfo";
import { NetworksButton } from "./ui/networks";
import { LoraBar } from "./ui/lorabar";
import { Lightbox, Output } from "./ui/output";
import { Params } from "./ui/params";
import { PromptRow } from "./ui/promptrow";
import { SendMenuOverlay } from "./ui/sendmenu";
import { ClearTempButton, Settings } from "./ui/settings";
import { ExtrasDefaults } from "./ui/extrasdefaults";
import { LoraSetsButton } from "./ui/lorasets";
import { PromptsButton } from "./ui/savedprompts";
import { SketchPanel } from "./ui/sketch";
import { LeaveTrain, TabButton, ToolsTab, TrainTab } from "./ui/tabstrip";
import { TaggerOutput, TaggerPanel } from "./ui/tagger";
import { TrainFolderBox, TrainFolderNote } from "./ui/trainfolder";
import { UtilityPanel } from "./ui/utility";
import { ResizeOutput, ResizePanel, taggerSub, setTaggerSub, type TaggerSub } from "./ui/taggerresize";
import { ImageEdit } from "./ui/imageedit";
import { TopBar } from "./ui/topbar";
import { TrainFrame } from "./ui/train";
import { UnloadButton, unloadScope } from "./ui/unload";
import { ValidationPanel, ValidationResults } from "./ui/validation";
import { Tune } from "./ui/icons";
import type { Tab } from "./lib/store";

/** The tab Settings was opened from, so its button can take you back. */
let beforeSettings: Tab = "txt2img";

function toggleSettings(): void {
  if (tab.value === "settings") {
    tab.value = beforeSettings;
    return;
  }
  beforeSettings = tab.value;
  tab.value = "settings";
}

const TAGGER_SUBTABS: { id: TaggerSub; label: string }[] = [
  { id: "imageedit", label: "Image Edit" },
  { id: "resize", label: "Resize" },
  { id: "tag", label: "Tag" },
];

// One tab, and it is the form: the networks browse moved into the LORA
// popup at the other end of this row, so there is nothing to switch to.
const SUBTABS: { id: typeof subTab.value; label: string }[] = [
  { id: "generation", label: "Generation" },
];

/**
 * Left and right walk the gallery of the tab in view, when nothing else has
 * a claim on the keystroke. Handled here rather than on the gallery itself
 * because the thumbnails are rarely what is focused; the point is to flick
 * through results while the form still has the caret.
 */
function walkGallery(event: KeyboardEvent): boolean {
  const direction = arrowDirection(event.key);
  if (direction === null) return false;

  // A full size image is its own view; moving the strip behind it would
  // change a selection nobody can see.
  if (lightbox.value !== null) return false;

  const which = galleryTabOf(tab.value);
  if (!which) return false;

  // The mask canvas and the source box own their own arrows.
  if (arrowsBlocked(arrowTargetNow(), event)) return false;

  const state = outputs.value[which];
  const next = nextSelection(viewedIndex(state), viewedList(state).length, direction);
  if (next === null) return false;

  event.preventDefault();
  selectViewed(which, next);
  return true;
}

/** Where the keystroke happened, as the arrow rules want it. */
function arrowTargetNow() {
  const focused = document.activeElement as HTMLElement | null;
  return {
    tag: focused?.tagName.toLowerCase() ?? "",
    editable: !!focused?.isContentEditable,
    inSource: !!focused?.closest?.(".srcbox"),
  };
}

/**
 * While the full size image is up it takes the arrows for itself, stepping
 * the gallery underneath in step so the selection is where the eye left it,
 * and `S` keeps the picture on show without reaching for the button.
 */
function walkLightbox(event: KeyboardEvent): boolean {
  const index = lightbox.value;
  if (index === null) return false;

  const which = galleryTabOf(tab.value);
  if (!which) return false;

  const state = outputs.value[which];
  const list = viewedList(state);
  const action = lightboxAction(event.key, index, list.length, arrowTargetNow(), event);
  if (!action) return false;

  event.preventDefault();
  if (action.kind === "step") {
    lightbox.value = action.index;
    selectViewed(which, action.index);
    return true;
  }
  void saveImages(`${which}:one`, [list[index]]);
  return true;
}

/** The prompt box the caret is in, if it is in one. */
function activePromptBox(): HTMLTextAreaElement | null {
  const element = document.activeElement;
  if (element instanceof HTMLTextAreaElement && element.dataset.prompt) return element;
  return null;
}

function useKeyboard(): void {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      // Esc closes the lightbox and nothing else: a job is stopped with the
      // Stop button, never by a key pressed to close something.
      if (event.key === "Escape") {
        if (lightbox.value !== null) {
          lightbox.value = null;
          event.preventDefault();
        }
        return;
      }

      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        void generate();
        return;
      }

      if (walkLightbox(event)) return;
      if (walkGallery(event)) return;

      const box = activePromptBox();
      if (!box) return;
      const which = box.dataset.prompt as "prompt" | "negative_prompt";

      const apply = (edit: { text: string; start: number; end: number } | null) => {
        if (!edit) return;
        event.preventDefault();
        setField(which, edit.text);
        // Write straight to the element too, so the caret lands before Preact
        // diffs the value back in and the selection is never lost.
        box.value = edit.text;
        box.setSelectionRange(edit.start, edit.end);
      };

      if ((event.ctrlKey || event.metaKey) && (event.key === "ArrowUp" || event.key === "ArrowDown")) {
        apply(
          adjustWeight(
            box.value,
            box.selectionStart ?? 0,
            box.selectionEnd ?? 0,
            event.key === "ArrowUp" ? 1 : -1,
          ),
        );
        return;
      }

      if (event.altKey && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
        apply(moveChunk(box.value, box.selectionStart ?? 0, event.key === "ArrowRight" ? 1 : -1));
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);
}

/**
 * Swallow file drags that nothing else took.
 *
 * Every well and every canvas stops its own drop, but a file let go anywhere
 * else made the browser leave the page and open the image, taking the whole
 * session with it. This sits on the window, so it runs last: the component
 * handlers have already had the event by the time it gets here, and a drag of
 * plain text -- inside a prompt box, say -- is left entirely alone.
 */
function useFileDropGuard(): void {
  useEffect(() => {
    const swallow = (event: DragEvent) => {
      if (carriesFiles(event)) event.preventDefault();
    };
    window.addEventListener("dragover", swallow);
    window.addEventListener("drop", swallow);
    return () => {
      window.removeEventListener("dragover", swallow);
      window.removeEventListener("drop", swallow);
    };
  }, []);
}

export function App() {
  useKeyboard();
  useFileDropGuard();

  useEffect(() => {
    void loadModels();
    void loadEngineLists();
    // True: each generation tab starts from the preset it nominates. This is
    // what replaces restoring the form from the last session.
    void loadGenPresets(true);
    void loadSettings();
    void loadSchema();
    return startLive();
  }, []);

  const current = tab.value;
  const sub = subTab.value;
  const message = notice.value;
  /** The tab the preset cluster acts on, or null where there is no form. */
  const gen =
    current === "txt2img" || current === "img2img" || current === "inpaint" ? current : null;
  /** Which picture tab is in view, if either. */
  const picture = current === "img2img" || current === "inpaint" ? current : null;
  const unload = unloadScope(current);
  const inTrain = current === "train";

  return (
    <>
      {inTrain ? null : <TopBar />}

      <nav class="tabs" role="tablist" aria-label="Sections">
        {inTrain ? (
          /* the trainer has the window to itself: only the way back is left */
          <>
            <LeaveTrain />
            <TrainTab />
          </>
        ) : (
          <>
            <TabButton id="txt2img">txt2img</TabButton>
            <TabButton id="img2img">img2img</TabButton>
            <TabButton id="inpaint">Inpaint</TabButton>
            <TabButton id="sketch">Sketch</TabButton>
            <ToolsTab />
            {/* training is its own side of the app: its own page, its own models */}
            <span class="tabsep" aria-hidden="true" />
            <TrainTab />
            <span class="tabsep" aria-hidden="true" />
            <TabButton id="tagger">Tagger</TabButton>
            <TabButton id="validation">Validation</TabButton>
          </>
        )}

        {/* The toast lives in the tab strip: it is always on screen, on
            every tab, and it can never come down over the controls in the
            left column the way a floating one did. It takes the right end
            when there is nothing beside it, and sits left of the presets
            when there is. */}
        {message ? (
          <div
            class="notice"
            data-loose={!gen}
            data-tone={message.tone}
            role="status"
            title={message.text}
          >
            {message.text}
          </div>
        ) : null}

        {/* Only the tabs that have a form to save carry the preset menu, and
            it always operates on the tab it is sitting on. Keyed by tab so a
            half-typed name cannot follow you across. Settings is the mark at
            the very end, on every tab: a second press goes back to where
            you were. */}
        {inTrain ? null : (
          <div class="tabtail">
            {gen ? <GenPresetBar key={gen} tab={gen} /> : null}
            {current === "extras" ? <ExtrasDefaults /> : null}
            {unload ? <UnloadButton key={unload} scope={unload} /> : null}
            <TabButton id="browser">Browser</TabButton>
            <ClearTempButton />
            <button
              type="button"
              class="icon-btn bigmark settingsbtn"
              title="Settings"
              aria-label="Settings"
              aria-pressed={current === "settings"}
              onClick={toggleSettings}
            >
              {/* drawn to the frame: the viewBox is the glyph's own extent */}
              <Tune size={28} viewBox="2.2 2.2 11.6 11.6" stroke-width={0.75} />
            </button>
          </div>
        )}
      </nav>

      <TrainFrame shown={inTrain} />

      <main class="page" hidden={inTrain}>
        {inTrain ? null : current === "settings" ? (
          <Settings />
        ) : current === "sketch" ? (
          /* no prompt, no seed, no gallery: the sheet is the whole tab, and it
             takes the page's width rather than half of it */
          <SketchPanel />
        ) : current === "extras" ? (
          /* no prompt, no seed, no sampler: the picture and the two
             upscalers are the whole of the left column */
          <div class="cols">
            <ExtrasPanel />
            <Output which="extras" />
          </div>
        ) : current === "pnginfo" ? (
          <div class="cols">
            <PngInfoPanel />
            <PngInfoParams />
          </div>
        ) : current === "browser" ? (
          /* the folders and the search on the left, the grid on the right */
          <div class="cols">
            <BrowserPanel />
            <BrowserView />
          </div>
        ) : current === "validation" ? (
          <>
            <PromptRow />
            <div class="subtabs" aria-label="Validation networks">
              <LoraSetsButton />
              <PromptsButton />
              <LoraBar />
              <NetworksButton />
            </div>
            <div class="validation-layout">
              <div><ValidationPanel /><Params /></div>
              <ValidationResults />
            </div>
          </>
        ) : current === "tagger" ? (
          /* Three jobs on one dataset folder, in the order they are done. All
             of them work in place on the folder named at the end of the bar. */
          <>
            <div class="subtabs" role="tablist" aria-label="Tagger tools">
              {TAGGER_SUBTABS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={taggerSub.value === item.id}
                  onClick={() => setTaggerSub(item.id)}
                >
                  {item.label}
                </button>
              ))}
              <TrainFolderBox />
            </div>
            <TrainFolderNote />
            <div class="cols">
              {taggerSub.value === "resize" ? (
                <>
                  <ResizePanel />
                  <ResizeOutput />
                </>
              ) : taggerSub.value === "imageedit" ? (
                <div class="tagger-imageedit">
                  <ImageEdit />
                </div>
              ) : (
                <>
                  <TaggerPanel />
                  <TaggerOutput />
                </>
              )}
            </div>
          </>
        ) : current === "utility" ? (
          <UtilityPanel />
        ) : (
          <>
            <PromptRow />

            <div class="subtabs" role="tablist" aria-label="txt2img panels">
              {SUBTABS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={sub === item.id}
                  onClick={() => setSubTab(item.id)}
                >
                  {item.label}
                </button>
              ))}
              {/* two lists to take from, beside the tab they are used on */}
              <span class="tabsep" aria-hidden="true" />
              <LoraSetsButton />
              <PromptsButton />
              {/* the files the job is carrying, then the sheet they come out
                  of: the pair sits at the right end of the row */}
              <LoraBar />
              <NetworksButton />
            </div>

            <div class="cols">
              <div>
                {/* A picture tab adds its own subject above the shared params.
                    The mode is the tab: Inpaint is the one with the brush. */}
                {picture ? <Img2ImgPanel key={picture} mode={picture} /> : null}
                <Params />
              </div>
              <Output which={genTab.value === "validation" ? "txt2img" : genTab.value} />
            </div>
          </>
        )}
      </main>

      {current !== "validation" ? <Lightbox which={genTab.value === "validation" ? "txt2img" : genTab.value} /> : null}
      {current === "browser" ? <BrowserOverlays /> : null}
      {/* Every tab has a Send button somewhere, and the list it opens has to
          hang outside the panel that holds it: a panel cut to its chamfer
          would trim a fixed child to its own edge. */}
      <SendMenuOverlay />
    </>
  );
}
