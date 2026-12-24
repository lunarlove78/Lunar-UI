import { signal } from "@preact/signals";
import { useEffect, useRef, useState } from "preact/hooks";
import { ApiError, api, isMissing, type TagParseError } from "../lib/api";
import { flashLabel, reportError, say, saveFlash } from "../lib/store";
import { useDismiss } from "./dismiss";

/** Last saved file, shared so every prompt's Remove all follows edits. */
export const myTagsText = signal("");

export async function refreshMyTags(): Promise<void> {
  const got = await api.myTags();
  if (!isMissing(got)) myTagsText.value = got.text;
}

export function MyTagsPanel({ toggle, onClose }: { toggle: HTMLElement | null; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  useDismiss(box, toggle, onClose);
  return (
    <div class="mytagspanel" ref={box} role="dialog" aria-label="My tags editor">
      <MyTags />
    </div>
  );
}

/** The shared file editor, including the server's per-line parse errors. */
const MYTAGS_FLASH = "my-tags";

export function MyTags() {
  const [text, setText] = useState<string | null>(null);
  const [errors, setErrors] = useState<TagParseError[]>([]);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    setBusy(true);
    try {
      const got = await api.myTags();
      const loaded = isMissing(got) ? "" : got.text;
      setText(loaded);
      myTagsText.value = loaded;
      setErrors([]);
    } catch (error) {
      reportError(error);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const save = async () => {
    if (text === null) return;
    setBusy(true);
    try {
      const done = await api.writeMyTags(text);
      if (isMissing(done)) {
        say("warn", "this build of the server cannot save my tags");
        return;
      }
      myTagsText.value = text;
      setErrors(done.errors ?? []);
      flashLabel(
        MYTAGS_FLASH,
        done.errors?.length ? `Saved, ${done.errors.length} line(s) skipped` : "Saved",
      );
    } catch (error) {
      if (error instanceof ApiError && error.status === 403) {
        say("warn", "my tags can only be saved from the machine the server runs on");
      } else {
        reportError(error);
      }
    } finally {
      setBusy(false);
    }
  };

  const flash = saveFlash.value?.key === MYTAGS_FLASH ? saveFlash.value.text : null;

  return (
    <div class="mytags">
      <div style={{ fontSize: 14.5 }}>My tags</div>
      <div class="hint">
        One per line: <span class="mono">tag</span>,{" "}
        <span class="mono">tag, category, alias1|alias2</span>, or a replacement{" "}
        <span class="mono">mq =&gt; masterpiece, best quality</span>. Lines starting with #
        are ignored.
      </div>
      <textarea
        aria-label="My tags"
        spellcheck={false}
        disabled={busy || text === null}
        placeholder="my_own_tag, Character, mine|mc"
        value={text ?? ""}
        onInput={(event) => setText((event.currentTarget as HTMLTextAreaElement).value)}
      />
      <div class="row">
        <button
          type="button"
          class="btn"
          disabled={busy || text === null}
          onClick={() => void save()}
        >
          {flash ?? "Save my tags"}
        </button>
        <button type="button" class="btn" disabled={busy} onClick={() => void load()}>
          Reload
        </button>
      </div>
      {errors.length ? (
        <ul class="bad">
          {errors.map((bad) => (
            <li key={bad.line}>
              line {bad.line}: {bad.message}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

