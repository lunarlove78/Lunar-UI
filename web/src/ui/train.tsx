import { useEffect, useRef, useState } from "preact/hooks";
import { training } from "../lib/store";

/**
 * The trainer's colour names, from Lunar's. Its page has its own stylesheet
 * with the same palette under other names, so a theme picked in Settings only
 * has to be translated. The mixes are the trainer's own in-between tones.
 */
const TRAINER_TOKENS: Record<string, string> = {
  "--ink": "var(--l-ink)",
  "--ink-2": "var(--l-panel)",
  "--panel": "var(--l-panel)",
  "--panel-2": "var(--l-panel-hi)",
  "--well": "var(--l-ink)",
  "--selected": "var(--l-panel-lift)",
  "--edge": "color-mix(in srgb, var(--l-line) 9%, var(--l-panel))",
  "--edge-2": "color-mix(in srgb, var(--l-line) 19%, var(--l-panel))",
  "--action": "color-mix(in srgb, var(--l-bone) 33%, var(--l-panel))",
  "--action-hover": "color-mix(in srgb, var(--l-bone) 43%, var(--l-panel))",
  "--text": "var(--l-bone)",
  "--text-2": "var(--l-dim)",
  "--text-3": "var(--l-quiet)",
  "--bone": "var(--l-dim)",
  "--bone-dim": "color-mix(in srgb, var(--l-dim) 65%, var(--l-panel))",
  "--bone-wash": "color-mix(in srgb, var(--l-panel-lift) 50%, transparent)",
  "--red": "var(--l-alert)",
  "--amber": "var(--l-work)",
};

const LUNAR_TOKENS = [
  "ink", "panel", "panel-hi", "panel-lift", "bone", "dim", "quiet", "line", "work", "alert",
];

function paint(frame: HTMLIFrameElement): void {
  const target = frame.contentDocument?.documentElement;
  if (!target) return;
  const colours = getComputedStyle(document.documentElement);
  for (const name of LUNAR_TOKENS) {
    target.style.setProperty(`--l-${name}`, colours.getPropertyValue(`--${name}`).trim());
  }
  for (const [name, value] of Object.entries(TRAINER_TOKENS)) {
    target.style.setProperty(name, value);
  }
}

const LOOPBACK = new Set(["127.0.0.1", "localhost", "[::1]"]);

/**
 * The trainer's own page, whole. It is loaded the first time the tab is opened
 * and then only hidden, so a half-filled form, an open drawer and the log all
 * survive a trip to the generation tabs.
 */
export function TrainFrame({ shown }: { shown: boolean }) {
  const [opened, setOpened] = useState(shown);
  const frame = useRef<HTMLIFrameElement>(null);

  useEffect(() => {
    if (shown) setOpened(true);
  }, [shown]);

  // The theme is written as inline properties on the root element, live as
  // the editor is dragged about.
  useEffect(() => {
    const watch = new MutationObserver(() => frame.current && paint(frame.current));
    watch.observe(document.documentElement, { attributes: true, attributeFilter: ["style"] });
    return () => watch.disconnect();
  }, []);

  if (!opened) return null;

  const state = training.value;
  const local = LOOPBACK.has(location.hostname);
  const blocked = !local
    ? "Training can only be used on the PC Lunar runs on. Open it there at 127.0.0.1."
    : state && !state.available
      ? "The trainer could not be loaded. The reason is in logs/lunar.log."
      : null;

  return (
    <div class="trainwrap" hidden={!shown}>
      {blocked ? (
        <p class="trainnote">{blocked}</p>
      ) : (
        <>
          {state && !state.installed ? (
            <p class="trainnote">
              The training environment is not installed yet. Close Lunar and run Install-Update.bat,
              then start Lunar again.
            </p>
          ) : null}
          <iframe
            ref={frame}
            src="/train/"
            title="Train"
            onLoad={(event) => paint(event.currentTarget)}
          />
        </>
      )}
    </div>
  );
}
