import { useEffect, useRef, useState } from "preact/hooks";
import { api, MISSING, type JobImage } from "../lib/api";
import { rate, seconds } from "../lib/format";
import {
  selectedIndex,
  viewedImage,
  viewedIndex,
  viewedInfotext,
  viewedList,
  viewedSeed,
  viewedSource,
  type GenTab,
} from "../lib/outputs";
import {
  extrasImage,
  fields,
  flashLabel,
  hiresPass,
  lightbox,
  outputs,
  patchTabOutput,
  percent,
  progress,
  reportError,
  runningTab,
  saveFlash,
  saveImages,
  say,
  setSeedField,
  tabInitImage,
  urlToDataUrl,
  vramWarning,
} from "../lib/store";
import type { SendPayload } from "../lib/send";
import { applyParams } from "./imageinfo";
import { neighbours, preload } from "../lib/preload";
import {
  batchDetail,
  clearLog,
  clockTime,
  genLog,
  perBatchLabel,
  planLabel,
} from "../lib/genlog";
import { load, save } from "../lib/persist";
import { FullView } from "./fullview";
import { SendButton } from "./sendmenu";
import { Copy, Fill, Folder, Recycle, Save } from "./icons";

/** The label of a Save control: its own, or what the last save reported. */
function saveLabel(key: string, own: string): string {
  const flash = saveFlash.value;
  return flash?.key === key ? flash.text : own;
}

/**
 * One gallery picture, described for the Send menu.
 *
 * The URL is fetched into a data URL rather than passed along, so the source
 * survives the file being moved or the outputs folder being cleaned out
 * underneath it -- but only once a destination has been picked, which is why
 * both the pixels and the reading of the infotext are functions. The seeds do
 * not travel: a repaint that reuses the seed of the picture it started from is
 * a coincidence, not a default.
 */
function sendPayload(which: GenTab, image: JobImage, infotext: string): SendPayload {
  return {
    image: async () => ({
      dataUrl: await urlToDataUrl(image.url),
      name: image.name,
      relative: image.relative,
    }),
    params: infotext
      ? async () => {
          const read = await api.parseInfotext(infotext);
          return read.ok ? read.params : undefined;
        }
      : undefined,
    infotext: infotext || undefined,
    source: which,
  };
}

function Progress() {
  const { step, steps, itS, eta } = progress.value;
  const hires = hiresPass.value;

  return (
    <div class="progress">
      <div class="nums">
        <span>
          <b>{percent.value}%</b>
        </span>
        <span>
          step <b>{step}</b> / {steps || "—"}
        </span>
        <span>{rate(itS)}</span>
        <span>ETA {seconds(eta)}</span>
        {hires ? (
          <span>
            hires <b>{hires.upscaler}</b> {hires.width}&times;{hires.height}
          </span>
        ) : null}
      </div>
      <div class="strip">
        <i style={{ width: `${percent.value}%` }} />
      </div>
    </div>
  );
}

/**
 * The gallery, the live preview and the result bar for one generation tab.
 *
 * There is one component and two buckets of state: `which` says whose
 * pictures these are. A job is tagged with the tab that started it, so a run
 * kicked off on txt2img keeps reporting to txt2img even while img2img is the
 * tab in view, and neither tab ever shows the other's results.
 */
export function Output({ which }: { which: GenTab }) {
  const state = outputs.value[which];
  // The batch is what the job produced; the history strip is a flat row of
  // singles beside it. One of the two is being looked at, and everything on
  // this panel follows that one.
  const batch = state.images;
  const batchIndex = selectedIndex(state);
  const onBatch = viewedSource(state) === "batch";
  const index = viewedIndex(state);
  const current = viewedImage(state);
  const infotext = viewedInfotext(state);
  const seed = viewedSeed(state);

  // Only the job's own tab shows its progress and its preview, and only while
  // the panel is still following it: clicking a thumbnail mid-run stops the
  // next preview frame from painting over what you went to look at.
  const mine = runningTab.value === which;
  const following = state.followLive;
  const live = mine && following ? state.preview : null;
  const shown = live ?? current?.url;

  // The empty box holds the shape of what is coming. On Extras that is the
  // source's shape, not the form's: Extras has no width and height field.
  const source = which === "extras" ? extrasImage.value : null;
  const planned = source
    ? `${source.width} / ${source.height}`
    : `${fields.value.width} / ${fields.value.height}`;

  // A finished picture is measured, not predicted: a plot grid, an upscale or
  // a hires pass is nothing like the shape the form asked for, and a box cut
  // to the form's numbers would letterbox it into a strip. The form's shape
  // still holds the empty box and the live preview, which have no size yet.
  const [natural, setNatural] = useState<{ url: string; ratio: string } | null>(null);
  // While the next picture is still on its way the box keeps the shape of the
  // last one measured: stepping through a batch is one shape, and falling
  // back to the form's for a frame made every arrow press jump the panel.
  const measured = !live && current && natural ? natural.ratio : null;
  const ratio = measured ?? planned;

  // The pictures either side of this one are fetched and decoded now, so the
  // next arrow press has nothing to wait for.
  const list = viewedList(state);
  useEffect(() => {
    if (live) return;
    preload(neighbours(list, index).map((image) => image.url));
  }, [index, list.length, onBatch, !!live]);

  const measure = (event: { currentTarget: HTMLImageElement }) => {
    const image = event.currentTarget;
    if (live || !current || !image.naturalWidth || !image.naturalHeight) return;
    setNatural({ url: current.url, ratio: `${image.naturalWidth} / ${image.naturalHeight}` });
  };

  // A selection moved by the arrow keys can be off the end of the strip, so
  // the thumbnail comes to the pointer rather than the other way round.
  const strip = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // After the render has settled, not during it: the infotext under the strip is
    // rewritten by the same change, and scrolling to where the thumbnail was
    // about to be leaves it a few pixels under the edge.
    const soon = setTimeout(() => {
      strip.current?.children[batchIndex]?.scrollIntoView({ block: "nearest", inline: "nearest" });
    }, 0);
    return () => clearTimeout(soon);
  }, [batchIndex, batch.length]);

  const copyInfotext = async () => {
    if (!infotext) return;
    try {
      await navigator.clipboard.writeText(infotext);
      say("info", "infotext copied");
    } catch {
      say("warn", "the browser refused clipboard access");
    }
  };

  // One key per control per tab, so the button that was pressed is the one
  // that reports back and nothing else on the row changes.
  const oneKey = `${which}:one`;
  const allKey = `${which}:all`;

  /**
   * What Open folder reveals: the image on show, or -- on a picture tab whose
   * own gallery is still empty -- the file the source picture was sent from.
   */
  const sourceRelative =
    which === "img2img" || which === "inpaint"
      ? tabInitImage[which].value?.relative
      : undefined;
  const revealing = current?.relative ?? sourceRelative;

  const openFolder = async () => {
    // The path goes over as the server wrote it -- project-root-relative --
    // and whatever the server says went wrong is what the toast says. A
    // silently dead button is worse than a visible refusal.
    try {
      const result = await api.openFolder(revealing);
      if (result === MISSING) {
        say("warn", "this build cannot open folders");
        return;
      }
      say("info", "opened folder");
    } catch (error) {
      reportError(error);
    }
  };

  const openSavedFolder = async () => {
    // The server makes the folder if the first save has not happened yet, so
    // the button is never a dead end.
    try {
      const result = await api.openSavedFolder();
      if (result === MISSING) {
        say("warn", "this build cannot open folders");
        return;
      }
      say("info", "opened saved folder");
    } catch (error) {
      reportError(error);
    }
  };

  /**
   * A vertical wheel over the strip scrolls it sideways: there is nothing
   * below a one-row strip to scroll to, and the page would move instead.
   */
  const wheelStrip = (event: WheelEvent) => {
    const row = event.currentTarget as HTMLDivElement;
    if (!event.deltaY || row.scrollWidth <= row.clientWidth) return;
    event.preventDefault();
    row.scrollLeft += event.deltaY;
  };

  const reuseSeed = () => {
    if (seed === null) return;
    setSeedField("seed", seed);
    say("info", `seed ${seed}`);
  };

  const paramsKey = `${which}:params`;

  /**
   * Put the shown image's own parameters back into this tab's form. The text
   * is parsed by the server, the same reader PNG Info uses, so a pasted
   * infotext and a generated one are understood the same way.
   */
  const useParams = async () => {
    if (!infotext) {
      flashLabel(paramsKey, "No info");
      return;
    }
    try {
      const read = await api.parseInfotext(infotext);
      if (!read.ok) {
        flashLabel(paramsKey, "No info");
        return;
      }
      const count = applyParams(read.params, which === "extras" ? undefined : which);
      flashLabel(paramsKey, count ? `Applied ${count}` : "No info");
    } catch (error) {
      reportError(error);
    }
  };

  return (
    <div class="output">
      {vramWarning.value ? <div class="banner">{vramWarning.value}</div> : null}

      {mine ? <Progress /> : null}

      <div class="canvas" style={{ aspectRatio: ratio }}>
        {shown ? (
          <>
            {/* The picture takes the pointer itself, so it can be dragged out
                to a folder, another window or a well on this page; a plain
                click still opens it. The button under it is the keyboard's. */}
            <img
              src={shown}
              alt={current?.name ?? "live preview"}
              onLoad={measure}
              draggable={!!current && !live}
              data-open={!!current && !live}
              onClick={() => {
                if (current && !live) lightbox.value = index;
              }}
            />
            {current && !live ? (
              <button
                type="button"
                class="open"
                aria-label="Open the full size image"
                title="Open the full size image"
                onClick={() => (lightbox.value = index)}
              />
            ) : null}
          </>
        ) : (
          <p class="empty">{mine ? "waiting for the first preview" : "no image yet"}</p>
        )}
      </div>

      {batch.length > 1 ? (
        <div class="gallery" ref={strip}>
          {batch.map((image, i) => (
            <button
              key={image.url}
              type="button"
              aria-current={onBatch && i === batchIndex}
              aria-label={`Image ${i + 1} of ${batch.length}`}
              title={image.name}
              onClick={() =>
                patchTabOutput(which, { view: "batch", selected: i, followLive: false })
              }
            >
              <img src={image.url} alt="" loading="lazy" />
            </button>
          ))}
        </div>
      ) : null}

      {state.history.length ? (
        <div class="history" role="group" aria-label="Earlier images" onWheel={wheelStrip}>
          {state.history.map((item, i) => (
            <button
              key={item.image.url}
              type="button"
              aria-current={!onBatch && i === index}
              aria-label={`Earlier image ${i + 1} of ${state.history.length}`}
              title={item.image.name}
              onClick={() =>
                patchTabOutput(which, {
                  view: "history",
                  historySelected: i,
                  followLive: false,
                })
              }
            >
              <img src={item.image.url} alt="" loading="lazy" />
            </button>
          ))}
        </div>
      ) : null}

      <div class="outbar">
        {mine ? (
          <button
            type="button"
            class="btn"
            aria-pressed={following}
            title="Go back to watching the image being generated"
            onClick={() => patchTabOutput(which, { followLive: true })}
          >
            Live preview
          </button>
        ) : null}
        <button
          type="button"
          class="btn"
          title="Copy this image into the saved folder"
          disabled={!current}
          onClick={() => void saveImages(oneKey, current ? [current] : [])}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Save size={14} /> <span class="saylabel">{saveLabel(oneKey, "Save")}</span>
          </span>
        </button>
        {batch.length > 1 ? (
          <button
            type="button"
            class="btn"
            title="Copy every image in this batch into the saved folder"
            onClick={() => void saveImages(allKey, batch)}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
              <Save size={14} />{" "}
              <span class="saylabel wide">{saveLabel(allKey, "Save all")}</span>
            </span>
          </button>
        ) : null}
        <button
          type="button"
          class="btn"
          disabled={!revealing}
          onClick={() => void openFolder()}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Folder size={14} /> Open folder
          </span>
        </button>
        <button
          type="button"
          class="btn"
          title="Open the folder saved images are copied to"
          onClick={() => void openSavedFolder()}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Folder size={14} /> Saved folder
          </span>
        </button>
        <button type="button" class="btn" disabled={!infotext} onClick={() => void copyInfotext()}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Copy size={14} /> Copy infotext
          </span>
        </button>
        <button type="button" class="btn" disabled={seed === null} onClick={reuseSeed}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Recycle size={14} /> Reuse seed
          </span>
        </button>
        <button
          type="button"
          class="btn"
          title="Put this image's parameters into the form"
          disabled={!infotext}
          onClick={() => void useParams()}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Fill size={14} />{" "}
            <span class="saylabel">{saveLabel(paramsKey, "Use params")}</span>
          </span>
        </button>
        {current ? <SendButton payload={sendPayload(which, current, infotext)} /> : null}
        {state.elapsed !== null && !mine ? (
          <span class="mono" style={{ alignSelf: "center", color: "var(--dim)", marginLeft: 4 }}>
            {seconds(state.elapsed)}
          </span>
        ) : null}
      </div>

      <InfoLog infotext={infotext} />
    </div>
  );
}

type InfoPane = "info" | "log";

/**
 * What sits under the preview: the picture's own infotext, or the log of the
 * jobs this page has run. Which one is open is a habit, so it is kept.
 */
function InfoLog({ infotext }: { infotext: string }) {
  const [pane, setPane] = useState<InfoPane>(() =>
    load<string>("outInfoPane", "info") === "log" ? "log" : "info",
  );
  const choose = (next: InfoPane) => {
    setPane(next);
    save("outInfoPane", next);
  };
  const log = genLog.value;

  return (
    <div class="infolog">
      <div class="infotabs" role="tablist" aria-label="Under the preview">
        {(["info", "log"] as const).map((id) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={pane === id}
            onClick={() => choose(id)}
          >
            {id === "info" ? "Info" : "Log"}
          </button>
        ))}
        {pane === "log" ? (
          <button
            type="button"
            class="logclear"
            disabled={!log.length}
            title="Forget every logged job"
            onClick={clearLog}
          >
            Clear
          </button>
        ) : null}
      </div>

      {pane === "info" ? (
        infotext ? (
          <pre class="infotext">{infotext}</pre>
        ) : null
      ) : log.length ? (
        <div class="genlog" role="table" aria-label="Generation log">
          <div class="logrow loghead" role="row">
            <span role="columnheader">Finished</span>
            <span role="columnheader">Batch</span>
            <span role="columnheader">Total</span>
            <span role="columnheader">Per batch</span>
          </div>
          {log.map((entry) => (
            <div class="logrow" role="row" key={entry.id} title={entry.tab || undefined}>
              <span role="cell">{clockTime(entry.at)}</span>
              <span role="cell">{planLabel(entry)}</span>
              <span role="cell">{seconds(entry.elapsed)}</span>
              <span role="cell" title={batchDetail(entry) || undefined}>
                {perBatchLabel(entry)}
              </span>
            </div>
          ))}
        </div>
      ) : (
        <p class="logempty">No jobs yet.</p>
      )}
    </div>
  );
}

export function Lightbox({ which }: { which: GenTab }) {
  const index = lightbox.value;
  if (index === null) return null;
  const state = outputs.value[which];
  // The full size view walks whatever the panel is walking: the batch, or the
  // history strip when a single out of it is on show.
  const list = viewedList(state);
  const image = list[index];
  if (!image) return null;
  return (
    <LightboxView
      which={which}
      image={image}
      batch={state.images}
      index={index}
      infotext={viewedInfotext(state)}
    />
  );
}

/**
 * The output panel's full size view: the shared viewer, with Save, Save all and
 * Send laid over the picture.
 */
function LightboxView({
  which,
  image,
  batch,
  index,
  infotext,
}: {
  which: GenTab;
  image: JobImage;
  batch: JobImage[];
  index: number;
  infotext: string;
}) {
  // The picture sits on the scrim, which closes on a click: a button on it
  // has to keep its click to itself.
  const oneKey = `${which}:one`;
  const allKey = `${which}:all`;
  const keep = (event: Event, key: string, images: JobImage[]) => {
    event.stopPropagation();
    void saveImages(key, images);
  };

  return (
    <FullView
      src={image.url}
      name={image.name}
      resetKey={`${image.url}:${index}`}
      onClose={() => (lightbox.value = null)}
      caption={
        <>
          {image.name} &nbsp;&middot;&nbsp; &larr; &rarr; to browse &nbsp;&middot;&nbsp; wheel to
          zoom &nbsp;&middot;&nbsp; Esc to close
        </>
      }
      tools={
        <>
          <button type="button" class="lbbtn" onClick={(event) => keep(event, oneKey, [image])}>
            <Save size={16} />
            <span class="saylabel">{saveLabel(oneKey, "Save")}</span>
          </button>
          {batch.length > 1 ? (
            <button type="button" class="lbbtn" onClick={(event) => keep(event, allKey, batch)}>
              <Save size={16} />
              <span class="saylabel wide">{saveLabel(allKey, "Save all")}</span>
            </button>
          ) : null}
          <SendButton class="lbbtn" payload={sendPayload(which, image, infotext)} />
        </>
      }
    />
  );
}
