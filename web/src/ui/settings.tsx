import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import {
  ApiError,
  api,
  isMissing,
  type ClearCacheResponse,
  type SchemaItem,
} from "../lib/api";
import { refresh as refreshBrowser } from "../lib/browser";
import { bytes } from "../lib/format";
import {
  clearOutputViews,
  flashLabel,
  loadSettings,
  reportError,
  say,
  saveFlash,
  schema,
  settingsOverrides,
  settingsValues,
} from "../lib/store";
import { Check, NumberBox, Select } from "./controls";
import { Bin, Revert } from "./icons";
import { ThemeEditor } from "./theme";
import { MyTags } from "./mytags";

function read(tree: Record<string, unknown>, key: string): unknown {
  let node: unknown = tree;
  for (const part of key.split(".")) {
    if (!node || typeof node !== "object") return undefined;
    node = (node as Record<string, unknown>)[part];
  }
  return node;
}

/**
 * The keys whose legal values are whatever is sitting in models/tags. The
 * schema calls them strings, because no static choice list could know; the
 * folder listing turns them into dropdowns here. The last two may be blank,
 * which is what "off" means for them.
 */
const TAG_FILE_KEYS = new Set([
  "tagcomplete.tag_file",
  "tagcomplete.extra_file",
  "tagcomplete.dictionary_file",
  "tagcomplete.chant_file",
]);

const TAG_FILE_OPTIONAL = new Set([
  "tagcomplete.extra_file",
  "tagcomplete.chant_file",
]);

function Row({
  item,
  value,
  changed,
  files,
  onChange,
}: {
  item: SchemaItem;
  value: unknown;
  changed: boolean;
  files?: string[];
  onChange: (value: unknown) => void;
}) {
  const listed = files && TAG_FILE_KEYS.has(item.key) ? files : null;
  return (
    <div class="setrow">
      <div>
        <div style={{ fontSize: 14.5 }}>
          {item.label}
          {changed ? <span class="changed"> &middot; changed</span> : null}
          {item.restart ? <span class="hint"> needs a restart</span> : null}
        </div>
        {item.help ? <div class="hint">{item.help}</div> : null}
        <div class="key">{item.key}</div>
      </div>
      <div>
        {listed ? (
          <Select
            label={item.label}
            value={String(value ?? "")}
            options={[
              ...(TAG_FILE_OPTIONAL.has(item.key) ? [{ id: "", label: "none" }] : []),
              ...listed.map((name) => ({ id: name, label: name })),
            ]}
            placeholder="nothing in models/tags"
            onChange={onChange}
          />
        ) : item.type === "bool" ? (
          <Check label="Enabled" checked={value === true} onChange={onChange} />
        ) : item.type === "choice" ? (
          <Select
            label={item.label}
            value={String(value ?? "")}
            options={(item.choices ?? []).map((choice) => ({ id: choice, label: choice }))}
            onChange={onChange}
          />
        ) : item.type === "int" || item.type === "float" ? (
          <NumberBox
            label={item.label}
            value={Number(value ?? 0)}
            min={item.min}
            max={item.max}
            step={item.step ?? (item.type === "int" ? 1 : 0.1)}
            onChange={onChange}
          />
        ) : (
          <input
            aria-label={item.label}
            value={String(value ?? "")}
            onChange={(event) => onChange((event.currentTarget as HTMLInputElement).value)}
          />
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// clearing the cache
//
// Deleting a few hundred pictures is not something to do on a mis-click, and
// it is not something to put behind a modal either: the button asks itself.
// The first press counts what would go and says so in its own label; a second
// press inside six seconds does it, and anything else lets it forget.
// ---------------------------------------------------------------------------
const CLEAR_KEY = "clear-cache";

/** How long the armed button waits before going back to being a button. */
const ARMED_MS = 6000;

function armedLabel(report: ClearCacheResponse): string {
  const parts: string[] = [];
  if (report.images) {
    parts.push(`${report.images} image${report.images === 1 ? "" : "s"}`);
  }
  if (report.temp_files) {
    parts.push(`${report.temp_files} temp file${report.temp_files === 1 ? "" : "s"}`);
  }
  return `Delete ${parts.join(" + ")} (${bytes(report.bytes)})? Click again`;
}

function clearedLabel(report: ClearCacheResponse): string {
  const count = report.images + report.temp_files;
  const done = `Cleared ${count} file${count === 1 ? "" : "s"}, ${bytes(report.bytes)}`;
  return report.skipped ? `${done}, ${report.skipped} skipped` : done;
}

/**
 * The two-press clear, shared by the button on this page and the mark beside
 * Settings in the tab strip: whichever is pressed, the count and the second
 * press work the same way.
 */
function useClearCache() {
  const [armed, setArmed] = useState<ClearCacheResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout>>();

  const disarm = () => {
    clearTimeout(timer.current);
    setArmed(null);
  };

  const blame = (error: unknown) => {
    if (error instanceof ApiError && error.status === 403) {
      say("warn", "clearing the cache only works from the machine the server runs on");
    } else if (error instanceof ApiError && error.status === 409) {
      say("warn", "busy generating; clear the cache once the job is done");
    } else {
      reportError(error);
    }
  };

  const run = async () => {
    if (busy) return;
    const going = armed;
    disarm();
    setBusy(true);
    try {
      const report = await api.clearCache(going === null);
      if (isMissing(report)) {
        say("warn", "this build of the server cannot clear the cache");
        return;
      }
      if (going === null) {
        if (!report.images && !report.temp_files) {
          flashLabel(CLEAR_KEY, "Nothing to clear");
          return;
        }
        setArmed(report);
        timer.current = setTimeout(() => setArmed(null), ARMED_MS);
        return;
      }
      // the pictures those galleries point at have just been deleted
      clearOutputViews();
      // and so are the ones the Image Browser lists, which the server has pruned
      void refreshBrowser();
      flashLabel(CLEAR_KEY, clearedLabel(report));
    } catch (error) {
      blame(error);
    } finally {
      setBusy(false);
    }
  };

  const flash = saveFlash.value?.key === CLEAR_KEY ? saveFlash.value.text : null;
  return { run, armed, busy, flash };
}

function ClearCache() {
  const { run, armed, busy, flash } = useClearCache();
  const label = flash ?? (armed ? armedLabel(armed) : "Clear cache");

  return (
    <button
      type="button"
      class="btn"
      disabled={busy}
      aria-pressed={armed !== null}
      title="Delete the scratch folder and every image in the output folder; only the saved folder stays"
      onClick={() => void run()}
    >
      {label}
    </button>
  );
}

/**
 * The same clear, as a mark at the end of the tab strip. Armed, it says what
 * a second press would delete beside the mark, so nothing goes on one click.
 */
export function ClearTempButton() {
  const { run, armed, busy, flash } = useClearCache();
  const count = armed ? armed.images + armed.temp_files : 0;
  const said = flash ?? (armed ? `Delete ${count} (${bytes(armed.bytes)})?` : null);

  return (
    <button
      type="button"
      class="icon-btn bigmark clearbtn"
      disabled={busy}
      aria-pressed={armed !== null}
      title={armed ? armedLabel(armed) : "Clear temp images: the scratch folder and the output folder; only the saved folder stays"}
      aria-label={armed ? armedLabel(armed) : "Clear temp images"}
      onClick={() => void run()}
    >
      {said ? <span class="clearsay">{said}</span> : null}
      <Bin size={28} viewBox="2.2 2.2 11.6 11.6" stroke-width={0.75} />
    </button>
  );
}

export function Settings() {
  // Keep the validation path beside the ordinary LoRA path, including while
  // a frontend is connected to a server whose schema predates this setting.
  const sections = useMemo(() => {
    const source = schema.value;
    if (!source) return source;
    const present = source.some((section) => section.items.some((item) => item.key === "validation.lora_folder"));
    return source.map((section) => ({ ...section, items: section.items.flatMap((item) =>
      item.key === "paths.lora" && !present ? [item, {
        key: "validation.lora_folder", label: "Validation LoRA folder", type: "path" as const, section: item.section,
        help: "Default folder for the Validation LoRA scan.", restart: false,
      }] : [item]) }));
  }, [schema.value]);
  const [section, setSection] = useState(0);
  const [filter, setFilter] = useState("");
  const [pending, setPending] = useState<Record<string, unknown>>({});
  const [saving, setSaving] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [restarting, setRestarting] = useState(false);
  // What is actually in models/tags, for the four file rows.
  const [tagFiles, setTagFiles] = useState<string[]>([]);

  useEffect(() => {
    void (async () => {
      try {
        const got = await api.tagFiles();
        if (!isMissing(got)) setTagFiles(got.files ?? []);
      } catch {
        /* the rows fall back to a plain box */
      }
    })();
  }, []);

  const matches = useMemo(() => {
    if (!sections) return [];
    const wanted = filter.trim().toLowerCase();
    if (!wanted) return sections;
    return sections
      .map((sec) => ({
        ...sec,
        items: sec.items.filter(
          (item) =>
            item.label.toLowerCase().includes(wanted) || item.key.toLowerCase().includes(wanted),
        ),
      }))
      .filter((sec) => sec.items.length);
  }, [sections, filter]);

  if (sections === null) {
    return (
      <p class="empty-note">
        This build of the server does not publish a settings schema yet, so there is nothing to
        edit here. Everything in <span class="mono">config/user.yaml</span> still applies.
      </p>
    );
  }

  const active = matches[Math.min(section, Math.max(0, matches.length - 1))];

  const apply = async () => {
    const keys = Object.keys(pending);
    if (!keys.length) return;
    setSaving(true);
    try {
      await api.writeSettings(pending);
      const restarts = keys.filter((key) =>
        sections.some((sec) => sec.items.some((item) => item.key === key && item.restart)),
      );
      setPending({});
      await loadSettings();
      say(
        restarts.length ? "warn" : "info",
        restarts.length
          ? `saved; ${restarts.join(", ")} needs a restart to take effect`
          : `saved ${keys.length} setting${keys.length === 1 ? "" : "s"}`,
      );
    } catch (error) {
      reportError(error);
    } finally {
      setSaving(false);
    }
  };

  /**
   * Restart the back end, then reload the page onto the new process.
   *
   * A settings change that wants a restart used to mean closing the window and
   * running RunLunarMaster.bat again. The launcher watches for the server to exit and
   * brings up a fresh one, so the only thing to wait for is a /health that
   * answers with a different `boot` than the process we asked. A server
   * nobody is supervising says so, and then the button is what it always was:
   * a page reload.
   */
  const restart = async () => {
    // The token of the process we are about to stop, read while it is still
    // certainly up: it is what tells the new server from this one answering.
    let before: string | undefined;
    try {
      before = (await api.health()).boot;
    } catch {
      /* an unreachable server is reported by the restart call below */
    }

    let result;
    try {
      result = await api.restart();
    } catch (error) {
      reportError(error);
      return;
    }
    if (!isMissing(result) && result.training) {
      say("warn", result.reason ?? "a training job is running");
      return;
    }
    if (isMissing(result) || !result.ok || !before) {
      location.reload();
      return;
    }

    say("info", "restarting Lunar");
    setRestarting(true);
    const deadline = Date.now() + 180_000;
    while (Date.now() < deadline) {
      await new Promise((done) => setTimeout(done, 1000));
      try {
        const health = await api.health();
        if (health.boot && health.boot !== before) {
          location.reload();
          return;
        }
      } catch {
        /* down between the two processes, which is the normal middle */
      }
    }
    setRestarting(false);
    reportError(new Error("the server has not come back; reload the page by hand"));
  };

  /**
   * Drop this section's overrides and fall back to the shipped defaults. It
   * acts on the rows actually on screen, so under a search it resets what the
   * search is showing -- the count in the confirm says which that is, and the
   * confirm matches the one the prompt boxes ask before clearing.
   */
  const resetSection = async () => {
    if (!active) return;
    const keys = active.items.map((item) => item.key);
    if (!keys.length) return;
    const many = keys.length === 1 ? "setting" : "settings";
    if (!confirm(`Reset ${keys.length} ${many} in "${active.label}" to the defaults?`)) return;

    setResetting(true);
    try {
      const result = await api.resetSettings(keys);
      setPending((previous) => {
        const next = { ...previous };
        for (const key of keys) delete next[key];
        return next;
      });
      await loadSettings();
      const restarts = result.restart ?? [];
      say(
        restarts.length ? "warn" : "info",
        restarts.length
          ? `reset; ${restarts.join(", ")} needs a restart to take effect`
          : `reset ${keys.length} ${many}`,
      );
    } catch (error) {
      reportError(error);
    } finally {
      setResetting(false);
    }
  };

  return (
    <div>
      <div class="applybar">
        <button
          type="button"
          class="btn"
          disabled={!Object.keys(pending).length || saving}
          onClick={() => void apply()}
        >
          Apply settings
          {Object.keys(pending).length ? ` (${Object.keys(pending).length})` : ""}
        </button>
        <button
          type="button"
          class="btn"
          title="Restart the back end and reload this page. Running and queued jobs are cancelled."
          disabled={restarting}
          onClick={() => void restart()}
        >
          {restarting ? "Restarting" : "Reload UI"}
        </button>
        <ClearCache />
        <input
          type="search"
          aria-label="Search settings"
          placeholder="Search settings"
          style={{ maxWidth: 260 }}
          value={filter}
          onInput={(event) => setFilter((event.currentTarget as HTMLInputElement).value)}
        />
      </div>

      <div class="settings">
        <nav class="seclist" aria-label="Settings sections">
          {matches.map((sec, index) => (
            <button
              key={sec.id}
              type="button"
              aria-current={sec === active}
              onClick={() => setSection(index)}
            >
              {sec.label}
            </button>
          ))}
        </nav>

        <div class="panel">
          {!active ? (
            <p class="empty-note">Nothing matches that search.</p>
          ) : (
            <>
              {/* The panel says which section it is holding, and carries the
                  one action that belongs to the section rather than to the
                  whole page. No rule drawn under it: the rows' own hairlines
                  start below, and space does the separating. */}
              <div class="panelhead">
                <h2>{active.label}</h2>
                <button
                  type="button"
                  class="btn"
                  disabled={resetting}
                  title={`Drop the saved values for ${active.label} and use the defaults`}
                  onClick={() => void resetSection()}
                >
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                    <Revert size={14} /> Reset section
                  </span>
                </button>
              </div>
              {/* The palette is eighteen colours and a preset list: no generic
                  row could hold it, so the section opens with its own editor
                  and the plain rows follow underneath. */}
              {active.id === "ui" && !filter.trim() ? <ThemeEditor /> : null}
              {active.items.map((item) => {
                const saved = read(settingsValues.value, item.key);
                const value = item.key in pending ? pending[item.key] : saved;
                return (
                  <Row
                    key={item.key}
                    item={item}
                    value={value}
                    changed={
                      item.key in pending || read(settingsOverrides.value, item.key) !== undefined
                    }
                    files={tagFiles.length ? tagFiles : undefined}
                    onChange={(next) => setPending({ ...pending, [item.key]: next })}
                  />
                );
              })}
              {/* The user's own tag list is a file, not a row, so it sits under
                  the rows of the section it belongs to. */}
              {active.id === "tagcomplete" && !filter.trim() ? <MyTags /> : null}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
