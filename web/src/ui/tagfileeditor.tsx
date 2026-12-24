import { useEffect, useRef, useState } from "preact/hooks";
import { ApiError, api, isMissing } from "../lib/api";
import { settingValue } from "../lib/store";
import {
  categoryOptions, editPending, fileChanges, formatAliases, mergeRows, parseAliases,
  pendingCount, toggleDeleted, type FilePage, type FileRow, type FileStamp, type Pending,
} from "../lib/tagfile";
import { Field, IconButton, NumberBox, Select } from "./controls";
import { Cross, Revert } from "./icons";

const PAGE_SIZE = 100;

function EditableRow({ file, row, dirty, deleted, disabled, onEdit, onDelete }: {
  file: string; row: FileRow; dirty: boolean; deleted: boolean; disabled: boolean;
  onEdit: (row: FileRow) => void; onDelete: () => void;
}) {
  const [aliases, setAliases] = useState(() => formatAliases(row.aliases));
  const [conflict, setConflict] = useState("");
  const aliasKey = JSON.stringify(row.aliases);
  useEffect(() => {
    setConflict("");
    if (!dirty || deleted) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      const texts = [...new Set([row.name.trim(), ...row.aliases].filter(Boolean))];
      void Promise.all(texts.map((text) => api.tagFileCheck(file, text,
        row.id < 0 ? undefined : row.id, controller.signal))).then((results) => {
        if (controller.signal.aborted) return;
        const hit = results.flatMap((result) => result.conflicts)[0];
        setConflict(hit ? hit.kind === "tag" ? "already a tag in this file" : `alias of ${hit.detail}` : "");
      }).catch(() => { /* The save request still reports file errors. */ });
    }, 200);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [file, row.id, row.name, aliasKey, dirty, deleted]);

  const locked = disabled || deleted;
  return <tbody class={`tagfile-row${dirty ? " is-dirty" : ""}${deleted ? " is-deleted" : ""}`}>
    <tr>
      <td><input aria-label="Tag name" value={row.name} disabled={locked} spellcheck={false}
        onInput={(event) => onEdit({ ...row, name: event.currentTarget.value })} /></td>
      <td><Select label="Category" value={String(row.category)} options={categoryOptions(row.category)}
        disabled={locked} onChange={(category) => onEdit({ ...row, category: Number(category) })} /></td>
      <td><NumberBox label="Count" value={row.count} min={0} step={1} disabled={locked}
        onChange={(count) => onEdit({ ...row, count })} /></td>
      <td><input aria-label="Aliases, comma separated" value={aliases} disabled={locked} spellcheck={false}
        onInput={(event) => {
          setAliases(event.currentTarget.value);
          onEdit({ ...row, aliases: parseAliases(event.currentTarget.value) });
        }} /></td>
      <td><IconButton label={deleted ? "Undo deletion" : "Delete row"} disabled={disabled} onClick={onDelete}>
        {deleted ? <Revert /> : <Cross />}
      </IconButton></td>
    </tr>
    {conflict && !deleted ? <tr><td colSpan={5} class="tagfile-alert" role="status">{conflict}</td></tr> : null}
  </tbody>;
}

export function TagFileEditor() {
  const [files, setFiles] = useState<string[]>([]);
  const [file, setFile] = useState("");
  const [switchTo, setSwitchTo] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<FilePage | null>(null);
  const [stamp, setStamp] = useState<FileStamp | null>(null);
  const [pending, setPending] = useState<Pending>({});
  const pendingRef = useRef(pending);
  pendingRef.current = pending;
  const nextId = useRef(-1);
  const [revision, setRevision] = useState(0);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [changed, setChanged] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const count = pendingCount(pending);

  useEffect(() => {
    let live = true;
    void api.tagFiles().then((result) => {
      if (!live) return;
      const names = isMissing(result) ? [] : result.files.filter((name) => /\.csv$/i.test(name));
      setFiles(names);
      const active = settingValue("tagcomplete.tag_file");
      setFile(names.includes(String(active ?? "danbooru.csv")) ? String(active ?? "danbooru.csv") : names[0] ?? "");
    }).catch((reason: Error) => { if (live) setError(reason.message); });
    return () => { live = false; };
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => { setQuery(search); setOffset(0); }, 200);
    return () => clearTimeout(timer);
  }, [search]);

  useEffect(() => {
    if (!file) return;
    const controller = new AbortController();
    setLoading(true);
    void api.tagFileRows(file, query, offset, PAGE_SIZE, controller.signal).then((result) => {
      if (controller.signal.aborted) return;
      // A shorter result after deletion may no longer have this page.
      if (offset && offset >= result.matched) {
        setOffset(Math.max(0, Math.floor((result.matched - 1) / PAGE_SIZE) * PAGE_SIZE));
        return;
      }
      setPage(result);
      setStamp((previous) => {
        if (previous && pendingCount(pendingRef.current)) {
          if (previous.mtime !== result.mtime || previous.size !== result.size) setChanged(true);
          return previous;
        }
        return { mtime: result.mtime, size: result.size };
      });
    }).catch((reason: Error) => {
      if (!controller.signal.aborted) {
        if (reason instanceof ApiError && reason.status === 409) setChanged(true);
        else setError(reason.message);
      }
    }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [file, query, offset, revision]);

  const discard = () => {
    setPending({}); setChanged(false); setStamp(null); setError(""); setMessage("");
    setRevision((value) => value + 1);
  };
  const chooseFile = (name: string) => {
    setSwitchTo(null); setFile(name); setSearch(""); setQuery(""); setOffset(0); setPage(null);
    discard();
  };
  const save = async () => {
    if (!stamp || !count) return;
    setSaving(true); setError(""); setMessage("");
    try {
      await api.saveTagFile(file, fileChanges(pending), stamp);
      setPending({}); setStamp(null);
      setMessage(`Saved. Backup: ${file}.bak`);
      setRevision((value) => value + 1);
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 409) setChanged(true);
      else setError(reason instanceof Error ? reason.message : String(reason));
    } finally { setSaving(false); }
  };

  const disabled = saving || loading || changed;
  const rows = mergeRows(page?.file === file ? page.rows : [], pending);
  return <section class="tagfile" aria-label="Tag file editor">
    <div class="tagfile-toolbar">
      <Field label="Tag file"><Select label="Tag file" value={file}
        options={files.map((name) => ({ id: name, label: name }))} placeholder="No CSV files"
        disabled={saving} onChange={(name) => count ? setSwitchTo(name) : chooseFile(name)} /></Field>
      <Field label="Search names or aliases"><input type="search" value={search} disabled={!file || saving}
        aria-label="Search names or aliases" onInput={(event) => setSearch(event.currentTarget.value)} /></Field>
      <button type="button" class="btn" disabled={!stamp || disabled} onClick={() => {
        const row = { id: nextId.current--, name: "", category: 0, count: 0, aliases: [] };
        setPending((current) => editPending(current, row)); setMessage("");
      }}>Add row</button>
      <button type="button" class="btn" disabled={!count || disabled || !stamp} onClick={() => void save()}>Save ({count})</button>
      <button type="button" class="btn" disabled={saving || !Object.keys(pending).length} onClick={discard}>Discard</button>
    </div>
    {switchTo !== null ? <div class="tagfile-confirm" role="alert">
      Discard unsaved changes and open {switchTo}?
      <button type="button" class="btn" onClick={() => chooseFile(switchTo)}>Discard and switch</button>
      <button type="button" class="btn" onClick={() => setSwitchTo(null)}>Keep editing</button>
    </div> : null}
    {changed ? <div class="tagfile-alert tagfile-confirm" role="alert">File changed on disk, reload
      <button type="button" class="btn" disabled={saving} onClick={discard}>Reload</button>
      <span class="hint">Reload discards pending changes.</span>
    </div> : null}
    {error ? <div class="tagfile-alert" role="alert">{error}</div> : null}
    {message ? <div class="tagfile-saved" role="status">{message}</div> : null}
    <div class="tagfile-paging">
      <span aria-live="polite">{loading ? "Loading..." : page ? `Showing ${page.matched ? offset + 1 : 0}-${Math.min(offset + PAGE_SIZE, page.matched)} of ${page.matched} matches` : "No CSV file selected"}</span>
      <button type="button" class="btn" disabled={disabled || offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>Prev</button>
      <button type="button" class="btn" disabled={disabled || !page || offset + PAGE_SIZE >= page.matched} onClick={() => setOffset(offset + PAGE_SIZE)}>Next</button>
    </div>
    <div class="tagfile-scroll"><table class="tagfile-table">
      <thead><tr><th>Name</th><th>Category</th><th>Count</th><th>Aliases</th><th><span class="hint">Delete</span></th></tr></thead>
      {rows.map(({ row, deleted }) => <EditableRow key={`${file}:${revision}:${row.id}`} file={file} row={row}
        dirty={Boolean(pending[row.id])} deleted={deleted} disabled={disabled}
        onEdit={(next) => { setPending((current) => editPending(current, next)); setMessage(""); }}
        onDelete={() => { setPending((current) => toggleDeleted(current, row)); setMessage(""); }} />)}
    </table></div>
  </section>;
}
