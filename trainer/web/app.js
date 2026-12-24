/* LunarTrain UI. Vanilla, no build step, no network beyond this app's own API. */
(() => {
  'use strict';

  // Where this page is served from: '' on its own, '/train' inside Lunar.
  const BASE = location.pathname.replace(/\/[^/]*$/, '');
  // Inside Lunar the page around this one already carries the name.
  document.documentElement.classList.toggle('embedded', window.parent !== window);

  // ------------------------------------------------------------- constants

  const FAMILIES = [
    { id: 'sdxl', label: 'SDXL' },
    { id: 'sdxl_vpred', label: 'SDXL v-pred' },
    { id: 'anima', label: 'Anima' },
  ];
  const KINDS = [
    { id: 'lora', label: 'LoRA' },
    { id: 'finetune', label: 'Fine-tune' },
  ];

  // The essentials strip owns these. They are not rendered in the sections.
  const ESS_KEYS = [
    'pretrained_model_name_or_path',
    'output_name',
    'max_train_epochs',
    'num_repeats',
    'network_dim',
    'network_alpha',
  ];

  // The Dataset preview reads the folder again when any of these change.
  const DS_KEYS = new Set([
    'train_dir', 'reg_dataset_dir', 'num_repeats',
    'caption_extension', 'batch_size', 'resolution', 'max_train_epochs',
  ]);

  const LABELS = {
    pretrained_model_name_or_path: 'Base checkpoint',
    output_name: 'Model name',
    max_train_epochs: 'Epochs',
    max_train_steps: 'Steps',
    num_repeats: 'Repeats',
    train_dir: 'Train folder',
    reg_dataset_dir: 'Regularisation folder',
    network_dim: 'Network rank',
    network_alpha: 'Network alpha',
    qwen3: 'Qwen3 text encoder',
    vae: 'VAE',
    extra_args: 'Extra arguments',
    wandb_api_key: 'W&B API key',
    run_name: 'Run folder name',
    attention: 'Attention backend',
    attn_mode: 'Attention backend',
    class_tokens: 'Fallback caption',
    resolution: 'Resolution',
    log_with: 'Metrics backend',
    llm_adapter_path: 'LLM adapter',
    t5_tokenizer_path: 'T5 tokenizer folder',
  };

  const WORDS = {
    lr: 'LR', vae: 'VAE', snr: 'SNR', te1: 'TE1', te2: 'TE2', fp8: 'FP8',
    fp16: 'FP16', bf16: 'BF16', llm: 'LLM', t5: 'T5', qwen3: 'Qwen3',
    unet: 'U-Net', dit: 'DiT', api: 'API', cpu: 'CPU', ip: 'IP', n: 'N',
    lora: 'LoRA', loraplus: 'LoRA+', mlp: 'MLP', sdxl: 'SDXL', ema: 'EMA',
    wandb: 'W&B', huber: 'Huber', adafactor: 'Adafactor', reso: 'resolution',
    aug: 'augmentation', args: 'arguments', kv: 'key/value', attn: 'attention',
  };

  // Keys that take a filesystem path but are declared as str.
  const PATHISH = new Set(['resume', 'network_weights']);
  // Model files that are chosen, not typed: read out by name.
  const FILE_PICK = new Set(['pretrained_model_name_or_path', 'sd_model']);

  const LOG_CAP = 2000;

  // ------------------------------------------------------------- tiny helpers

  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };

  const reduceMotion = () =>
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function prettyKey(key) {
    if (LABELS[key]) return LABELS[key];
    const parts = String(key).split('_');
    const out = parts.map((p, i) => {
      if (WORDS[p]) return WORDS[p];
      if (i === 0) return p.charAt(0).toUpperCase() + p.slice(1);
      return p;
    });
    return out.join(' ');
  }

  function fmtBytes(n) {
    if (n == null) return '';
    if (n < 1024) return n + ' B';
    if (n < 1048576) return (n / 1024).toFixed(0) + ' KB';
    if (n < 1073741824) return (n / 1048576).toFixed(1) + ' MB';
    return (n / 1073741824).toFixed(2) + ' GB';
  }

  function fmtSecs(s) {
    if (s == null || !isFinite(s)) return '-';
    s = Math.max(0, Math.round(s));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    if (h) return h + 'h ' + String(m).padStart(2, '0') + 'm';
    if (m) return m + 'm ' + String(sec).padStart(2, '0') + 's';
    return sec + 's';
  }

  function fmtWhen(t) {
    if (!t) return '';
    const d = new Date(t * 1000);
    return d.toLocaleString([], {
      year: 'numeric', month: 'short', day: '2-digit',
      hour: '2-digit', minute: '2-digit',
    });
  }

  function same(a, b) {
    if (a === b) return true;
    if (a == null && b == null) return true;
    if (a == null || b == null) return false;
    if (typeof a === 'number' || typeof b === 'number') {
      const na = Number(a);
      const nb = Number(b);
      if (!isNaN(na) && !isNaN(nb)) return na === nb;
    }
    return String(a) === String(b);
  }

  async function api(path, opts) {
    const res = await fetch(path, opts);
    let body = null;
    try { body = await res.json(); } catch (_) { body = null; }
    if (!res.ok) {
      const msg = (body && (body.detail || body.error)) || res.status + ' ' + res.statusText;
      throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    }
    return body;
  }

  const jsonPost = (body) => ({
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  // ------------------------------------------------------------- state

  const state = {
    mode: 'sdxl_lora',
    schema: null,
    values: {},
    optByKey: new Map(),
    rows: new Map(),       // key -> {node, apply}
    index: [],             // search index
    presets: [],
    job: null,
    queue: [],
    history: [],
    progress: {},
    jobState: 'idle',
    runName: null,
    loss: [],
    epochs: [],
    checkpoints: [],
    machineTrainDir: "",
    lossDirty: false,
    samples: [],
    logStick: true,
    preview: null,
    previewTimer: 0,
    previewAbort: null,
    ds: null,              // last /api/dataset result
    dsTimer: 0,
    dsAbort: null,
    dsUi: null,            // {line, table, steps, notes, refresh}
    hits: [],
    hitAt: -1,
    runs: [],
    openRun: null,
    runLoss: [],
  };

  // ------------------------------------------------------------- persistence

  const lsKey = (mode) => 'lunartrain.values.' + mode;

  function saveLocal() {
    try {
      const clean = JSON.parse(JSON.stringify(state.values));
      for (const k of (state.schema && state.schema.secret_keys) || ['wandb_api_key']) {
        delete clean[k];
      }
      localStorage.setItem(lsKey(state.mode), JSON.stringify(clean));
      localStorage.setItem('lunartrain.mode', state.mode);
    } catch (_) { /* private mode, quota, blocked storage */ }
  }

  function readLocal(mode) {
    try {
      const raw = localStorage.getItem(lsKey(mode));
      return raw ? JSON.parse(raw) : null;
    } catch (_) { return null; }
  }

  function readLocalMode() {
    try { return localStorage.getItem('lunartrain.mode'); } catch (_) { return null; }
  }

  // ------------------------------------------------------------- values

  function freshValues(schema, stored) {
    const v = Object.assign({}, schema.defaults);
    if (stored && typeof stored === 'object') {
      for (const [k, val] of Object.entries(stored)) {
        if (k in schema.defaults) v[k] = val;
      }
    }
    for (const k of schema.secret_keys || []) delete v[k];
    return v;
  }

  function sendValues() {
    return JSON.parse(JSON.stringify(state.values));
  }

  function isDirty(key) {
    return !same(state.values[key], state.schema.defaults[key]);
  }

  function setValue(key, val) {
    state.values[key] = val;
    const row = state.rows.get(key);
    if (row) row.node.classList.toggle('dirty', isDirty(key));
    saveLocal();
    queuePreview();
    if (DS_KEYS.has(key)) queueDataset();
  }

  // ------------------------------------------------------------- controls

  // The end of a path is the part that identifies it, so an unfocused field
  // whose value overflows is scrolled to show the file or folder name rather
  // than the drive letter. Done with scrollLeft, because `direction: rtl`
  // reorders the trailing backslashes of a Windows path.
  function showPathEnd(input) {
    if (document.activeElement === input) return;
    const apply = () => {
      if (document.activeElement === input) return;
      try { input.scrollLeft = input.scrollWidth; } catch (_) { /* detached */ }
    };
    apply();
    // Chromium scrolls a text input back to its start once the blur has
    // settled, so the position has to be set again on the next frame.
    requestAnimationFrame(apply);
  }

  // A pasted path: whitespace and one pair of surrounding quotes removed,
  // so Explorer's "Copy as path" pastes cleanly.
  function cleanPath(v) {
    let s = v == null ? '' : String(v).trim();
    if (s.length >= 2 && s[0] === s[s.length - 1] && (s[0] === '"' || s[0] === "'")) {
      s = s.slice(1, -1).trim();
    }
    return s;
  }

  // Any number of pasted paths: one per line, quoted or not, and several
  // quoted paths on one line ("a" "b") split apart.
  function parsePaths(text) {
    const out = [];
    for (const line of String(text || '').split(/\r?\n/)) {
      if (line.includes('"')) {
        for (const m of line.matchAll(/"([^"]+)"/g)) {
          const p = m[1].trim();
          if (p) out.push(p);
        }
      } else {
        const p = cleanPath(line);
        if (p) out.push(p);
      }
    }
    return out;
  }

  const fileBase = (p) => String(p || '').split(/[\\/]/).filter(Boolean).pop() || '';
  const fileStem = (p) => fileBase(p).replace(/\.[A-Za-z0-9]{1,12}$/, '');
  const fileDir = (p) => String(p || '').replace(/[\\/][^\\/]*$/, '');

  // A file picked rather than typed: the control reads out the file's name
  // without its extension, the tooltip holds the whole path, and a path can
  // still be pasted while it has focus.
  function fileRow(get, set, kind, emptyText, id) {
    const wrap = el('div', 'opt-ctl');
    const out = el('button', 'fileout');
    out.type = 'button';
    const name = el('span', 'fileout-n');
    out.append(name);
    const show = (v) => {
      const p = v == null ? '' : String(v);
      name.textContent = p ? (fileStem(p) || p) : (emptyText || 'None chosen');
      out.classList.toggle('empty', !p);
      out.title = p ? p + '\nClick to choose another file, or paste a path.'
                    : 'Click to choose a file, or paste a path.';
    };
    show(get());
    const browse = () => openBrowse(get() || '', kind, (picked) => { show(picked); set(picked); }, { id });
    out.addEventListener('click', browse);
    out.addEventListener('paste', (e) => {
      const p = parsePaths(e.clipboardData && e.clipboardData.getData('text'))[0];
      if (!p) return;
      e.preventDefault();
      show(p);
      set(p);
    });
    const btn = el('button', 'tbtn', 'Browse');
    btn.type = 'button';
    btn.addEventListener('click', browse);
    wrap.append(out, btn);
    return { wrap, apply: show };
  }

  function pathRow(get, set, kind, id) {
    const wrap = el('div', 'opt-ctl');
    const input = el('input', 'path');
    input.type = 'text';
    input.spellcheck = false;
    const show = (v) => {
      input.value = v == null ? '' : String(v);
      // A long path scrolls inside the field; the tooltip shows all of it.
      input.title = input.value;
      requestAnimationFrame(() => showPathEnd(input));
    };
    show(get());
    const btn = el('button', 'tbtn', 'Browse');
    btn.type = 'button';
    input.addEventListener('blur', () => showPathEnd(input));
    input.addEventListener('paste', (e) => {
      const whole = input.selectionStart === 0 && input.selectionEnd === input.value.length;
      const p = parsePaths(e.clipboardData && e.clipboardData.getData('text'))[0];
      if (!whole || !p) return;
      e.preventDefault();
      show(p);
      set(p);
    });
    input.addEventListener('input', () => {
      input.title = input.value;
      set(input.value === '' ? null : input.value);
      // A value that arrived without focus (a preset, a restored form, a
      // script) still has to show its end; a typing user is already there.
      showPathEnd(input);
    });
    btn.addEventListener('click', () =>
      openBrowse(input.value, kind, (picked) => {
        show(picked);
        set(picked);
      }, { id }));
    wrap.append(input, btn);
    return { wrap, apply: show };
  }

  function makeControl(opt, get, set) {
    const t = opt.type;

    if (FILE_PICK.has(opt.key)) {
      return fileRow(get, set, 'any', opt.required ? 'None chosen' : 'None', opt.key);
    }
    if (t === 'path' || PATHISH.has(opt.key)) {
      return pathRow(get, set, 'any', opt.key);
    }

    if (t === 'bool') {
      const wrap = el('div', 'opt-ctl');
      const box = el('input');
      box.type = 'checkbox';
      box.checked = !!get();
      box.addEventListener('change', () => set(box.checked));
      wrap.append(box);
      return { wrap, apply: (v) => { box.checked = !!v; } };
    }

    if (t === 'choice' && !opt.free_text) {
      const wrap = el('div', 'opt-ctl');
      const sel = el('select');
      const cur = get();
      if (opt.default === null || cur == null || (opt.choices || []).includes(null)) {
        const o = el('option', null, 'unset');
        o.value = '';
        sel.append(o);
      }
      for (const c of opt.choices || []) {
        if (c == null) continue; // "unset" above already stands for null
        const o = el('option', null, String(c));
        o.value = String(c);
        sel.append(o);
      }
      sel.value = cur == null ? '' : String(cur);
      sel.addEventListener('change', () => set(sel.value === '' ? null : sel.value));
      wrap.append(sel);
      return { wrap, apply: (v) => { sel.value = v == null ? '' : String(v); } };
    }

    if (t === 'choice' && opt.free_text) {
      const wrap = el('div', 'opt-ctl');
      const input = el('input');
      input.type = 'text';
      input.setAttribute('list', 'dl-' + opt.key);
      input.value = get() == null ? '' : String(get());
      const dl = el('datalist');
      dl.id = 'dl-' + opt.key;
      for (const c of opt.choices || []) {
        const o = el('option');
        o.value = String(c);
        dl.append(o);
      }
      input.addEventListener('input', () => set(input.value === '' ? null : input.value));
      wrap.append(input, dl);
      return { wrap, apply: (v) => { input.value = v == null ? '' : String(v); } };
    }

    if (t === 'int' || t === 'float') {
      const wrap = el('div', 'opt-ctl');
      const input = el('input');
      input.type = 'number';
      input.step = t === 'int' ? '1' : 'any';
      input.value = get() == null ? '' : String(get());
      input.addEventListener('input', () => {
        if (input.value === '') return set(null);
        const n = t === 'int' ? parseInt(input.value, 10) : parseFloat(input.value);
        set(isNaN(n) ? null : n);
      });
      wrap.append(input);
      return { wrap, apply: (v) => { input.value = v == null ? '' : String(v); } };
    }

    if (t === 'text') {
      const wrap = el('div', 'opt-ctl');
      const ta = el('textarea');
      ta.spellcheck = false;
      ta.rows = 4;
      ta.value = get() == null ? '' : String(get());
      ta.addEventListener('input', () => set(ta.value === '' ? null : ta.value));
      wrap.append(ta);
      return { wrap, apply: (v) => { ta.value = v == null ? '' : String(v); }, wide: true };
    }

    // str, kv, list
    const wrap = el('div', 'opt-ctl');
    const input = el('input');
    input.type = opt.key === 'wandb_api_key' ? 'password' : 'text';
    input.spellcheck = false;
    input.value = get() == null ? '' : String(get());
    input.addEventListener('input', () => set(input.value === '' ? null : input.value));
    wrap.append(input);
    return { wrap, apply: (v) => { input.value = v == null ? '' : String(v); } };
  }

  function resetBtn(onClick, title) {
    const b = el('button', 'reset');
    b.type = 'button';
    b.title = title;
    b.setAttribute('aria-label', title);
    b.innerHTML =
      '<svg viewBox="0 0 16 16" aria-hidden="true">' +
      '<path d="M3.2 6.3 A5 5 0 1 1 3.1 9.9"/>' +
      '<path d="M1.4 3.1 L3.2 6.4 L6.5 5.3"/></svg>';
    b.addEventListener('click', onClick);
    return b;
  }

  // Training options are labelled from their key; a tool field carries its
  // own label.
  const optLabel = (opt) => opt.label || prettyKey(opt.key);

  function optionRow(opt, get, set, reset) {
    const bool = opt.type === 'bool';
    const row = el('div', 'opt' + (bool ? ' opt-bool' : ''));
    const ctl = makeControl(opt, get, set);
    // A checkbox and its title are one control: the box sits before the
    // title, and clicking the title ticks it.
    const lab = el(bool ? 'label' : 'div', 'opt-lab');
    if (bool) lab.append(...ctl.wrap.childNodes);
    lab.append(el('span', null, optLabel(opt)));
    // A path needs the whole row: in a half-width column the part that
    // matters, the end, is the part that gets cut off.
    if (ctl.wide || opt.type === 'path' || PATHISH.has(opt.key)) {
      row.classList.add('opt-wide');
    }

    const rb = resetBtn((e) => {
      e.preventDefault();
      reset();
      ctl.apply(get());
      row.classList.remove('dirty');
    }, 'Reset ' + optLabel(opt) + ' to its default');
    lab.append(rb);

    if (bool) row.append(lab, el('div', 'opt-help', opt.help || ''));
    else row.append(lab, ctl.wrap, el('div', 'opt-help', opt.help || ''));
    return { node: row, apply: ctl.apply };
  }

  // ------------------------------------------------------------- essentials strip

  function essField(opt, cls, label, get, set, dirty, reset) {
    const box = el('div', 'ess ' + cls);
    const lab = el('div', 'ess-lab');
    lab.append(el('span', null, label));
    const ctl = makeControl(opt, get, set);
    ctl.wrap.className = 'ess-row';
    const rb = resetBtn(() => {
      reset();
      ctl.apply(get());
      box.classList.remove('dirty');
    }, 'Reset ' + label + ' to its default');
    lab.append(rb);
    box.append(lab, ctl.wrap);
    box.classList.toggle('dirty', dirty());
    return { node: box, apply: ctl.apply, dirty };
  }

  function renderStrip() {
    const strip = $('stripFields');
    strip.textContent = '';
    state.rows.forEach((v, k) => { if (v.ess) state.rows.delete(k); });

    const add = (key, cls, label) => {
      const opt = state.optByKey.get(key);
      if (!opt) return;
      const f = essField(
        opt, cls, label,
        () => state.values[key],
        (v) => { setValue(key, v); f.node.classList.toggle('dirty', isDirty(key)); },
        () => isDirty(key),
        () => setValue(key, state.schema.defaults[key]),
      );
      strip.append(f.node);
      state.rows.set(key, { node: f.node, apply: f.apply, ess: true });
    };

    add('pretrained_model_name_or_path', 'ess-file', 'Base checkpoint');
    add('output_name', 'ess-name', 'Model name');
    add('max_train_epochs', 'ess-num', 'Epochs');

    add('num_repeats', 'ess-num', 'Repeats');

    if (state.schema.kind === 'lora') {
      add('network_dim', 'ess-num', 'Network rank');
      add('network_alpha', 'ess-num', 'Network alpha');
    }

    requestAnimationFrame(measureSticky);
  }

  function measureSticky() {
    const top = $('topbar').offsetHeight;
    const strip = $('strip').offsetHeight;
    document.documentElement.style.setProperty('--topH', top + 'px');
    document.documentElement.style.setProperty('--stripH', strip + 'px');
  }

  // ------------------------------------------------------------- form

  function groupOrder(group, opts) {
    if (group === 'Model' && state.schema.family === 'anima') {
      const rank = (o) => (o.key === 'qwen3' ? 0 : o.key === 'vae' ? 1 : 2);
      return opts.slice().sort((a, b) => rank(a) - rank(b));
    }
    return opts;
  }

  function renderForm() {
    const form = $('form');
    const rail = $('rail');
    form.textContent = '';
    rail.textContent = '';
    state.rows.forEach((v, k) => { if (!v.ess) state.rows.delete(k); });
    state.dsUi = null;

    const opts = state.schema.options.filter((o) => !ESS_KEYS.includes(o.key));
    const byGroup = new Map();
    for (const g of state.schema.groups) byGroup.set(g, []);
    for (const o of opts) {
      if (!byGroup.has(o.group)) byGroup.set(o.group, []);
      byGroup.get(o.group).push(o);
    }

    const frag = document.createDocumentFragment();
    const railFrag = document.createDocumentFragment();

    for (const [group, list] of byGroup) {
      if (!list.length && group !== 'Dataset') continue;
      const sect = el('section', 'sect');
      sect.id = 'sect-' + group.replace(/[^a-z0-9]+/gi, '-').toLowerCase();
      sect.dataset.group = group;
      sect.append(el('h2', 'sect-h', group));

      const ordered = groupOrder(group, list);
      const plain = ordered.filter((o) => !o.advanced);
      const adv = ordered.filter((o) => o.advanced);

      // The Dataset section leads with the one folder field and puts the
      // preview of that folder directly under it, before anything else.
      const lead = group === 'Dataset'
        ? plain.filter((o) => o.key === 'train_dir')
        : [];
      const rest = plain.filter((o) => !lead.includes(o));

      if (lead.length) {
        sect.append(...optGrids(lead.map(mkRow)));
        sect.append(renderDatasetPreview());
      }

      if (rest.length) sect.append(...optGrids(rest.map(mkRow)));

      if (adv.length) {
        const d = el('details', 'disc');
        const sum = el('summary');
        sum.append(el('span', 'chev'), document.createTextNode('Advanced'));
        const body = el('div', 'disc-opts');
        body.append(...optGrids(adv.map(mkRow)));
        d.append(sum, body);
        sect.append(d);
      }

      frag.append(sect);

      const b = el('button', null, group);
      b.type = 'button';
      b.dataset.target = sect.id;
      b.addEventListener('click', () => {
        document.getElementById(sect.id).scrollIntoView({
          behavior: reduceMotion() ? 'auto' : 'smooth',
          block: 'start',
        });
      });
      railFrag.append(b);
    }

    form.append(frag);
    rail.append(railFrag);
    buildIndex();
    observeSections();
  }

  // Fields go in one grid; checkboxes, which need no control line of their
  // own, gather in a tighter grid after them.
  function optGrids(rows) {
    const out = [];
    const fields = rows.filter((r) => !r.classList.contains('opt-bool'));
    const bools = rows.filter((r) => r.classList.contains('opt-bool'));
    if (fields.length) { const g = el('div', 'opts'); g.append(...fields); out.push(g); }
    if (bools.length) { const g = el('div', 'opts opts-bool'); g.append(...bools); out.push(g); }
    return out;
  }

  function mkRow(o) {
    const r = optionRow(
      o,
      () => state.values[o.key],
      (v) => setValue(o.key, v),
      () => setValue(o.key, state.schema.defaults[o.key]),
    );
    r.node.dataset.key = o.key;
    r.node.classList.toggle('dirty', isDirty(o.key));
    state.rows.set(o.key, { node: r.node, apply: r.apply });
    return r.node;
  }

  // ------------------------------------------------------------- dataset preview

  // Numbers only. The preview never shows an image, a thumbnail, a caption
  // or a tag: it reports counts and sizes read from the image headers.

  const WH = (wh) => (Array.isArray(wh) && wh.length === 2
    ? wh[0] + ' x ' + wh[1] : '-');

  function dsCell(row, text, cls) {
    const td = el(cls === 'ds-name' ? 'th' : 'td', cls || null, text);
    if (cls === 'ds-name') {
      td.scope = 'row';
      td.title = text;
    }
    row.append(td);
    return td;
  }

  // Shared by the Dataset preview and the Dataset check tool, so the two
  // tables are the same table.
  function datasetTable(res) {
    const table = el('table', 'dstable');
    // The caption carries the one fact no other line states: which file
    // beside an image counts as its caption.
    const cap = el('caption', 'dstable-cap',
      'One row per folder that will train. A caption file is the '
      + (res.caption_extension || '.txt') + ' beside an image.');
    const head = el('thead');
    const hr = el('tr');
    const cols = [
      ['Folder', 'ds-name'],
      ['Repeats', 'ds-n'],
      ['Images', 'ds-n'],
      ['Weight', 'ds-n'],
      ['Caption files', 'ds-n'],
      ['Largest', 'ds-n'],
      ['Smallest', 'ds-n'],
      ['Average', 'ds-n'],
    ];
    for (const [label, cls] of cols) {
      const th = el('th', cls, label);
      th.scope = 'col';
      hr.append(th);
    }
    head.append(hr);

    // Weight: each folder's share of what one epoch sees, images times
    // repeats, out of every training folder. Regularisation images are
    // matched to the training images rather than weighed against them.
    const trainEff = (res.rows || []).reduce(
      (n, r) => n + (!r.error && !r.is_reg ? (r.effective || 0) : 0), 0);
    const pct = (n) => {
      const v = n / trainEff * 100;
      return (v > 0 && v < 0.1 ? '<0.1' : v.toFixed(1)) + '%';
    };

    const body = el('tbody');
    for (const r of res.rows || []) {
      const tr = el('tr');
      dsCell(tr, r.name + (r.is_reg ? ' (regularisation)' : ''), 'ds-name');
      if (r.error) {
        const td = el('td', 'ds-err', r.error);
        td.colSpan = 7;
        tr.append(td);
        body.append(tr);
        continue;
      }
      dsCell(tr, String(r.num_repeats), 'ds-n');
      dsCell(tr, String(r.images), 'ds-n');
      const w = dsCell(tr, r.is_reg || !trainEff ? '-' : pct(r.effective || 0), 'ds-n');
      if (!r.is_reg && trainEff) {
        w.title = r.images + ' images x ' + r.num_repeats + ' repeats = '
          + (r.effective || 0) + ' of ' + trainEff + ' per epoch';
      }
      dsCell(tr, String(r.captions), 'ds-n');
      dsCell(tr, WH(r.max), 'ds-n');
      dsCell(tr, WH(r.min), 'ds-n');
      dsCell(tr, WH(r.avg), 'ds-n');
      body.append(tr);
    }

    const foot = el('tfoot');
    const t = res.total || {};
    const ftr = el('tr');
    dsCell(ftr, 'Total', 'ds-name');
    // Repeats do not add up, so the Total holds the slot and says nothing.
    // The steps line below carries the images-times-repeats figure.
    dsCell(ftr, '', 'ds-n');
    dsCell(ftr, String(t.images == null ? 0 : t.images), 'ds-n');
    dsCell(ftr, trainEff ? '100%' : '-', 'ds-n');
    dsCell(ftr, String(t.captions == null ? 0 : t.captions), 'ds-n');
    dsCell(ftr, WH(t.max), 'ds-n');
    dsCell(ftr, WH(t.min), 'ds-n');
    dsCell(ftr, WH(t.avg), 'ds-n');
    foot.append(ftr);

    table.append(cap, head, body, foot);
    return table;
  }

  function stepsLine(res) {
    const steps = res.steps_per_epoch || 0;
    if (!steps) return 'No images yet, so there are no steps to count.';
    let out = 'About ' + steps + (steps === 1 ? ' step' : ' steps')
      + ' per epoch at batch size ' + res.batch_size + '.';
    if (res.total_steps) {
      out += ' About ' + res.total_steps + ' steps over '
        + res.epochs + (res.epochs === 1 ? ' epoch' : ' epochs');
      if (res.total_steps_bs1 && res.batch_size > 1) {
        out += ' (' + res.total_steps_bs1 + ' at batch size 1)';
      }
      out += '.';
    }
    return out;
  }

  function captionLine(res) {
    const t = res.total || {};
    const missing = t.missing_captions || 0;
    if (!missing) return '';
    const ext = res.caption_extension || '.txt';
    return missing + (missing === 1 ? ' image has' : ' images have')
      + ' no ' + ext + ' file beside '
      + (missing === 1 ? 'it, so it trains' : 'them, so they train')
      + ' with no caption.';
  }

  function renderDatasetPreview() {
    const box = el('div', 'dsview');
    const top = el('div', 'dsview-top');
    top.append(el('h3', 'blockhead', 'What is in this folder'));
    const refresh = el('button', 'tbtn', 'Refresh');
    refresh.type = 'button';
    refresh.addEventListener('click', () => loadDataset(true));
    top.append(refresh);

    const line = el('p', 'quiet dsview-line', 'Choose a train folder.');
    const table = el('div', 'dsview-table');
    const steps = el('p', 'dsview-steps');
    const notes = el('div', 'dsview-notes');
    box.append(top, line, table, steps, notes);

    state.dsUi = { line, table, steps, notes, refresh };
    paintDataset();
    queueDataset();
    return box;
  }

  function paintDataset() {
    const ui = state.dsUi;
    if (!ui) return;
    const res = state.ds;
    ui.table.textContent = '';
    ui.notes.textContent = '';
    ui.steps.textContent = '';
    if (!res) return;

    if (res.errors && res.errors.length) {
      ui.line.textContent = humanMessage(res.errors[0]).text;
      return;
    }
    const t = res.total || {};
    ui.line.textContent = t.images
      + (t.images === 1 ? ' image in ' : ' images in ')
      + (res.rows.length === 1 ? '1 folder.' : res.rows.length + ' folders.');
    ui.table.append(datasetTable(res));
    ui.steps.textContent = stepsLine(res);

    const lines = [];
    const cap = captionLine(res);
    if (cap) lines.push(cap);
    for (const n of res.notes || []) lines.push(n);
    if (t.unreadable) {
      lines.push(t.unreadable + (t.unreadable === 1 ? ' file' : ' files')
        + ' could not be read, so no size was counted for '
        + (t.unreadable === 1 ? 'it' : 'them') + '.');
    }
    for (const n of lines) ui.notes.append(el('p', 'dsview-note', n));
  }

  function queueDataset() {
    clearTimeout(state.dsTimer);
    state.dsTimer = setTimeout(loadDataset, 450);
  }

  async function loadDataset(force) {
    const ui = state.dsUi;
    if (!ui) return;
    clearTimeout(state.dsTimer);
    if (!String(state.values.train_dir || '').trim()) {
      state.ds = null;
      ui.line.textContent = 'Choose a train folder.';
      paintDataset();
      return;
    }
    if (state.dsAbort) state.dsAbort.abort();
    const ac = new AbortController();
    state.dsAbort = ac;
    ui.line.textContent = 'Reading folder';
    ui.refresh.disabled = true;
    try {
      const res = await fetch(BASE + '/api/dataset', Object.assign(
        jsonPost({ values: sendValues(), force: !!force }), { signal: ac.signal }));
      if (!res.ok) throw new Error('dataset ' + res.status);
      state.ds = await res.json();
    } catch (err) {
      if (err.name === 'AbortError') return;
      state.ds = null;
      ui.line.textContent = 'Could not read the folder: ' + err.message;
      ui.refresh.disabled = false;
      paintDataset();
      return;
    }
    paintDataset();
    if (force) {
      clearTimeout(state.previewTimer);
      await runPreview();
    }
    ui.refresh.disabled = false;
  }

  // ------------------------------------------------------------- rail highlight

  let railObs = null;

  function observeSections() {
    if (railObs) railObs.disconnect();
    const buttons = Array.from($('rail').children);
    const seen = new Map();
    railObs = new IntersectionObserver((entries) => {
      for (const e of entries) seen.set(e.target.id, e);
      let best = null;
      for (const e of seen.values()) {
        if (!e.isIntersecting) continue;
        if (!best || e.boundingClientRect.top < best.boundingClientRect.top) best = e;
      }
      if (!best) return;
      for (const b of buttons) {
        b.setAttribute('aria-current', b.dataset.target === best.target.id ? 'true' : 'false');
      }
    }, { rootMargin: '-180px 0px -55% 0px', threshold: 0 });
    for (const s of $('form').children) railObs.observe(s);
  }

  // ------------------------------------------------------------- search

  function buildIndex() {
    const idx = [];
    const labels = new Map();
    for (const o of state.schema.options) {
      labels.set(o.key, prettyKey(o.key));
      idx.push({
        key: o.key,
        label: prettyKey(o.key),
        help: o.help || '',
        ess: ESS_KEYS.includes(o.key),
      });
    }
    state.index = idx;
    state.labelByKey = labels;
    // Longest key first, so "network_dim" is matched before "dim" could be.
    state.keyOrder = Array.from(labels.keys()).sort((a, b) => b.length - a.length);
  }

  // The server's checks name schema keys. The form names fields. This turns
  // one into the other and reports which field the message is about.
  function humanMessage(text) {
    let out = String(text == null ? '' : text);
    let first = null;
    for (const key of state.keyOrder || []) {
      const mk = () => new RegExp('(^|[^A-Za-z0-9_])' + key + '(?![A-Za-z0-9_])', 'g');
      if (!mk().test(out)) continue;
      if (!first) first = key;
      const label = state.labelByKey.get(key) || key;
      out = out.replace(mk(), (_whole, lead) => lead + label);
    }
    return { text: out, key: first };
  }

  function search(q) {
    q = q.trim().toLowerCase();
    if (!q) return [];
    const out = [];
    for (const it of state.index) {
      const k = it.key.toLowerCase();
      const l = it.label.toLowerCase();
      const h = it.help.toLowerCase();
      let score = -1;
      if (k === q || l === q) score = 0;
      else if (k.startsWith(q) || l.startsWith(q)) score = 1;
      else if (k.includes(q) || l.includes(q)) score = 2;
      else if (h.includes(q)) score = 3;
      if (score >= 0) out.push({ it, score });
    }
    out.sort((a, b) => a.score - b.score || a.it.label.localeCompare(b.it.label));
    return out.slice(0, 40).map((x) => x.it);
  }

  function renderHits() {
    const box = $('searchResults');
    box.textContent = '';
    if (!state.hits.length) {
      box.hidden = true;
      $('search').setAttribute('aria-expanded', 'false');
      return;
    }
    state.hits.forEach((it, i) => {
      const b = el('button', 'hit' + (i === state.hitAt ? ' on' : ''));
      b.type = 'button';
      const line = el('div');
      line.append(el('b', null, it.label), document.createTextNode(' '));
      line.append(el('em', null, it.key));
      b.append(line);
      if (it.help) b.append(el('span', null, it.help));
      b.addEventListener('click', () => jumpTo(it));
      box.append(b);
    });
    box.hidden = false;
    $('search').setAttribute('aria-expanded', 'true');
  }

  function jumpTo(it) {
    const row = state.rows.get(it.key);
    if (!row) return;
    const node = row.node;

    let p = node.parentElement;
    while (p) {
      if (p.tagName === 'DETAILS') p.open = true;
      p = p.parentElement;
    }

    $('searchResults').hidden = true;
    $('search').setAttribute('aria-expanded', 'false');
    state.hits = [];
    state.hitAt = -1;

    node.scrollIntoView({
      behavior: reduceMotion() ? 'auto' : 'smooth',
      block: 'center',
    });
    node.classList.remove('lit');
    void node.offsetWidth;
    node.classList.add('lit');
    setTimeout(() => node.classList.remove('lit'), 1600);
    const f = node.querySelector('input, select, textarea');
    if (f) setTimeout(() => f.focus({ preventScroll: true }), 220);
  }

  function wireSearch() {
    const input = $('search');
    input.addEventListener('input', () => {
      state.hits = search(input.value);
      state.hitAt = state.hits.length ? 0 : -1;
      renderHits();
    });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        if (!state.hits.length) return;
        e.preventDefault();
        const d = e.key === 'ArrowDown' ? 1 : -1;
        state.hitAt = (state.hitAt + d + state.hits.length) % state.hits.length;
        renderHits();
        return;
      }
      if (e.key === 'Enter') {
        e.preventDefault();
        const it = state.hits[state.hitAt < 0 ? 0 : state.hitAt];
        if (it) jumpTo(it);
        return;
      }
      if (e.key === 'Escape') {
        state.hits = [];
        state.hitAt = -1;
        renderHits();
        input.blur();
      }
    });
    document.addEventListener('click', (e) => {
      if (!e.target.closest('.finder')) {
        $('searchResults').hidden = true;
        input.setAttribute('aria-expanded', 'false');
      }
      if (!e.target.closest('.presetbox')) $('presetPop').hidden = true;
    });
  }

  // ------------------------------------------------------------- mode switch

  // The buttons and the indicator are built once and then kept, so a
  // change of mode slides the indicator from the old button to the new one
  // instead of rebuilding it at the left edge. The first placement, and any
  // placement after a resize, lands without a transition.
  function renderSwitch(holder, items, current, onPick) {
    let sw = holder._sw;
    if (!sw || sw.items !== items) {
      holder.textContent = '';
      const ind = el('div', 'switch-ind');
      holder.append(ind);
      const btns = items.map((it) => {
        const b = el('button', null, it.label);
        b.type = 'button';
        b.addEventListener('click', () => sw.onPick(it.id));
        holder.append(b);
        return b;
      });
      sw = holder._sw = { items, ind, btns, placed: false };
      if (window.ResizeObserver) {
        new ResizeObserver(() => sw.place(false)).observe(holder);
      }
    }
    sw.onPick = onPick;
    sw.current = current;
    sw.btns.forEach((b, i) => b.setAttribute('aria-pressed', String(items[i].id === current)));
    sw.place = (animate) => {
      const b = sw.btns[items.findIndex((x) => x.id === sw.current)];
      if (!b || !b.offsetWidth) return;
      const still = !animate || !sw.placed;
      if (still) sw.ind.style.transition = 'none';
      sw.ind.style.width = b.offsetWidth + 'px';
      sw.ind.style.transform = 'translateX(' + b.offsetLeft + 'px)';
      if (still) {
        void sw.ind.offsetWidth;
        sw.ind.style.transition = '';
      }
      sw.placed = true;
    };
    sw.place(true);
    if (!sw.placed) requestAnimationFrame(() => sw.place(false));
    return sw.place;
  }

  function currentFamily() {
    if (state.mode.startsWith('sdxl_vpred')) return 'sdxl_vpred';
    if (state.mode.startsWith('anima')) return 'anima';
    return 'sdxl';
  }

  function currentKind() {
    return state.mode.endsWith('finetune') ? 'finetune' : 'lora';
  }

  function renderModeControls() {
    renderSwitch($('familySwitch'), FAMILIES, currentFamily(),
      (id) => setMode(id + '_' + currentKind()));
    renderSwitch($('kindSwitch'), KINDS, currentKind(),
      (id) => setMode(currentFamily() + '_' + id));
  }

  // ------------------------------------------------------------- mode load

  async function setMode(mode, valuesOverride) {
    const trainDir = state.values.train_dir || state.machineTrainDir;
    state.mode = mode;
    const schema = await api(BASE + '/api/schema/' + encodeURIComponent(mode));
    state.schema = schema;
    state.optByKey = new Map(schema.options.map((o) => [o.key, o]));
    state.values = valuesOverride
      ? freshValues(schema, valuesOverride)
      : freshValues(schema, readLocal(mode));
    if (!state.values.train_dir) state.values.train_dir = trainDir;
    saveLocal();
    renderModeControls();
    renderStrip();
    renderForm();
    loadPresets();
    queuePreview();
  }

  // ------------------------------------------------------------- presets

  const presetId = (p) => String(p.file || p.name).replace(/\.toml$/i, '');

  async function loadPresets() {
    let list = [];
    try {
      const res = await api(BASE + '/api/presets?mode=' + encodeURIComponent(state.mode));
      list = res.presets || [];
    } catch (_) { list = []; }
    state.presets = list;

    const sel = $('presetSelect');
    sel.textContent = '';
    const head = el('option', null, 'Preset');
    head.value = '';
    sel.append(head);

    const mk = (label, rows) => {
      if (!rows.length) return;
      const g = el('optgroup');
      g.label = label;
      for (const p of rows) {
        const o = el('option', null, p.name);
        // The file stem is the identity the API accepts; the display name
        // ("SDXL LoRA 24GB") does not resolve to a file.
        o.value = presetId(p);
        o.dataset.builtin = String(!!p.builtin);
        g.append(o);
      }
      sel.append(g);
    };
    mk('Base', list.filter((p) => p.builtin));
    mk('Saved', list.filter((p) => !p.builtin));
    $('presetDelete').disabled = true;
  }

  function wirePresets() {
    const sel = $('presetSelect');
    sel.addEventListener('change', async () => {
      const id = sel.value;
      const p = state.presets.find((x) => presetId(x) === id);
      $('presetDelete').disabled = !p || p.builtin;
      if (!p) return;
      try {
        const full = await api(BASE + '/api/presets/' + encodeURIComponent(id));
        const trainDir = state.values.train_dir || state.machineTrainDir;
        const current = state.values;
        state.values = freshValues(state.schema, full.values || {});
        if (full.builtin && full.preserve_paths) {
          for (const key of ['pretrained_model_name_or_path', 'vae', 'qwen3',
            'llm_adapter_path', 't5_tokenizer_path', 'train_dir', 'output_name', 'sample_prompts']) {
            if (key in state.values && current[key] != null &&
                !Object.prototype.hasOwnProperty.call(full.values || {}, key)) {
              state.values[key] = current[key];
            }
          }
        }
        if (!state.values.train_dir) state.values.train_dir = trainDir;
        saveLocal();
        renderStrip();
        renderForm();
        queuePreview();
        // A preset written when the dataset was a list of subsets is
        // migrated on load; say so once rather than silently moving it.
        const w = full.warnings || [];
        note(w.length ? w[0] : 'Loaded preset ' + p.name + '.');
      } catch (err) {
        note('Could not load preset: ' + err.message, true);
      }
    });

    $('presetSave').addEventListener('click', () => {
      const pop = $('presetPop');
      pop.hidden = !pop.hidden;
      $('presetNote').textContent = '';
      if (!pop.hidden) $('presetName').focus();
    });
    $('presetCancel').addEventListener('click', () => { $('presetPop').hidden = true; });

    $('presetConfirm').addEventListener('click', async () => {
      const name = $('presetName').value.trim();
      if (!name) { $('presetNote').textContent = 'Give the preset a name.'; return; }
      const values = sendValues();
      for (const k of state.schema.secret_keys || []) delete values[k];
      try {
        const saved = await api(BASE + '/api/presets', jsonPost({ name, mode: state.mode, values }));
        $('presetPop').hidden = true;
        $('presetName').value = '';
        await loadPresets();
        $('presetSelect').value = presetId(saved);
        $('presetDelete').disabled = false;
        note('Saved preset ' + name + '.');
      } catch (err) {
        $('presetNote').textContent = err.message;
      }
    });

    $('presetDelete').addEventListener('click', async () => {
      const name = $('presetSelect').value;
      if (!name) return;
      const btn = $('presetDelete');
      if (btn.dataset.armed !== name) {
        btn.dataset.armed = name;
        btn.textContent = 'Delete?';
        setTimeout(() => {
          if (btn.dataset.armed === name) {
            btn.dataset.armed = '';
            btn.textContent = 'Delete';
          }
        }, 4000);
        return;
      }
      btn.dataset.armed = '';
      btn.textContent = 'Delete';
      try {
        await api(BASE + '/api/presets/' + encodeURIComponent(name), { method: 'DELETE' });
        await loadPresets();
        note('Deleted preset ' + name + '.');
      } catch (err) {
        note('Could not delete preset: ' + err.message, true);
      }
    });
  }

  function note(text, bad) {
    const q = $('queue');
    q.innerHTML = '';
    q.append(el('b', null, text));
    q.style.color = bad ? 'var(--red)' : '';
    setTimeout(() => { q.style.color = ''; renderQueue(); }, 3200);
  }

  function wireRunConfig() {
    let action = 'export';
    let returnFocus = null;
    const close = () => {
      $('configModal').hidden = true;
      if (returnFocus) returnFocus.focus();
    };
    for (const kind of ['import', 'export']) {
      const btn = $(kind === 'import' ? 'configImport' : 'configExport');
      btn.addEventListener('click', () => {
        action = kind;
        returnFocus = btn;
        $('configTitle').textContent = kind === 'import' ? 'Import run config' : 'Export run config';
        $('configApply').textContent = kind === 'import' ? 'Import' : 'Export';
        const base = (state.values.train_dir || '').replace(/[\\/]$/, '');
        $('configPath').value = (base ? base + '/' : '') +
          (state.values.output_name || 'run') + '.run.toml';
        $('configNote').textContent = 'Start automatically saves this config beside your dataset folders.';
        $('configModal').hidden = false;
        $('configPath').focus();
      });
    }
    $('configCancel').addEventListener('click', close);
    $('configBrowse').addEventListener('click', () =>
      openBrowse($('configPath').value, 'file', (path) => { $('configPath').value = path; }, { id: 'configPath' }));
    $('configApply').addEventListener('click', async () => {
      const btn = $('configApply');
      btn.disabled = true;
      try {
        const result = await api(BASE + '/api/runconfig/' + action, jsonPost({
          path: $('configPath').value.trim(), mode: state.mode, values: sendValues(),
        }));
        if (action === 'import') await setMode(result.mode, result.values);
        close();
        note((action === 'import' ? 'Imported ' : 'Exported ') + result.path +
          ((result.warnings || []).length ? '. ' + result.warnings[0] : ''));
      } catch (err) { $('configNote').textContent = err.message; }
      finally { btn.disabled = false; }
    });
    document.addEventListener('keydown', (e) => {
      if (!$('browse').hidden || $('configModal').hidden) return;
      if (e.key === 'Escape') { e.preventDefault(); close(); }
      else trapTab(e, $('configModal'));
    }, true);
  }

  // ------------------------------------------------------------- preview

  function queuePreview() {
    clearTimeout(state.previewTimer);
    state.previewTimer = setTimeout(runPreview, 400);
  }

  async function runPreview() {
    if (state.previewAbort) state.previewAbort.abort();
    const ac = new AbortController();
    state.previewAbort = ac;
    try {
      const res = await fetch(BASE + '/api/preview', Object.assign(
        jsonPost({ mode: state.mode, values: sendValues() }), { signal: ac.signal }));
      if (!res.ok) throw new Error('preview ' + res.status);
      state.preview = await res.json();
    } catch (err) {
      if (err.name === 'AbortError') return;
      state.preview = { errors: ['Could not reach the server: ' + err.message], warnings: [], command: [] };
    }
    renderChecks();
  }

  function renderChecks() {
    const box = $('checks');
    box.textContent = '';
    const p = state.preview;
    if (!p) {
      box.append(el('p', 'chk-ok', 'Checking the form.'));
      return;
    }
    const errs = p.errors || [];
    const warns = p.warnings || [];
    const line = (raw, cls, word) => {
      const msg = humanMessage(raw);
      let target = null;
      if (msg.key && state.rows.has(msg.key)) target = { key: msg.key };
      const r = el(target ? 'button' : 'div', 'chk ' + cls);
      if (target) {
        r.type = 'button';
        r.title = 'Go to this field';
        r.addEventListener('click', () => jumpTo(target));
      }
      r.append(el('span', 'chk-k', word), el('span', 'chk-t', msg.text));
      box.append(r);
    };
    for (const e of errs) line(e, 'chk-err', 'error');
    for (const w of warns) line(w, 'chk-warn', 'note');
    if (!errs.length && !warns.length) {
      box.append(el('p', 'chk-ok', 'The form is ready.'));
    }

    const cmd = (p.command || []).join(' ');
    $('cmdText').textContent = cmd || 'Fix the errors above and the command appears here.';
    $('cmdCopy').disabled = !cmd;

    const running = state.jobState === 'running' || state.jobState === 'queued';
    $('startBtn').disabled = !running && errs.length > 0;
  }

  // ------------------------------------------------------------- moon dial

  const DIAL = { cx: 110, cy: 96, r: 80 };
  let dialShown = 0;
  let dialTarget = 0;
  let dialRaf = 0;

  function litPath(f) {
    const { cx, cy, r } = DIAL;
    f = Math.min(1, Math.max(0, f));
    if (f <= 0.0005) return '';
    const rx = Math.abs(1 - 2 * f) * r;
    const sweep = f < 0.5 ? 0 : 1;
    return 'M ' + cx + ' ' + (cy - r) +
      ' A ' + r + ' ' + r + ' 0 0 1 ' + cx + ' ' + (cy + r) +
      ' A ' + rx.toFixed(3) + ' ' + r + ' 0 0 ' + sweep + ' ' + cx + ' ' + (cy - r) + ' Z';
  }

  function paintDial(f) {
    const d = litPath(f);
    const idle = state.jobState === 'idle' && f <= 0.0005;
    $('dialLit').setAttribute('d', idle ? '' : d);
    $('litShape').setAttribute('d', idle ? '' : d);
    $('dialEdge').setAttribute('d', idle ? litPath(0.07) : d);
  }

  function tickDial() {
    dialRaf = 0;
    const gap = dialTarget - dialShown;
    if (Math.abs(gap) < 0.0015) {
      dialShown = dialTarget;
      paintDial(dialShown);
      return;
    }
    dialShown += gap * 0.14;
    paintDial(dialShown);
    dialRaf = requestAnimationFrame(tickDial);
  }

  function setDial(f, stateName) {
    dialTarget = Math.min(1, Math.max(0, f || 0));
    const svg = $('dial');
    svg.classList.toggle('is-failed', stateName === 'failed');
    svg.classList.toggle('is-stopped', stateName === 'stopped');
    $('dialState').textContent = stateName;
    $('dialNum').textContent = Math.round(dialTarget * 100) + '%';
    if (reduceMotion()) {
      dialShown = dialTarget;
      paintDial(dialShown);
      return;
    }
    if (!dialRaf) dialRaf = requestAnimationFrame(tickDial);
  }

  function renderMets() {
    const p = state.progress || {};
    const rows = [
      ['step', p.step != null ? p.step + ' / ' + (p.total != null ? p.total : '?') : '-'],
      ['epoch', p.epoch != null ? p.epoch + ' / ' + (p.epochs_total != null ? p.epochs_total : '?') : '-'],
      ['speed', p.it_per_s != null
        ? (p.it_per_s >= 1
          ? p.it_per_s.toFixed(2) + ' it/s'
          : (1 / p.it_per_s).toFixed(2) + ' s/it')
        : '-'],
      ['eta', p.eta_s != null ? fmtSecs(p.eta_s) : '-'],
      ['loss', (p.avr_loss != null ? p.avr_loss : p.loss) != null
        ? Number(p.avr_loss != null ? p.avr_loss : p.loss).toFixed(4) : '-'],
      ['elapsed', p.elapsed_s != null ? fmtSecs(p.elapsed_s) : '-'],
    ];
    const dl = $('mets');
    dl.textContent = '';
    for (const [k, v] of rows) {
      const d = el('div', 'met');
      d.append(el('dt', null, k), el('dd', null, v));
      dl.append(d);
    }
  }

  // ------------------------------------------------------------- loss curve

  let curveRaf = 0;

  function drawCurve(canvas, pts, note, emptyText, checkpoints = [], axis = "Step") {
    // An empty plot frame is just dead space, so it only appears with data.
    canvas.hidden = !pts.length;
    const w = canvas.clientWidth || 340;
    const h = canvas.clientHeight || 130;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);

    if (note) {
      if (pts.length < 2) {
        note.textContent = pts.length === 1
          ? axis + ' ' + pts[0].x + ': loss ' + pts[0].y.toFixed(4) + '.'
          : (emptyText || 'No loss data yet.');
      } else {
        let lo = Infinity, hi = -Infinity;
        for (const p of pts) { if (p.y < lo) lo = p.y; if (p.y > hi) hi = p.y; }
        note.textContent = pts.length + ' readings. now ' + pts[pts.length - 1].y.toFixed(4) +
          ', low ' + lo.toFixed(4) + ', high ' + hi.toFixed(4) + '.';
      }
    }
    if (!pts.length) return;

    const pad = 48;
    let xlo = Infinity, xhi = -Infinity, ylo = Infinity, yhi = -Infinity;
    for (const p of pts) {
      if (p.x < xlo) xlo = p.x;
      if (p.x > xhi) xhi = p.x;
      if (p.y < ylo) ylo = p.y;
      if (p.y > yhi) yhi = p.y;
    }
    const singleX = xhi === xlo;
    if (yhi === ylo) { yhi = ylo + Math.abs(ylo || 1) * 0.1 + 1e-6; }
    const X = (v) => singleX ? w / 2 : pad + ((v - xlo) / (xhi - xlo)) * (w - pad * 2);
    const Y = (v) => h - pad - ((v - ylo) / (yhi - ylo)) * (h - pad * 2);

    g.font = '11px "Open Sans", sans-serif';
    g.fillStyle = 'rgba(210,206,196,0.7)';
    g.textAlign = 'left';
    g.fillText(yhi.toFixed(4), 0, pad);
    g.fillText(ylo.toFixed(4), 0, h - pad);
    g.fillText(String(xlo), pad, h - 8);
    g.textAlign = 'right';
    g.fillText(axis + ' ' + xhi, w - pad, h - 8);
    for (const checkpoint of checkpoints) {
      if (checkpoint.epoch == null || checkpoint.epoch < xlo || checkpoint.epoch > xhi) continue;
      const x = X(checkpoint.epoch);
      g.strokeStyle = 'rgba(210,206,196,0.3)';
      g.setLineDash([3, 4]);
      g.beginPath(); g.moveTo(x, pad); g.lineTo(x, h - pad); g.stroke();
      g.setLineDash([]);
      g.fillStyle = 'rgba(210,206,196,0.95)';
      g.fillRect(x - 3, h - pad - 3, 6, 6);
    }
    // Each number sits centered under its line. Where lines are too close to
    // label them all, numbers are dropped counting back from the last one.
    const marked = [...new Set(checkpoints.map((c) => c.epoch))]
      .filter((e) => e != null && e >= xlo && e <= xhi).sort((a, b) => b - a);
    g.textAlign = 'center';
    let edge = Infinity;
    for (const e of marked) {
      const text = 'E' + e;
      const half = g.measureText(text).width / 2;
      if (X(e) + half > edge) continue;
      g.fillText(text, X(e), h - pad + 17);
      edge = X(e) - half - 6;
    }
    g.lineJoin = 'round';
    g.lineCap = 'round';
    g.strokeStyle = 'rgba(210,206,196,0.88)';
    g.lineWidth = 1.4;
    g.beginPath();
    g.moveTo(X(pts[0].x), Y(pts[0].y));
    for (let i = 1; i < pts.length; i++) g.lineTo(X(pts[i].x), Y(pts[i].y));
    g.stroke();

    g.fillStyle = 'rgba(210,206,196,0.95)';
    for (const p of pts) {
      g.beginPath();
      g.arc(X(p.x), Y(p.y), 2.4, 0, Math.PI * 2);
      g.fill();
    }
    return pts.map((p) => ({ epoch: p.x, left: X(p.x), top: Y(p.y) }));
  }

  let epochView = null;
  let epochOpener = null;
  let epochRequest = 0;

  function makeEpochInteractive(canvas, name) {
    canvas.setAttribute('role', 'button');
    canvas.setAttribute('tabindex', '0');
    canvas.setAttribute('aria-label', 'Expand loss / epoch graph');
    canvas.title = 'Click to explore epochs, checkpoints and samples';
    canvas.addEventListener('click', () => openEpochViewer(name(), canvas));
    canvas.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        openEpochViewer(name(), canvas);
      }
    });
  }

  async function openEpochViewer(name, opener) {
    if (!name) return;
    const request = ++epochRequest;
    epochOpener = opener;
    epochView = { name, epochs: [], checkpoints: [], samples: [], selected: null };
    $('epochViewer').hidden = false;
    $('epochRun').textContent = name;
    $('epochClose').focus();
    renderEpochViewer();
    $('epochNote').textContent = 'Loading epoch data…';
    try {
      const [data, samples] = await Promise.all([
        api(BASE + '/api/runs/' + encodeURIComponent(name) + '/epochs'),
        api(BASE + '/api/runs/' + encodeURIComponent(name) + '/samples'),
      ]);
      if (request !== epochRequest || !epochView) return;
      epochView.epochs = data.epochs || [];
      epochView.checkpoints = data.checkpoints || [];
      epochView.samples = samples.samples || [];
      epochView.selected = epochView.epochs.at(-1)?.epoch ?? null;
      renderEpochViewer();
    } catch (e) {
      if (request === epochRequest) $('epochNote').textContent = 'Could not load epoch data: ' + e.message;
    }
  }

  function closeEpochViewer() {
    ++epochRequest;
    epochView = null;
    $('epochViewer').hidden = true;
    epochOpener?.focus();
  }

  function selectEpoch(epoch) {
    if (!epochView) return;
    epochView.selected = epoch;
    renderEpochDetails();
  }

  function renderEpochViewer() {
    if (!epochView) return;
    const focusedEpoch = document.activeElement?.closest('.epoch-dot')?.dataset.epoch;
    const positions = drawCurve($('epochCurve'), epochView.epochs.map((e) => ({ x: e.epoch, y: e.loss })),
      $('epochNote'), 'No epoch loss recorded yet.', epochView.checkpoints, 'Epoch') || [];
    $('epochDots').replaceChildren();
    $('epochSelect').replaceChildren();
    for (const e of epochView.epochs) {
      const option = el('option', null, 'Epoch ' + e.epoch);
      option.value = e.epoch;
      $('epochSelect').append(option);
    }
    for (const p of positions) {
      const reading = epochView.epochs.find((e) => e.epoch === p.epoch);
      const dot = el('button', 'epoch-dot');
      dot.type = 'button';
      dot.dataset.epoch = p.epoch;
      dot.style.left = p.left + 'px';
      dot.style.top = p.top + 'px';
      dot.title = 'Epoch ' + p.epoch + ' · loss ' + reading.loss;
      dot.setAttribute('aria-label', dot.title);
      dot.addEventListener('click', () => selectEpoch(p.epoch));
      dot.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          e.preventDefault();
          const index = epochView.epochs.findIndex((r) => r.epoch === p.epoch);
          const next = epochView.epochs[index + (e.key === 'ArrowRight' ? 1 : -1)];
          if (next) {
            selectEpoch(next.epoch);
            $('epochDots').querySelector('[data-epoch="' + next.epoch + '"]').focus();
          }
        }
      });
      $('epochDots').append(dot);
    }
    renderEpochDetails();
    if (focusedEpoch) $('epochDots').querySelector('[data-epoch="' + focusedEpoch + '"]')?.focus({ preventScroll: true });
  }

  function renderEpochDetails() {
    const v = epochView;
    if (!v) return;
    const reading = v.epochs.find((e) => e.epoch === v.selected);
    $('epochSelect').value = v.selected ?? '';
    $('epochSelect').disabled = !reading;
    const index = v.epochs.indexOf(reading);
    $('epochPrev').disabled = index <= 0;
    $('epochNext').disabled = index < 0 || index >= v.epochs.length - 1;
    for (const dot of $('epochDots').children) dot.setAttribute('aria-pressed', String(Number(dot.dataset.epoch) === v.selected));
    $('epochReading').textContent = reading
      ? 'Epoch ' + reading.epoch + ' · loss ' + reading.loss + (reading.step == null ? '' : ' · step ' + reading.step)
      : 'Select an epoch';
    const checkpoints = reading ? v.checkpoints.filter((c) => c.epoch === v.selected ||
      (c.epoch == null && c.step != null && reading.step != null && c.step === reading.step)) : [];
    renderCheckpoints($('epochCheckpoints'), checkpoints);
    $('epochCheckpointNote').textContent = reading && !checkpoints.length ? 'No checkpoint saved for this epoch.' : '';
    // Every sample that sits on an epoch node, in node order, so the arrow
    // keys in the full image step along the graph.
    const items = sampleItems(v.name, v.samples, v.epochs, v.checkpoints)
      .filter((it) => it.where.epoch != null && v.epochs.some((e) => e.epoch === it.where.epoch))
      .sort((a, b) => a.where.epoch - b.where.epoch);
    const samples = reading ? items.filter((it) => it.where.epoch === v.selected) : [];
    $('epochSamples').replaceChildren();
    for (const it of samples) {
      const button = el('button');
      button.type = 'button';
      const img = document.createElement('img');
      img.src = it.src;
      img.alt = 'Epoch ' + v.selected + ' sample: ' + it.path;
      button.title = it.path;
      button.append(img);
      button.addEventListener('click', () => showLightbox(items, items.indexOf(it), {
        byEpoch: true,
        onMove: (to) => selectEpoch(to.where.epoch),
      }));
      $('epochSamples').append(button);
    }
    $('epochSampleNote').textContent = reading && !samples.length ? 'No sample image saved for this epoch.' : '';
  }

  function wireEpochViewer() {
    makeEpochInteractive($('curve'), () => state.runName);
    $('epochClose').addEventListener('click', closeEpochViewer);
    $('epochViewer').addEventListener('click', (e) => { if (e.target === $('epochViewer')) closeEpochViewer(); });
    $('epochSelect').addEventListener('change', () => selectEpoch(Number($('epochSelect').value)));
    for (const [id, delta] of [['epochPrev', -1], ['epochNext', 1]]) {
      $(id).addEventListener('click', () => {
        const index = epochView.epochs.findIndex((e) => e.epoch === epochView.selected);
        const next = epochView.epochs[index + delta];
        if (next) selectEpoch(next.epoch);
      });
    }
    document.addEventListener('keydown', (e) => trapTab(e, $('epochViewer')), true);
    window.addEventListener('resize', () => { if (epochView) renderEpochViewer(); });
  }

  function scheduleCurve() {
    if (curveRaf) return;
    curveRaf = requestAnimationFrame(() => {
      curveRaf = 0;
      if (state.lossDirty) {
        state.lossDirty = false;
        drawEpochCurve();
      }
    });
  }

  function renderCheckpoints(holder, checkpoints) {
    holder.textContent = '';
    for (const c of checkpoints) {
      const row = el('div', 'checkpoint');
      row.append(el('b', null, 'Epoch ' + (c.epoch == null ? '?' : c.epoch) +
        (c.step == null ? '' : ' · step ' + c.step)));
      row.append(el('span', null, c.file));
      const path = el('input', 'checkpoint-path');
      path.readOnly = true;
      path.value = c.path;
      path.setAttribute('aria-label', 'Checkpoint path for ' + c.file);
      path.addEventListener('click', () => path.select());
      row.append(path);
      if (c.exists === false) row.append(el('span', 'quiet', 'File unavailable'));
      holder.append(row);
    }
  }

  function drawEpochCurve() {
    drawCurve($('curve'), state.epochs.map((e) => ({ x: e.epoch, y: e.loss })),
      $('curveNote'), 'Waiting for the first epoch loss.', state.checkpoints, 'Epoch');
  }

  async function loadEpochs(name) {
    if (!name) return;
    try {
      const result = await api(BASE + '/api/runs/' + encodeURIComponent(name) + '/epochs');
      if (state.runName !== name) return;
      state.epochs = result.epochs || [];
      state.checkpoints = result.checkpoints || [];
      if (epochView?.name === name) {
        epochView.epochs = state.epochs;
        epochView.checkpoints = state.checkpoints;
        if (!state.epochs.some((e) => e.epoch === epochView.selected)) epochView.selected = state.epochs.at(-1)?.epoch ?? null;
        renderEpochViewer();
      }
      state.lossDirty = true;
      scheduleCurve();
    } catch (_) { /* a queued run may not be on disk yet */ }
  }

  function pushLoss(p) {
    const y = p.avr_loss != null ? p.avr_loss : p.loss;
    if (y == null || !isFinite(y)) return;
    const x = p.step != null ? p.step : state.loss.length + 1;
    const last = state.loss[state.loss.length - 1];
    if (last && last.x === x) last.y = y;
    else state.loss.push({ x, y });
    state.lossDirty = true;
    scheduleCurve();
  }

  // ------------------------------------------------------------- log

  let logPending = [];
  let logRaf = 0;

  function pushLog(line) {
    logPending.push(line);
    if (logRaf) return;
    logRaf = requestAnimationFrame(flushLog);
  }

  function flushLog() {
    logRaf = 0;
    if (!logPending.length) return;
    const box = $('log');
    const frag = document.createDocumentFragment();
    for (const l of logPending) {
      frag.append(document.createTextNode(l + '\n'));
    }
    logPending = [];
    box.append(frag);
    while (box.childNodes.length > LOG_CAP) box.removeChild(box.firstChild);
    box.hidden = box.childNodes.length === 0;
    if (state.logStick) box.scrollTop = box.scrollHeight;
    $('logNote').textContent = box.childNodes.length + ' lines' +
      (state.logStick ? '' : ', scrolling paused');
  }

  function setLog(lines) {
    const box = $('log');
    box.textContent = '';
    logPending = [];
    state.logStick = true;
    const frag = document.createDocumentFragment();
    for (const l of lines.slice(-LOG_CAP)) frag.append(document.createTextNode(l + '\n'));
    box.append(frag);
    box.hidden = box.childNodes.length === 0;
    box.scrollTop = box.scrollHeight;
    $('logNote').textContent = lines.length ? lines.length + ' lines' : 'Waiting for a run.';
  }

  function wireLog() {
    const box = $('log');
    box.addEventListener('scroll', () => {
      const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 32;
      if (stick !== state.logStick) {
        state.logStick = stick;
        $('logNote').textContent = box.childNodes.length + ' lines' +
          (stick ? '' : ', scrolling paused');
      }
    });
  }

  // ------------------------------------------------------------- job wiring

  function renderQueue() {
    const q = $('queue');
    q.innerHTML = '';
    const job = state.job;
    if (job) {
      q.append(el('b', null, job.state), document.createTextNode(' '), document.createTextNode(job.name));
    } else {
      q.append(el('b', null, 'Idle'));
    }
    if (state.queue.length) {
      q.append(document.createTextNode('. ' + state.queue.length + ' waiting'));
    }
  }

  function renderStart() {
    const btn = $('startBtn');
    const running = state.jobState === 'running' || state.jobState === 'queued';
    btn.textContent = running ? 'Stop' : 'Start';
    btn.classList.toggle('stop', running);
    const errs = (state.preview && state.preview.errors) || [];
    btn.disabled = !running && errs.length > 0;
  }

  function applyJob(job) {
    state.job = job;
    state.jobState = job ? job.state : 'idle';
    if (job) {
      state.runName = job.name;
      state.progress = job.progress || state.progress;
    }
    const p = state.progress || {};
    let f = p.pct != null ? p.pct / 100 : 0;
    if (state.jobState === 'done') f = 1;
    setDial(f, state.jobState);
    renderMets();
    renderQueue();
    renderStart();
  }

  function openStream() {
    const es = new EventSource(BASE + '/api/events');
    es.addEventListener('message', (e) => {
      let ev = null;
      try { ev = JSON.parse(e.data); } catch (_) { return; }
      // A tool runs through the same runner, so its output is tagged and goes
      // to the tool's own panel instead of the training log.
      if (ev.kind === 'tool' || (ev.job && ev.job.kind === 'tool')) {
        toolEvent(ev);
        return;
      }
      if (ev.type === 'log') {
        pushLog(ev.line);
      } else if (ev.type === 'state') {
        const job = ev.job || null;
        if (job && job.state === 'running' && state.runName !== job.name) {
          state.loss = [];
          state.epochs = [];
          state.checkpoints = [];
          state.lossDirty = true;
          scheduleCurve();
          setLog([]);
          state.samples = [];
          renderSamples();
        }
        if (job && (job.state === 'done' || job.state === 'failed' || job.state === 'stopped')) {
          applyJob(job);
          state.job = null;
          state.jobState = job.state;
          renderQueue();
          renderStart();
          loadSamples(job.name);
          loadEpochs(job.name);
          if (!$('runsDrawer').hidden) loadRuns();
        } else {
          applyJob(job);
        }
      } else if (ev.type === 'epoch' || ev.type === 'checkpoint') {
        loadEpochs(ev.name);
      } else if (ev.type === 'progress') {
        state.progress = ev.progress || {};
        const p = state.progress;
        setDial(p.pct != null ? p.pct / 100 : 0, state.jobState === 'idle' ? 'running' : state.jobState);
        renderMets();
        pushLoss(p);
      }
    });
    es.addEventListener('error', () => { /* EventSource retries on its own */ });
  }

  async function pollJob() {
    try {
      const j = await api(BASE + '/api/job');
      state.queue = j.queue || [];
      state.history = j.history || [];
      if (j.active) {
        applyJob(j.active);
        loadEpochs(j.active.name);
      } else {
        // The last job of this session is only worth showing if its run
        // folder is still on disk. Deleted run, deleted panel: show Idle.
        const last = state.history.filter((h) => h.kind !== 'tool').pop();
        let alive = false;
        if (last && !state.job) {
          try {
            await api(BASE + '/api/runs/' + encodeURIComponent(last.name));
            alive = true;
          } catch (_) { alive = false; }
        }
        if (last && !state.job && alive) {
          state.jobState = last.state;
          state.runName = last.name;
          loadEpochs(last.name);
          state.progress = last.progress || {};
          setDial(last.state === 'done' ? 1
            : (state.progress.pct != null ? state.progress.pct / 100 : 0), last.state);
          renderMets();
        }
        renderQueue();
        renderStart();
      }
    } catch (_) { /* server not up yet */ }
  }

  function wireRun() {
    $('startBtn').addEventListener('click', async () => {
      const running = state.jobState === 'running' || state.jobState === 'queued';
      if (running) {
        try { await api(BASE + '/api/stop', { method: 'POST' }); } catch (err) { note(err.message, true); }
        return;
      }
      try {
        const res = await api(BASE + '/api/train', jsonPost({ mode: state.mode, values: sendValues() }));
        if (!res.ok) {
          state.preview = res;
          renderChecks();
          note('The form has errors.', true);
          return;
        }
        state.runName = res.run;
        state.loss = [];
        state.epochs = [];
        state.checkpoints = [];
        state.lossDirty = true;
        scheduleCurve();
        setLog([]);
        state.samples = [];
        renderSamples();
        state.progress = {};
        renderMets();
        state.jobState = 'queued';
        setDial(0, 'queued');
        renderStart();
        note('Queued ' + res.run + '.');
      } catch (err) {
        note('Could not start: ' + err.message, true);
      }
    });

    // The models live in the process of the active job, so there is nothing to
    // unload without ending it. That costs work, hence the question.
    // The run panel's note can be scrolled out of view in a narrow window.
    let unloadLabel = 0;
    const unloadSaid = (text) => {
      $('unloadBtn').textContent = text;
      clearTimeout(unloadLabel);
      unloadLabel = setTimeout(() => { $('unloadBtn').textContent = 'Unload models'; }, 2500);
    };
    $('unloadBtn').addEventListener('click', async () => {
      try {
        const job = await api(BASE + '/api/job');
        if (!job.active) {
          note('Nothing is loaded. Training only holds VRAM while it runs.');
          unloadSaid('Nothing loaded');
          return;
        }
        const waiting = (job.queue || []).length;
        const what = job.active.kind === 'tool' ? 'tool' : 'training run';
        if (!window.confirm('Unload all training models?\n\nThis stops the ' + what + ' "'
          + job.active.name + '"' + (waiting ? ' and clears ' + waiting + ' waiting' : '')
          + '. Progress since the last saved checkpoint is lost.')) return;
        await api(BASE + '/api/unload', { method: 'POST' });
        note('Stopped ' + job.active.name + ' and freed its VRAM.');
        unloadSaid('Unloaded');
      } catch (err) {
        note(err.message, true);
      }
    });

    $('cmdCopy').addEventListener('click', async () => {
      const text = $('cmdText').textContent;
      const btn = $('cmdCopy');
      try {
        await navigator.clipboard.writeText(text);
      } catch (_) {
        const ta = el('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.append(ta);
        ta.select();
        try { document.execCommand('copy'); } catch (_) { /* nothing else to try */ }
        ta.remove();
      }
      btn.textContent = 'Copied';
      setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
    });
  }

  // ------------------------------------------------------------- samples

  async function loadSamples(name) {
    if (!name) return;
    try {
      const res = await api(BASE + '/api/runs/' + encodeURIComponent(name) + '/samples');
      if (state.runName !== name) return;
      state.samples = res.samples || [];
      if (epochView?.name === name) {
        epochView.samples = state.samples;
        renderEpochDetails();
      }
      renderSamples();
    } catch (_) { /* run folder may be gone */ }
  }

  function renderSamples() {
    const box = $('samples');
    box.textContent = '';
    if (!state.samples.length) {
      $('samplesNote').textContent = 'No sample images yet.';
      return;
    }
    $('samplesNote').textContent = state.samples.length + ' images.';
    const items = sampleItems(state.runName, state.samples, state.epochs, state.checkpoints);
    const frag = document.createDocumentFragment();
    items.forEach((it, i) => {
      const b = el('button');
      b.type = 'button';
      const img = el('img');
      img.src = it.src;
      img.alt = it.path;
      img.loading = 'lazy';
      b.append(img);
      b.addEventListener('click', () => showLightbox(items, i));
      frag.append(b);
    });
    box.append(frag);
  }

  // A sample's epoch comes from its name, or from the epoch logged at the
  // step it was taken; the checkpoint is the one saved at that same point.
  function sampleWhere(s, epochs, checkpoints) {
    let epoch = s.epoch;
    if (epoch == null && s.step != null) epoch = (epochs || []).find((e) => e.step === s.step)?.epoch ?? null;
    const list = checkpoints || [];
    const at = list.findIndex((c) => (epoch != null && c.epoch === epoch) ||
      (c.epoch == null && s.step != null && c.step === s.step));
    return { epoch, step: s.step, checkpoint: at < 0 ? null : list[at], number: at + 1, total: list.length };
  }

  function sampleItems(name, samples, epochs, checkpoints) {
    const base = BASE + '/api/runs/' + encodeURIComponent(name) + '/samples/';
    return (samples || []).map((s) => ({
      src: base + s.path.split('/').map(encodeURIComponent).join('/'),
      path: s.path,
      where: sampleWhere(s, epochs, checkpoints),
    }));
  }

  // byEpoch: Left/Right walk the graph's epoch nodes, keeping the same
  // prompt slot, and Up/Down walk the prompts inside one epoch.
  let lb = null;

  function showLightbox(items, index, opts = {}) {
    lb = { items, index, byEpoch: !!opts.byEpoch, onMove: opts.onMove || null, opener: document.activeElement };
    $('lightbox').hidden = false;
    renderLightbox();
    $('lbClose').focus();
  }

  function closeLightbox() {
    $('lightbox').hidden = true;
    const opener = lb && lb.opener;
    lb = null;
    if (opener && opener.isConnected) opener.focus();
    else if (!$('epochViewer').hidden) ($('epochSamples').querySelector('button') || $('epochClose')).focus();
  }

  function lbTarget(delta, across) {
    const { items, index } = lb;
    if (!lb.byEpoch) return items[index + delta] ? index + delta : -1;
    const key = (i) => items[i].where.epoch;
    const group = (k) => items.map((_, i) => i).filter((i) => key(i) === k);
    const here = group(key(index));
    if (!across) {
      const j = here.indexOf(index) + delta;
      return here[j] != null ? here[j] : -1;
    }
    const epochs = [...new Set(items.map((it) => it.where.epoch))];
    const next = epochs[epochs.indexOf(key(index)) + delta];
    if (next === undefined) return -1;
    const there = group(next);
    return there[Math.min(here.indexOf(index), there.length - 1)];
  }

  function lbMove(delta, across = true) {
    if (!lb) return;
    const to = lbTarget(delta, across);
    if (to < 0) return;
    lb.index = to;
    if (lb.onMove) lb.onMove(lb.items[to]);
    renderLightbox();
  }

  function renderLightbox() {
    const it = lb.items[lb.index];
    const w = it.where;
    $('lbImg').src = it.src;
    $('lbImg').alt = it.path;
    $('lbCap').textContent = it.path;
    $('lbEpoch').textContent = w.epoch != null ? 'Epoch ' + w.epoch : w.step != null ? 'Step ' + w.step : 'Epoch unknown';
    $('lbCkpt').textContent = w.checkpoint
      ? 'Checkpoint ' + w.number + ' of ' + w.total + ' · ' + w.checkpoint.file
      : 'No checkpoint saved here';
    $('lbCount').textContent = lb.items.length > 1 ? (lb.index + 1) + ' / ' + lb.items.length : '';
    const many = lb.items.length > 1;
    $('lbPrev').hidden = !many;
    $('lbNext').hidden = !many;
    $('lbPrev').disabled = lbTarget(-1, true) < 0;
    $('lbNext').disabled = lbTarget(1, true) < 0;
  }

  // ------------------------------------------------------------- browse

  let browseCtx = null;

  // Recent picks, shared by every picker, and the last folder each picker
  // was used in, so an empty field opens where that picker left off.
  const RECENT_KEY = 'lunartrain.browse.recent';
  const LASTDIR_KEY = 'lunartrain.browse.lastdir';
  const RECENT_MAX = 8;
  const FS_DIR_SVG = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M1.5 4.2 H6 L7.4 6 H14.5 V12.6 H1.5 Z"/></svg>';
  const FS_FILE_SVG = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 1.8 H9.4 L12.5 5 V14.2 H3.5 Z"/><path d="M9.3 1.9 V5.1 H12.4"/></svg>';
  const readLs = (k) => {
    try { const v = JSON.parse(localStorage.getItem(k)); return v && typeof v === 'object' ? v : {}; }
    catch (_) { return {}; }
  };
  const writeLs = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (_) {} };
  const looksLikeFile = (p) => /[\\/]/.test(p) && /\.[A-Za-z0-9]{2,12}$/.test(p);
  const normP = (p) => p.replace(/\//g, '\\').replace(/\\+$/, '').toLowerCase();
  const strList = (v) => (Array.isArray(v) ? v : []).filter(x => typeof x === 'string' && x);
  const baseName = (p) => p.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || p;

  function rememberPicks(id, picked) {
    const paths = (Array.isArray(picked) ? picked : [picked]).map(cleanPath).filter(Boolean);
    if (!paths.length) return;
    const rec = readLs(RECENT_KEY);
    let files = strList(rec.files);
    let dirs = strList(rec.dirs);
    const front = (arr, p) => [p, ...arr.filter(x => normP(x) !== normP(p))].slice(0, RECENT_MAX);
    for (const p of paths.slice().reverse()) {
      const isFile = looksLikeFile(p);
      if (isFile) files = front(files, p);
      const dir = isFile ? fileDir(p) : p;
      if (dir) dirs = front(dirs, dir);
    }
    writeLs(RECENT_KEY, { files, dirs });
    const first = paths[0];
    const last = looksLikeFile(first) ? fileDir(first) : first;
    if (id && last) {
      const ld = readLs(LASTDIR_KEY);
      ld[id] = last;
      writeLs(LASTDIR_KEY, ld);
    }
  }

  function markPick(row, path) {
    if (browseCtx.multi) {
      const picks = browseCtx.picks;
      const at = picks.indexOf(path);
      if (at >= 0) picks.splice(at, 1); else picks.push(path);
      for (const n of document.querySelectorAll('#browse .fsrow[data-path]')) {
        if (n.dataset.path === path) n.setAttribute('aria-current', String(at < 0));
      }
      $('browsePick').textContent = !picks.length ? 'Tick one or more files.'
        : picks.length === 1 ? picks[0] : picks.length + ' files chosen';
    } else {
      browseCtx.pick = path;
      $('browsePick').textContent = path;
      for (const n of document.querySelectorAll('#browse .fsrow')) n.setAttribute('aria-current', 'false');
      row.setAttribute('aria-current', 'true');
    }
  }

  function renderRecent() {
    const box = $('browseRecent');
    box.textContent = '';
    const rec = readLs(RECENT_KEY);
    const files = strList(rec.files);
    const dirs = strList(rec.dirs);
    box.hidden = !files.length && !dirs.length;
    if (box.hidden) return;
    const col = (title, items, isDir) => {
      if (!items.length) return;
      const c = el('div', 'fsrecent-col');
      c.append(el('p', 'fsrecent-h', title));
      for (const p of items) {
        const b = el('button', 'fsrow');
        b.type = 'button';
        b.title = p;
        b.innerHTML = isDir ? FS_DIR_SVG : FS_FILE_SVG;
        b.append(el('span', 'fsrow-n', baseName(p)), el('span', 'fsrow-where', fileDir(p.replace(/[\\/]+$/, ''))));
        if (isDir) {
          b.addEventListener('click', () => listDir(p));
        } else {
          b.dataset.path = p;
          if (browseCtx.multi) b.setAttribute('aria-current', String(browseCtx.picks.includes(p)));
          b.addEventListener('click', () => markPick(b, p));
          if (!browseCtx.multi) {
            b.addEventListener('dblclick', () => { browseCtx.onPick(p); $('browse').hidden = true; });
          }
        }
        c.append(b);
      }
      box.append(c);
    };
    col('Recent files', files, false);
    col('Recent folders', dirs, true);
  }

  // `multi` lets several files be ticked, across folders, and hands the
  // callback an array of paths instead of one. `id` names the picker, so an
  // empty field reopens in the folder that picker was last used in.
  async function openBrowse(startPath, kind, onPick, opts) {
    const multi = !!(opts && opts.multi);
    const id = opts && opts.id;
    browseCtx = { pick: null, kind, multi, picks: [],
      onPick: (picked) => { rememberPicks(id, picked); onPick(picked); } };
    $('browseTitle').textContent = multi ? 'Choose files' : 'Choose a path';
    $('browseUse').textContent = multi ? 'Add chosen' : 'Use this';
    $('browse').hidden = false;
    let dir = cleanPath(startPath);
    if (!dir && id) dir = readLs(LASTDIR_KEY)[id] || '';
    if (dir && looksLikeFile(dir)) dir = fileDir(dir);
    renderRecent();
    await listDir(dir);
  }

  async function listDir(path) {
    let res;
    try {
      res = await api(BASE + '/api/fs?path=' + encodeURIComponent(path || ''));
    } catch (err) {
      $('browseList').textContent = '';
      $('browseList').append(el('p', 'quiet', err.message));
      return;
    }
    browseCtx.here = res.path;
    browseCtx.parent = res.parent;
    $('browsePath').value = res.path || '';
    $('browseUp').disabled = !res.parent && !res.path;
    const picks = browseCtx.picks;
    const showPicks = () => {
      $('browsePick').textContent = !picks.length ? 'Tick one or more files.'
        : picks.length === 1 ? picks[0] : picks.length + ' files chosen';
    };
    if (browseCtx.multi) {
      showPicks();
    } else {
      browseCtx.pick = res.path || null;
      $('browsePick').textContent = res.path ? res.path : 'Pick a drive.';
      for (const n of document.querySelectorAll('#browseRecent .fsrow')) n.setAttribute('aria-current', 'false');
    }

    const list = $('browseList');
    list.textContent = '';
    const frag = document.createDocumentFragment();
    for (const e of res.entries) {
      const b = el('button', 'fsrow');
      b.type = 'button';
      b.innerHTML = e.dir ? FS_DIR_SVG : FS_FILE_SVG;
      b.append(el('span', 'fsrow-n', e.name));
      if (!e.dir) b.append(el('span', 'fsrow-sz', fmtBytes(e.size)));
      if (!e.dir) b.dataset.path = e.path;
      if (browseCtx.multi && !e.dir) b.setAttribute('aria-current', String(picks.includes(e.path)));
      b.addEventListener('click', () => {
        if (e.dir) listDir(e.path);
        else markPick(b, e.path);
      });
      // A double click on a file picks it and closes, as in a file dialog.
      if (!e.dir && !browseCtx.multi) {
        b.addEventListener('dblclick', () => {
          browseCtx.onPick(e.path);
          $('browse').hidden = true;
        });
      }
      frag.append(b);
    }
    if (!res.entries.length) frag.append(el('p', 'quiet', 'This folder is empty.'));
    list.append(frag);
    list.scrollTop = 0;
  }

  function wireBrowse() {
    $('browseClose').addEventListener('click', () => { $('browse').hidden = true; });
    $('browseUp').addEventListener('click', () => {
      if (!browseCtx) return;
      listDir(browseCtx.parent || '');
    });
    $('browseGo').addEventListener('click', () => listDir(cleanPath($('browsePath').value)));
    $('browsePath').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); listDir(cleanPath($('browsePath').value)); }
    });
    $('browseUse').addEventListener('click', () => {
      if (browseCtx && browseCtx.multi) {
        if (browseCtx.picks.length) browseCtx.onPick(browseCtx.picks.slice());
      } else if (browseCtx && browseCtx.pick) browseCtx.onPick(browseCtx.pick);
      $('browse').hidden = true;
    });
    $('browse').addEventListener('click', (e) => {
      if (e.target === $('browse')) $('browse').hidden = true;
    });
    $('lbClose').addEventListener('click', closeLightbox);
    $('lightbox').addEventListener('click', (e) => {
      if (e.target === $('lightbox')) closeLightbox();
    });
    $('lbPrev').addEventListener('click', () => lbMove(-1));
    $('lbNext').addEventListener('click', () => lbMove(1));
    document.addEventListener('keydown', (e) => trapTab(e, $('lightbox')), true);
  }

  // ------------------------------------------------------------- runs drawer

  async function loadRuns() {
    try {
      const res = await api(BASE + '/api/runs');
      state.runs = res.runs || [];
    } catch (_) { state.runs = []; }
    renderRunList();
  }

  function renderRunList() {
    const box = $('runList');
    box.textContent = '';
    if (!state.runs.length) {
      box.append(el('p', 'quiet', 'No training saves yet.'));
      return;
    }
    const frag = document.createDocumentFragment();
    for (const r of state.runs) {
      const b = el('button', 'runrow');
      b.type = 'button';
      b.setAttribute('aria-current', String(state.openRun === r.name));
      b.append(el('div', 'runrow-n', r.name));
      const m = el('div', 'runrow-m');
      m.append(el('span', 'st-' + (r.state || 'unknown'), r.state || 'unknown'));
      m.append(document.createTextNode(
        ' · ' + (r.mode || 'unknown mode') +
        (r.created_at ? ' · ' + fmtWhen(r.created_at) : '')));
      b.append(m);
      b.addEventListener('click', () => openRun(r.name));
      frag.append(b);
    }
    box.append(frag);
  }

  async function openRun(name) {
    state.openRun = name;
    renderRunList();
    const box = $('runDetail');
    box.textContent = '';
    box.append(el('p', 'quiet', 'Loading ' + name + '.'));
    let data;
    try {
      data = await api(BASE + '/api/runs/' + encodeURIComponent(name));
    } catch (err) {
      box.textContent = '';
      box.append(el('p', 'quiet', err.message));
      return;
    }
    let epochData = { epochs: [], checkpoints: [] };
    try {
      epochData = await api(BASE + '/api/runs/' + encodeURIComponent(name) + '/epochs');
    } catch (_) { /* no recorded epochs */ }
    if (state.openRun !== name) return;

    box.textContent = '';
    const top = el('div', 'rd-top');
    const left = el('div');
    left.append(el('div', 'rd-name', name));
    const meta = el('div', 'rd-meta');
    meta.append(el('span', 'st-' + (data.state || 'unknown'), data.state || 'unknown'));
    meta.append(document.createTextNode(
      ' · ' + (data.mode || '') +
      (data.exit_code != null ? ' · exit ' + data.exit_code : '') +
      (data.created_at ? ' · ' + fmtWhen(data.created_at) : '')));
    left.append(meta);
    top.append(left);

    const act = el('div', 'rd-act');
    const loadBtn = el('button', 'tbtn tbtn-go', 'Load settings');
    loadBtn.type = 'button';
    loadBtn.addEventListener('click', async () => {
      await setMode(data.mode, data.values || {});
      $('runsDrawer').hidden = true;
      const notes = data.value_notes || [];
      note(notes.length ? notes[0] : 'Loaded settings from ' + name + '.');
    });
    const contBtn = el('button', 'tbtn', 'Continue');
    contBtn.type = 'button';
    contBtn.title = 'Load this run\'s settings, set to pick up from its saved state or newest checkpoint';
    contBtn.addEventListener('click', async () => {
      let plan;
      try {
        plan = await api(BASE + '/api/runs/' + encodeURIComponent(name) + '/continue');
      } catch (err) {
        $('runDetail').querySelector('.rd-err')?.remove();
        $('runDetail').prepend(el('p', 'quiet rd-err', err.message));
        return;
      }
      await setMode(data.mode, Object.assign({}, data.values || {}, plan.values));
      $('runsDrawer').hidden = true;
      note(plan.note);
    });
    const delBtn = el('button', 'tbtn', 'Delete');
    delBtn.type = 'button';
    delBtn.addEventListener('click', async () => {
      if (delBtn.dataset.armed !== '1') {
        delBtn.dataset.armed = '1';
        delBtn.textContent = 'Delete for good?';
        setTimeout(() => {
          if (delBtn.dataset.armed === '1') {
            delBtn.dataset.armed = '';
            delBtn.textContent = 'Delete';
          }
        }, 4500);
        return;
      }
      try {
        await api(BASE + '/api/runs/' + encodeURIComponent(name), { method: 'DELETE' });
        state.openRun = null;
        $('runDetail').textContent = '';
        $('runDetail').append(el('p', 'quiet', 'Deleted ' + name + '.'));
        await loadRuns();
      } catch (err) {
        delBtn.textContent = 'Delete';
        delBtn.dataset.armed = '';
        $('runDetail').prepend(el('p', 'quiet', err.message));
      }
    });
    act.append(loadBtn, contBtn, delBtn);
    top.append(act);
    box.append(top);

    const cmdBlock = el('details', 'disc');
    const cmdSum = el('summary');
    cmdSum.append(el('span', 'chev'), document.createTextNode('Command'));
    const cmdBody = el('div', 'disc-body');
    cmdBody.append(el('pre', 'cmd', (data.command || []).join(' ') || 'No command recorded.'));
    cmdBlock.append(cmdSum, cmdBody);
    box.append(cmdBlock);

    const lossBlock = el('div', 'block');
    lossBlock.append(el('h3', 'blockhead', 'Loss / epoch'));
    const cv = el('canvas', 'curve');
    makeEpochInteractive(cv, () => name);
    const cvNote = el('p', 'quiet');
    const checkpointList = el('div', 'checkpoint-list');
    renderCheckpoints(checkpointList, epochData.checkpoints || []);
    lossBlock.append(cv, cvNote, checkpointList);
    box.append(lossBlock);

    const logBlock = el('div', 'block');
    logBlock.append(el('h3', 'blockhead', 'Log'));
    const logBox = el('div', 'log');
    const tail = data.log_tail || [];
    logBox.textContent = tail.length ? tail.join('\n') + '\n' : 'No log for this run.';
    logBlock.append(logBox);
    logBlock.append(el('p', 'quiet', tail.length ? tail.length + ' lines, newest last.' : ''));
    box.append(logBlock);

    const samples = data.samples || [];
    const sBlock = el('div', 'block');
    sBlock.append(el('h3', 'blockhead', 'Samples'));
    if (samples.length) {
      const grid = el('div', 'samples');
      const items = sampleItems(name, samples, epochData.epochs, epochData.checkpoints);
      items.forEach((it, i) => {
        const b = el('button');
        b.type = 'button';
        const img = el('img');
        img.src = it.src;
        img.alt = it.path;
        img.loading = 'lazy';
        b.append(img);
        b.addEventListener('click', () => showLightbox(items, i));
        grid.append(b);
      });
      sBlock.append(grid);
    } else {
      sBlock.append(el('p', 'quiet', 'No sample images.'));
    }
    box.append(sBlock);

    const pts = (epochData.epochs || []).map((e) => ({ x: e.epoch, y: e.loss }));
    logBox.scrollTop = logBox.scrollHeight;
    requestAnimationFrame(() => drawCurve(cv, pts, cvNote,
      'No epoch loss was recorded for this run.', epochData.checkpoints || [], 'Epoch'));
  }

  function closeRuns() {
    $('runsDrawer').hidden = true;
    $('runsOpen').focus();
  }

  function wireRuns() {
    $('runsOpen').addEventListener('click', () => {
      $('runsDrawer').hidden = false;
      if (!state.openRun) {
        const d = $('runDetail');
        d.textContent = '';
        d.append(el('p', 'quiet', 'Pick a save on the left to see its log, loss curve and samples.'));
      }
      loadRuns().then(() => {
        const first = $('runList').querySelector('.runrow') || $('runsClose');
        first.focus();
      });
    });
    $('runsClose').addEventListener('click', closeRuns);
    $('runsDrawer').addEventListener('click', (e) => {
      if (e.target === $('runsDrawer')) closeRuns();
    });
    // Same trap as the Tools drawer: Tab must not walk into the form behind it.
    document.addEventListener('keydown', (e) => trapTab(e, $('runsDrawer')), true);
  }

  // ------------------------------------------------------------- tools

  const tools = {
    specs: [],
    byId: new Map(),
    packages: {},
    values: {},        // tool id -> values
    current: null,
    ui: null,          // live nodes of the open panel
    previewTimer: 0,
    logId: null,
    logLines: [],
    logStick: true,
    active: null,      // the tool job the runner is working on
  };

  const TOOL_LOG_CAP = 2000;
  const toolLsKey = (id) => 'lunartrain.tool.' + id;
  const fieldDefault = (f) => (f.default === undefined ? null : f.default);

  function toolValues(id) {
    if (tools.values[id]) return tools.values[id];
    const spec = tools.byId.get(id);
    const v = {};
    for (const f of (spec ? spec.fields : [])) v[f.key] = fieldDefault(f);
    try {
      const raw = localStorage.getItem(toolLsKey(id));
      if (raw) {
        const stored = JSON.parse(raw);
        for (const f of (spec ? spec.fields : [])) {
          if (stored && f.key in stored) v[f.key] = stored[f.key];
        }
      }
    } catch (_) { /* blocked storage */ }
    tools.values[id] = v;
    return v;
  }

  function saveToolValues(id) {
    try {
      localStorage.setItem(toolLsKey(id), JSON.stringify(tools.values[id] || {}));
    } catch (_) { /* blocked storage */ }
  }

  async function loadTools() {
    if (!tools.specs.length) {
      try {
        const res = await api(BASE + '/api/tools');
        tools.specs = res.tools || [];
        tools.packages = res.packages || {};
      } catch (_) { tools.specs = []; }
      tools.byId = new Map(tools.specs.map((t) => [t.id, t]));
    }
    renderToolList();
  }

  function renderToolList() {
    const box = $('toolList');
    box.textContent = '';
    if (!tools.specs.length) {
      box.append(el('p', 'quiet', 'The server did not return any tools.'));
      return;
    }
    const frag = document.createDocumentFragment();
    for (const t of tools.specs) {
      const b = el('button', 'toolrow');
      b.type = 'button';
      b.setAttribute('aria-current', String(tools.current === t.id));
      b.append(el('div', 'toolrow-n', t.title), el('div', 'toolrow-b', t.blurb));
      b.addEventListener('click', () => openTool(t.id));
      frag.append(b);
    }
    box.append(frag);
  }

  function toolFieldsGrid(spec) {
    const grid = el('div', 'opts');
    const bools = el('div', 'opts opts-bool');
    const v = toolValues(spec.id);
    for (const f of spec.fields) {
      if (f.type === 'loras') {
        grid.append(loraListRow(spec, f, v));
        continue;
      }
      let node = null;
      const sync = () => {
        if (node) node.classList.toggle('dirty', !same(v[f.key], fieldDefault(f)));
      };
      const changed = () => { sync(); saveToolValues(spec.id); onToolChange(spec); };
      const r = optionRow(
        f,
        () => v[f.key],
        (val) => { v[f.key] = val; changed(); },
        () => { v[f.key] = fieldDefault(f); changed(); },
      );
      node = r.node;
      sync();
      (f.type === 'bool' ? bools : grid).append(node);
    }
    const wrap = el('div', 'opts-stack');
    if (grid.childNodes.length) wrap.append(grid);
    if (bools.childNodes.length) wrap.append(bools);
    return wrap;
  }

  // A list of LoRAs, each with its own strength: one row per file, so a
  // strength can never drift out of step with the file it belongs to.
  // Each row is a path box (type or paste, quoted or not) plus Browse to
  // pick the exact file. Pasting several paths into one box adds a row
  // for each. Blank rows are ignored by the command builder.
  function loraListRow(spec, f, v) {
    if (!Array.isArray(v[f.key])) v[f.key] = [];
    const list = v[f.key];
    for (let i = list.length - 1; i >= 0; i--) {
      if (!list[i] || typeof list[i] !== 'object') list.splice(i, 1);
    }
    if (!list.length) list.push({ path: '', strength: 1 });
    const changed = () => { saveToolValues(spec.id); onToolChange(spec); };

    const row = el('div', 'opt opt-wide');
    const lab = el('div', 'opt-lab');
    lab.append(el('span', null, optLabel(f)));
    const wrap = el('div', 'loralist');
    const box = el('div', 'loralist-rows');

    // Fill row i with the first path, then insert new rows after it for the
    // rest. A path already in the list is skipped.
    const placePaths = (i, paths) => {
      const have = new Set(list.filter((_, j) => j !== i)
        .map((x) => cleanPath(x.path).toLowerCase()).filter(Boolean));
      const fresh = [];
      for (const p of paths) {
        const k = p.toLowerCase();
        if (have.has(k)) continue;
        have.add(k);
        fresh.push(p);
      }
      if (!fresh.length) return;
      list[i].path = fresh[0];
      list.splice(i + 1, 0, ...fresh.slice(1).map((p) => ({ path: p, strength: 1 })));
      render();
      changed();
    };

    const render = () => {
      box.textContent = '';
      list.forEach((item, i) => {
        const r = el('div', 'lorarow');
        const input = el('input', 'path lorarow-path');
        input.type = 'text';
        input.spellcheck = false;
        input.placeholder = 'Paste a LoRA path, or Browse';
        input.value = item.path == null ? '' : String(item.path);
        input.title = input.value;
        input.setAttribute('aria-label', 'LoRA ' + (i + 1) + ' path');
        requestAnimationFrame(() => showPathEnd(input));
        input.addEventListener('paste', (e) => {
          const paths = parsePaths(e.clipboardData && e.clipboardData.getData('text'));
          const whole = input.selectionStart === 0 && input.selectionEnd === input.value.length;
          if (!paths.length || (!whole && paths.length < 2)) return;
          e.preventDefault();
          placePaths(i, paths);
        });
        input.addEventListener('input', () => {
          item.path = input.value;
          input.title = input.value;
          changed();
        });
        input.addEventListener('blur', () => {
          const c = cleanPath(input.value);
          if (c !== input.value) { input.value = c; item.path = c; changed(); }
          showPathEnd(input);
        });

        const browse = el('button', 'tbtn', 'Browse');
        browse.type = 'button';
        browse.addEventListener('click', () => {
          const start = cleanPath(item.path) || lastPath(i);
          openBrowse(start, 'any', (picked) => placePaths(i, [picked]), { id: 'lora' });
        });

        const s = el('input', 'lorarow-str');
        s.type = 'number';
        s.step = '0.05';
        s.value = item.strength == null ? '' : String(item.strength);
        s.setAttribute('aria-label', 'LoRA ' + (i + 1) + ' strength');
        s.title = 'Strength. Empty means 1.';
        s.placeholder = '1';
        s.addEventListener('input', () => {
          item.strength = s.value === '' ? null : Number(s.value);
          changed();
        });

        const rm = el('button', 'tbtn', 'Remove');
        rm.type = 'button';
        rm.setAttribute('aria-label', 'Remove LoRA ' + (i + 1));
        rm.addEventListener('click', () => {
          list.splice(i, 1);
          if (!list.length) list.push({ path: '', strength: 1 });
          render();
          changed();
        });
        r.append(input, browse, s, rm);
        box.append(r);
      });
    };
    // The folder of the nearest filled row, so Browse opens where the
    // previous LoRA came from.
    const lastPath = (i) => {
      for (let j = Math.min(i, list.length) - 1; j >= 0; j--) {
        const p = cleanPath(list[j].path);
        if (p) return p;
      }
      for (const x of list) { const p = cleanPath(x.path); if (p) return p; }
      return '';
    };
    render();

    const add = el('button', 'tbtn', 'Add LoRA');
    add.type = 'button';
    add.addEventListener('click', () => {
      list.push({ path: '', strength: 1 });
      render();
      const inputs = box.querySelectorAll('.lorarow-path');
      if (inputs.length) inputs[inputs.length - 1].focus();
    });

    const many = el('button', 'tbtn', 'Add several files');
    many.type = 'button';
    many.addEventListener('click', () => {
      openBrowse(lastPath(list.length), 'any', (picked) => {
        // Fill a trailing blank row first, then append.
        let i = list.length - 1;
        if (cleanPath(list[i].path)) { list.push({ path: '', strength: 1 }); i++; }
        placePaths(i, picked);
        if (!cleanPath(list[i].path)) { list.splice(i, 1); render(); }
      }, { multi: true, id: 'lora' });
    });

    const foot = el('div', 'loralist-foot');
    foot.append(add, many);
    wrap.append(box, foot);
    row.append(lab, wrap, el('div', 'opt-help', f.help || ''));
    return row;
  }

  function onToolChange(spec) {
    if (spec.kind !== 'job') return;
    clearTimeout(tools.previewTimer);
    tools.previewTimer = setTimeout(() => previewTool(spec.id), 400);
  }

  function toolBlock(title) {
    const b = el('div', 'block');
    b.append(el('h3', 'blockhead', title));
    return b;
  }

  function toolDisc(title) {
    const d = el('details', 'disc');
    const s = el('summary');
    s.append(el('span', 'chev'), document.createTextNode(title));
    const body = el('div', 'disc-body');
    d.append(s, body);
    return { node: d, body };
  }

  function openTool(id) {
    const spec = tools.byId.get(id);
    if (!spec) return;
    tools.current = id;
    tools.ui = null;
    renderToolList();

    const box = $('toolPanel');
    box.textContent = '';
    const head = el('div', 'tool-head');
    head.append(el('div', 'tool-name', spec.title), el('div', 'tool-blurb', spec.blurb));
    box.append(head);
    if (spec.fields.length) box.append(toolFieldsGrid(spec));

    if (spec.kind === 'job') renderJobTool(box, spec);
    else if (id === 'dataset_check') renderDatasetTool(box, spec);
    else if (id === 'lora_inspect') renderInspectTool(box, spec);
    else if (id === 'tensorboard') renderTbTool(box, spec);
    box.scrollTop = 0;
  }

  // ----- tools that run as a subprocess

  function renderJobTool(box, spec) {
    const act = el('div', 'tool-act');
    const run = el('button', 'tbtn tbtn-go', 'Run');
    run.type = 'button';
    const line = el('p', 'quiet', 'Idle.');
    act.append(run, line);
    box.append(act);

    const checks = el('div', 'checks');
    box.append(checks);

    const cmd = toolDisc('Command');
    const pre = el('pre', 'cmd', 'The command appears once the fields validate.');
    cmd.body.append(pre);
    box.append(cmd.node);

    const logBlock = toolBlock('Output');
    const log = el('div', 'log');
    log.tabIndex = 0;
    log.hidden = true;
    const logNote = el('p', 'quiet', 'Nothing has run yet.');
    logBlock.append(log, logNote);
    box.append(logBlock);

    log.addEventListener('scroll', () => {
      tools.logStick = log.scrollHeight - log.scrollTop - log.clientHeight < 32;
    });

    tools.ui = { kind: 'job', id: spec.id, run, line, checks, pre, log, logNote };

    run.addEventListener('click', async () => {
      if (run.dataset.mode === 'stop') {
        try { await api(BASE + '/api/tools/stop', { method: 'POST' }); }
        catch (err) { line.textContent = err.message; }
        return;
      }
      try {
        const res = await api(BASE + '/api/tools/' + encodeURIComponent(spec.id) + '/run',
          jsonPost({ values: toolValues(spec.id) }));
        if (!res.ok) {
          renderToolChecks(res);
          line.textContent = 'Fix the errors first.';
          return;
        }
        tools.logId = spec.id;
        tools.logLines = [];
        log.textContent = '';
        log.hidden = true;
        tools.logStick = true;
        logNote.textContent = 'Starting.';
        line.textContent = 'queued';
      } catch (err) {
        line.textContent = 'Could not start: ' + err.message;
      }
    });

    // Restore whatever this tool printed earlier in the session.
    if (tools.logId === spec.id && tools.logLines.length) {
      for (const l of tools.logLines) log.append(document.createTextNode(l + '\n'));
      log.hidden = false;
      log.scrollTop = log.scrollHeight;
      logNote.textContent = tools.logLines.length + ' lines.';
    }
    if (tools.active && tools.active.name === spec.id) renderToolJobState(tools.active);
    previewTool(spec.id);
  }

  function renderToolChecks(res) {
    if (!tools.ui || !tools.ui.checks) return;
    const box = tools.ui.checks;
    box.textContent = '';
    const errs = (res && res.errors) || [];
    const warns = (res && res.warnings) || [];
    for (const e of errs) {
      const r = el('div', 'chk chk-err');
      r.append(el('span', 'chk-k', 'error'), el('span', 'chk-t', e));
      box.append(r);
    }
    for (const w of warns) {
      const r = el('div', 'chk chk-warn');
      r.append(el('span', 'chk-k', 'note'), el('span', 'chk-t', w));
      box.append(r);
    }
    if (!errs.length && !warns.length) box.append(el('p', 'chk-ok', 'The fields are ready.'));
    const cmd = ((res && res.command) || []).join(' ');
    tools.ui.pre.textContent = cmd || 'Fix the errors above and the command appears here.';
    const busy = !!tools.active;
    tools.ui.run.disabled = busy || errs.length > 0;
  }

  async function previewTool(id) {
    if (!tools.ui || tools.ui.id !== id) return;
    try {
      const res = await api(BASE + '/api/tools/' + encodeURIComponent(id) + '/preview',
        jsonPost({ values: toolValues(id) }));
      if (tools.ui && tools.ui.id === id) renderToolChecks(res);
    } catch (_) { /* the panel may have changed under us */ }
  }

  function renderToolJobState(job) {
    if (!tools.ui || tools.ui.kind !== 'job' || !job) return;
    const mine = job.name === tools.ui.id;
    const busy = job.state === 'running' || job.state === 'queued';
    const run = tools.ui.run;
    if (mine && busy) {
      run.dataset.mode = 'stop';
      run.textContent = 'Stop';
      run.disabled = false;
      run.classList.remove('tbtn-go');
      tools.ui.line.textContent = job.state;
    } else {
      run.dataset.mode = '';
      run.textContent = 'Run';
      run.classList.add('tbtn-go');
      run.disabled = !!tools.active;
      if (mine) {
        tools.ui.line.textContent = job.state
          + (job.exit_code != null ? ', exit ' + job.exit_code : '');
      } else if (tools.active) {
        tools.ui.line.textContent = tools.active.mode + ' is running.';
      } else {
        tools.ui.line.textContent = 'Idle.';
      }
    }
  }

  function pushToolLine(line) {
    tools.logLines.push(line);
    while (tools.logLines.length > TOOL_LOG_CAP) tools.logLines.shift();
    if (!tools.ui || tools.ui.kind !== 'job' || tools.ui.id !== tools.logId) return;
    const box = tools.ui.log;
    box.append(document.createTextNode(line + '\n'));
    while (box.childNodes.length > TOOL_LOG_CAP) box.removeChild(box.firstChild);
    box.hidden = false;
    if (tools.logStick) box.scrollTop = box.scrollHeight;
    tools.ui.logNote.textContent = box.childNodes.length + ' lines'
      + (tools.logStick ? '.' : ', scrolling paused.');
  }

  function toolEvent(ev) {
    if (ev.type === 'log') {
      if (ev.name) tools.logId = ev.name;
      pushToolLine(ev.line);
      return;
    }
    if (ev.type === 'state') {
      const job = ev.job || null;
      if (!job) return;
      const busy = job.state === 'running' || job.state === 'queued';
      tools.active = busy ? job : null;
      if (job.state === 'running' && tools.logId !== job.name) {
        tools.logId = job.name;
        tools.logLines = [];
      }
      renderToolJobState(job);
      if (!busy && tools.ui && tools.ui.kind === 'job') previewTool(tools.ui.id);
    }
  }

  // ----- dataset check

  function renderDatasetTool(box, spec) {
    const act = el('div', 'tool-act');
    const go = el('button', 'tbtn tbtn-go', 'Run the check');
    go.type = 'button';
    const line = el('p', 'quiet',
      'Reads the folder in the form, or the one chosen above.');
    act.append(go, line);
    box.append(act);

    const out = el('div', 'tool-out');
    box.append(out);

    tools.ui = { kind: 'dataset_check', id: spec.id, line, out };

    go.addEventListener('click', async () => {
      const v = toolValues(spec.id);
      // Every empty field falls back to the training form, and the whole
      // thing goes through the same resolver and stats the preview uses.
      const merged = Object.assign({}, state.values);
      for (const [k, val] of Object.entries(v)) {
        if (val !== null && val !== undefined && String(val).trim() !== '') {
          merged[k] = val;
        }
      }
      if (!String(merged.train_dir || '').trim()) {
        line.textContent = 'The form has no train folder, so choose one above.';
        out.textContent = '';
        return;
      }
      line.textContent = 'Reading image headers.';
      out.textContent = '';
      try {
        const res = await api(BASE + '/api/tools/dataset_check',
          jsonPost({ values: merged }));
        if (res.errors && res.errors.length) {
          line.textContent = humanMessage(res.errors[0]).text;
          return;
        }
        const n = (res.rows || []).length;
        line.textContent = 'Read ' + n + (n === 1 ? ' folder.' : ' folders.');
        renderDatasetResult(out, res);
      } catch (err) {
        line.textContent = err.message;
      }
    });
  }

  function renderDatasetResult(out, res) {
    out.textContent = '';

    const tableBlock = toolBlock('Folders');
    const wrap = el('div', 'dsview-table');
    wrap.append(datasetTable(res));
    tableBlock.append(wrap);
    tableBlock.append(el('p', 'dsview-steps', stepsLine(res)));
    const cap = captionLine(res);
    if (cap) tableBlock.append(el('p', 'dsview-note', cap));
    for (const n of res.notes || []) {
      tableBlock.append(el('p', 'dsview-note', n));
    }
    out.append(tableBlock);

    const bBlock = toolBlock('Aspect buckets');
    const buckets = res.buckets || [];
    if (!buckets.length) {
      bBlock.append(el('p', 'quiet', 'No readable images, so there are no buckets.'));
    } else {
      const table = el('table', 'dstable');
      const capEl = el('caption', 'dstable-cap',
        'The bucket sizes sd-scripts would pick at '
        + res.resolution[0] + ' x ' + res.resolution[1] + '.');
      const head = el('thead');
      const hr = el('tr');
      for (const [label, cls] of [['Bucket', 'ds-name'], ['Images', 'ds-n']]) {
        const th = el('th', cls, label);
        th.scope = 'col';
        hr.append(th);
      }
      head.append(hr);
      const body = el('tbody');
      for (const b of buckets) {
        const tr = el('tr');
        dsCell(tr, b.w + ' x ' + b.h, 'ds-name');
        dsCell(tr, String(b.count), 'ds-n');
        body.append(tr);
      }
      table.append(capEl, head, body);
      const bwrap = el('div', 'dsview-table');
      bwrap.append(table);
      bBlock.append(bwrap);
      bBlock.append(el('p', 'dsview-note',
        buckets.length + (buckets.length === 1 ? ' bucket' : ' buckets')
        + ', counted with repeats applied.'));
    }
    out.append(bBlock);
  }

  // ----- LoRA inspect

  function renderInspectTool(box, spec) {
    const act = el('div', 'tool-act');
    const go = el('button', 'tbtn tbtn-go', 'Read the file');
    go.type = 'button';
    const line = el('p', 'quiet', 'Reads the safetensors header only.');
    act.append(go, line);
    box.append(act);

    const out = el('div', 'tool-out');
    box.append(out);
    tools.ui = { kind: 'lora_inspect', id: spec.id, line, out };

    go.addEventListener('click', async () => {
      const v = toolValues(spec.id);
      if (!v.model) { line.textContent = 'Choose a LoRA file.'; return; }
      line.textContent = 'Reading.';
      out.textContent = '';
      try {
        const res = await api(BASE + '/api/tools/lora_inspect', jsonPost({ model: v.model }));
        line.textContent = 'Read ' + fmtBytes(res.size) + '.';
        renderInspectResult(out, res);
      } catch (err) {
        line.textContent = err.message;
      }
    });
  }

  function renderInspectResult(out, res) {
    out.textContent = '';
    const dl = el('dl', 'tool-kv');
    const add = (k, v) => {
      dl.append(el('dt', null, k), el('dd', null, v == null || v === '' ? 'not recorded' : String(v)));
    };
    add('file', res.file);
    add('rank from metadata', res.dim);
    add('rank from weights', res.ranks.map((r) => r.rank + ' (' + r.tensors + ')').join(', '));
    add('alpha', res.alpha);
    add('modules', res.modules);
    add('tensors', res.tensors);
    add('precision', res.dtypes.map((d) => d.dtype + ' (' + d.tensors + ')').join(', '));
    add('network module', res.network_module);
    add('base model', res.base_model);
    out.append(dl);

    const keys = Object.keys(res.training || {}).sort();
    const d = toolDisc(keys.length
      ? 'Training metadata, ' + keys.length + ' entries'
      : 'Training metadata');
    if (!keys.length) {
      d.body.append(el('p', 'quiet', 'This file carries no sd-scripts metadata.'));
    } else {
      const dl2 = el('dl', 'tool-kv');
      for (const k of keys) {
        let v = res.training[k];
        if (typeof v !== 'string') v = JSON.stringify(v);
        if (v.length > 400) v = v.slice(0, 400) + ' ...';
        dl2.append(el('dt', null, k.replace(/^ss_/, '')), el('dd', null, v));
      }
      d.body.append(dl2);
    }
    out.append(d.node);
  }

  // ----- tensorboard

  function renderTbTool(box, spec) {
    const act = el('div', 'tool-act');
    const go = el('button', 'tbtn tbtn-go', 'Start');
    go.type = 'button';
    const line = el('p', 'quiet', 'Reading the state.');
    act.append(go, line);
    box.append(act);

    const linkWrap = el('p', 'tool-note');
    const link = el('a', 'tool-link', '');
    link.target = '_blank';
    link.rel = 'noreferrer';
    link.hidden = true;
    linkWrap.append(link);
    box.append(linkWrap);

    tools.ui = { kind: 'tensorboard', id: spec.id, line, go, link };

    const paint = (st) => {
      if (st.installed === false) {
        line.textContent = 'tensorboard is not in the venv. It is listed in the '
          + 'install requirements, so the next install.bat run adds it.';
        go.disabled = true;
        link.hidden = true;
        return;
      }
      go.disabled = false;
      go.textContent = st.running ? 'Stop' : 'Start';
      go.classList.toggle('tbtn-go', !st.running);
      line.textContent = st.running ? 'Serving ' + st.logdir : 'Not running.';
      if (st.running && st.url) {
        link.href = st.url;
        link.textContent = st.url;
        link.hidden = false;
      } else {
        link.hidden = true;
        link.removeAttribute('href');
      }
    };

    const refresh = async () => {
      try { paint(await api(BASE + '/api/tools/tensorboard')); }
      catch (err) { line.textContent = err.message; }
    };

    go.addEventListener('click', async () => {
      const running = go.textContent === 'Stop';
      go.disabled = true;
      try {
        if (running) {
          paint(Object.assign(await api(BASE + '/api/tools/tensorboard/stop', { method: 'POST' }),
            { installed: true }));
        } else {
          const v = toolValues(spec.id);
          paint(Object.assign(
            await api(BASE + '/api/tools/tensorboard/start', jsonPost({ logdir: v.logdir })),
            { installed: true }));
        }
      } catch (err) {
        line.textContent = err.message;
      }
      go.disabled = false;
      refresh();
    });

    refresh();
  }

  const TABBABLE = 'button:not([disabled]), input:not([disabled]), select:not([disabled]),'
    + ' textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';

  // Without this, Tab walks straight out of the open drawer and into the form
  // behind it, where the focus ring is not even on screen.
  function trapTab(e, root) {
    if (e.key !== 'Tab' || root.hidden) return;
    // The path picker and the lightbox sit above the drawer and own Tab then.
    if (!$('browse').hidden) return;
    if (!$('lightbox').hidden && root !== $('lightbox')) return;
    if (!$('epochViewer').hidden && root !== $('epochViewer')) return;
    const items = Array.from(root.querySelectorAll(TABBABLE))
      .filter((n) => n.offsetWidth || n.offsetHeight || n === document.activeElement);
    if (!items.length) return;
    const first = items[0];
    const last = items[items.length - 1];
    if (!root.contains(document.activeElement)) {
      e.preventDefault();
      (e.shiftKey ? last : first).focus();
    } else if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }

  function closeTools() {
    $('toolsDrawer').hidden = true;
    $('toolsOpen').focus();
  }

  function wireTools() {
    $('toolsOpen').addEventListener('click', () => {
      $('toolsDrawer').hidden = false;
      loadTools().then(() => {
        if (!tools.current) {
          const d = $('toolPanel');
          d.textContent = '';
          d.append(el('p', 'quiet', 'Pick a tool on the left.'));
        }
        const first = $('toolList').querySelector('.toolrow') || $('toolsClose');
        first.focus();
      });
    });
    $('toolsClose').addEventListener('click', closeTools);
    $('toolsDrawer').addEventListener('click', (e) => {
      if (e.target === $('toolsDrawer')) closeTools();
    });
    // Capture phase, so it also catches a Tab pressed while focus has somehow
    // landed outside the open drawer.
    document.addEventListener('keydown', (e) => trapTab(e, $('toolsDrawer')), true);
  }

  // ------------------------------------------------------------- gpu

  async function pollGpu() {
    try {
      const res = await api(BASE + '/api/gpu');
      const g = (res.gpus || [])[0];
      if (!g) {
        $('gpu').querySelector('.gpu-name').textContent = 'No GPU reported';
        $('gpu').querySelector('.gpu-vram').textContent = res.error ? 'nvidia-smi unavailable' : '';
        return;
      }
      $('gpu').querySelector('.gpu-name').textContent = g.name;
      const used = g.vram_used_mb != null ? (g.vram_used_mb / 1024).toFixed(1) : '?';
      const total = g.vram_total_mb != null ? (g.vram_total_mb / 1024).toFixed(1) : '?';
      $('gpu').querySelector('.gpu-vram').textContent =
        used + ' / ' + total + ' GB' + (g.util_pct != null ? '  ' + g.util_pct + '%' : '');
    } catch (_) {
      $('gpu').querySelector('.gpu-name').textContent = 'GPU unknown';
      $('gpu').querySelector('.gpu-vram').textContent = '';
    }
  }

  // ------------------------------------------------------------- keyboard

  function wireKeys() {
    document.addEventListener('keydown', (e) => {
      const tag = (e.target.tagName || '').toLowerCase();
      const typing = tag === 'input' || tag === 'textarea' || tag === 'select';
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        $('search').focus();
        $('search').select();
        return;
      }
      if (e.key === '/' && !typing) {
        e.preventDefault();
        $('search').focus();
        return;
      }
      if (!$('lightbox').hidden && lb) {
        const step = { ArrowLeft: [-1, true], ArrowRight: [1, true], ArrowUp: [-1, false], ArrowDown: [1, false] }[e.key];
        if (step) {
          e.preventDefault();
          lbMove(step[0], lb.byEpoch ? step[1] : true);
          return;
        }
      }
      if (e.key === 'Escape') {
        if (!$('lightbox').hidden) { closeLightbox(); return; }
        if (!$('epochViewer').hidden) { closeEpochViewer(); return; }
        if (!$('browse').hidden) { $('browse').hidden = true; return; }
        if (!$('toolsDrawer').hidden) { closeTools(); return; }
        if (!$('runsDrawer').hidden) { closeRuns(); return; }
        if (!$('presetPop').hidden) { $('presetPop').hidden = true; }
      }
    });
  }

  // ------------------------------------------------------------- boot

  async function boot() {
    wireSearch();
    wirePresets();
    wireRunConfig();
    wireRun();
    wireRuns();
    wireTools();
    wireBrowse();
    wireLog();
    wireKeys();
    wireEpochViewer();

    setDial(0, 'idle');
    renderMets();
    renderChecks();

    try { state.machineTrainDir = (await api(BASE + '/api/settings')).train_dir || ''; } catch (_) {}
    const stored = readLocalMode();
    const mode = stored || 'sdxl_lora';
    try {
      await setMode(mode);
    } catch (_) {
      await setMode('sdxl_lora');
    }

    openStream();
    pollJob();
    pollGpu();
    let tick = 0;
    setInterval(() => {
      // Nothing is on screen while the tab is hidden, and every GPU reading
      // costs an nvidia-smi process, so the polling stops until it is back.
      // Inside Lunar a switch to another tab hides the frame, not the document.
      if (document.hidden || !window.innerWidth) return;
      tick += 1;
      const running = state.jobState === 'running';
      if (running || tick % 3 === 0) pollGpu();
      if (running) { loadSamples(state.runName); loadEpochs(state.runName); }
    }, 6000);
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) pollGpu();
    });

    window.addEventListener('resize', () => {
      measureSticky();
      renderModeControls();
      state.lossDirty = true;
      scheduleCurve();
    });
    // The top bar changes height on its own: the wordmark's webfont swaps in,
    // and at narrow widths the right-hand controls wrap to a second line. A
    // one-off measurement goes stale and the strip detaches from the bar.
    if (window.ResizeObserver) {
      const ro = new ResizeObserver(() => measureSticky());
      ro.observe($('topbar'));
      ro.observe($('strip'));
    }
    measureSticky();
    drawEpochCurve();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
