# LunarTrain

> This copy is part of Lunar Master UI. It opens on the **Train** tab, and
> `Install-Update.bat` in the folder above installs it. `run.bat` still starts it on
> its own, but then it does not share VRAM with generation.

A local web UI for [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts),
aimed at single NVIDIA cards with 24-32 GB of VRAM. No Gradio: a plain FastAPI
server on `127.0.0.1:7870` and static files.

Six training modes, `{sdxl, sdxl_vpred, anima} x {lora, finetune}`:

| Mode | Script | Network |
| --- | --- | --- |
| `sdxl_lora` | `sdxl_train_network.py` | `networks.lora` |
| `sdxl_finetune` | `sdxl_train.py` | - |
| `sdxl_vpred_lora` | `sdxl_train_network.py` | `networks.lora` |
| `sdxl_vpred_finetune` | `sdxl_train.py` | - |
| `anima_lora` | `anima_train_network.py` | `networks.lora_anima` |
| `anima_finetune` | `anima_train.py` | - |

The `sdxl_vpred_*` modes are the SDXL scripts with `v_parameterization` and
`zero_terminal_snr` defaulted on. Only plain LoRA is supported: no LoHa,
LoKr, DyLoRA, OFT or LoRA-FA.

## Install

Requires Git for Windows and an NVIDIA driver. Everything else is downloaded
into this folder.

```
install.bat
```

`install.bat` is also the updater: re-run it any time. In a Git checkout, it
first runs `git pull --ff-only` for LunarTrain, then runs the updated installer
to refresh dependencies. A failed pull stops the update; it never discards local
changes or creates a merge commit. ZIP installs skip the application pull.
It fetches `uv` into
`bin\`, creates `venv\` on Python 3.11 (rebuilding a venv left on an older
Python), clones or fast-forwards `sd-scripts\`, installs torch 2.14.1 +
torchvision 0.29.1 (CUDA 13.0; needs NVIDIA driver 580 or later), then sd-scripts' and
LunarTrain's requirements, and finishes by printing the torch version and
`torch.cuda.is_available()`. Any failing step aborts with a non-zero exit code.

Nothing is written outside this folder: caches live in `cache\` (`uv`, `pip`,
`HF_HOME`, `TORCH_HOME`) and the Python environment in `venv\`.

## Run

```
run.bat
```

Starts at <http://127.0.0.1:7870>. If that port is occupied, it tries 7871,
7872, and so on, prints the chosen URL, and opens it once the server is ready.
Use `run.bat --port 8000` to choose a different starting port. The chosen socket
stays reserved during startup. The server binds loopback only and rejects
requests with a non-loopback `Host` header or the wrong port.

## Folder layout

```
install.bat          install + update, idempotent
run.bat              start the server
app/
  schema/            declarative option registry
    common.py        options shared by every family
    sdxl.py          SDXL / SDXL v-pred options + MODES
    anima.py         Anima options + MODES
    __init__.py      MODES, schema_for(mode)
  dataset.py         one dataset folder -> subsets, counts and image sizes
  builder.py         values -> config.toml / dataset.toml / command
  runner.py          one active job + FIFO queue, log and progress streaming
  presets.py         preset load/save/delete and schema validation
  runs.py            training records under <train folder>/_runs/
  runconfig.py       portable run TOMLs, separate from presets
  settings.py        remembered train folder for this machine
  tools.py           the Tools panel: command builders, dataset check,
                     LoRA metadata, TensorBoard
  server.py          FastAPI app and JSON API
web/                 static frontend (index.html, style.css, app.js, fonts/)
presets/base/        26 shipped presets: 6 modes x 24GB / 32GB, plus two
                     translated kohya_ss configs and 12 goal-based presets
presets/user/        your saved presets
runs/<name>/         legacy training records (still readable)
sd-scripts/          the upstream checkout (managed by install.bat)
bin/  cache/  venv/  tooling and caches, all local
tests/               pytest suite
```

See the [preset guide](presets/GUIDE.md) for the Character / Subject, Style
and Broad Dataset settings, dataset assumptions and checkpoint comparisons.

## How a run is assembled

`app/builder.py` writes `config.toml` (training arguments) and `dataset.toml`
(`[general]`, `[[datasets]]`, `[[datasets.subsets]]`) into the run folder and
launches:

```
venv\Scripts\python -m accelerate.commands.launch --num_cpu_threads_per_process 1 ^
    sd-scripts\<script>.py --config_file <run>\config.toml --dataset_config <run>\dataset.toml
```

Training arguments go through `--config_file` rather than the command line.
sd-scripts loads that TOML into an `argparse.Namespace` and then re-parses the
real command line on top of it, so anything passed on the command line still
wins, which is why the free-text `extra_args` option is appended there.

`output_dir` is the train folder. `logging_dir` is
`<train folder>/_runs/<name>/tensorboard/`.
`wandb_api_key` is never written to a preset, a config file or `run.json`; it
is passed to the training process through the environment.

## One train folder

Set **Train folder** to the folder that holds your numbered image folders. All training artifacts live together:

```
my_training/
  1_character/                images and captions, one repeat per epoch
  3_style/                    images and captions, three repeats per epoch
  character.run.toml          automatically saved on Start
  character-000001.safetensors
  character.safetensors
  sample/                     generated sample images
  _runs/<name>/               config.toml, dataset.toml, run.json, train.log,
                             metrics.jsonl, checkpoints.jsonl, tensorboard/
```

Only direct subfolders named `<positive repeat count>_<name>` containing images
are datasets. Loose images, unnamed folders, empty folders, and output folders
are ignored. Leave **Repeats** blank to use each folder's prefix, or set it to
override all dataset repeats. No dataset folders is an error. The installer,
Python environment, and sd-scripts checkout remain in the application folder.

Every other dataset option the form shows (caption extension, shuffle caption,
keep tokens, caption dropout, flip, and so on) is set once and applied to every
resolved subset. An optional **Regularisation folder** is resolved the same
as loose images or image subfolders, with `is_reg = true`.

Under the folder field, the Dataset section shows a text-only preview: one row
per resolved subset plus a total, with repeats, image count, caption-file count
and the largest, smallest and average resolution, then the steps per epoch and
the total steps. It reads image headers only, caches each folder on its path,
mtime and entry count, and never shows an image, a caption or a tag.

Presets and run snapshots written when the dataset was a list of subsets still
load: a counted dataset folder becomes its parent train folder; several subsets
use their common parent when they share one. The UI reports migration notes.

**Import run** and **Export run** read and write `.run.toml` files separately
from presets. A run config includes the model family, training options, and
train folder. Start automatically writes `<model name>.run.toml` beside the
dataset folders; exporting over a file from another application is refused.
Secrets are excluded from both run configs and presets.

The inline **Loss / epoch** graph updates when an epoch ends and shows checkpoint
markers. The list below it shows each checkpoint's epoch, step, and selectable
full path. Saved runs show the same plot and paths, including unavailable files.
TensorBoard's blank log folder defaults to the selected train folder's `_runs`.

## Tools

The **Tools** button in the top bar opens an in-page drawer with one tool
visible at a time. Every path field uses the same Browse picker as the form,
and every endpoint keeps the server's loopback-only rule.

| Tool | What it does |
| --- | --- |
| Dataset check | The same folder resolver, table and numbers as the Dataset preview, plus the aspect bucket histogram. Text only. An empty field falls back to the training form. |
| Extract LoRA | `networks/extract_lora_from_models.py --sdxl`: a LoRA from the difference between two checkpoints. |
| Merge LoRA | `networks/sdxl_merge_lora.py`: merge LoRAs (one strength each) into one LoRA, or bake them into a checkpoint. Each row takes a pasted path (with or without quotes) or a Browse pick; pasting several paths, or **Add several files**, adds a row for each. With **V-pred checkpoint** on, it runs through `app/vpred_merge.py`, which keeps the `v_pred` / `ztsnr` markers ComfyUI and Forge read and writes `prediction_type: v`; the plain script drops both. |
| Resize LoRA | `networks/resize_lora.py`: rebuild a LoRA at a smaller rank. |
| Inspect LoRA | Reads the safetensors header only. Rank, alpha, module and tensor counts, precision, base model and the full `ss_` training metadata. |
| Anima LoRA to ComfyUI | `networks/convert_anima_lora_to_comfy.py`, either direction. |
| TensorBoard | Starts `python -m tensorboard.main` on `127.0.0.1:6006` and shows the link. Stopped by the button and on server shutdown. |

The subprocess tools go through the same runner and event stream as training,
so a tool and a training run never execute at once: whichever is second waits
in the queue. Their output streams live into the tool's own panel, and Stop
only ever stops a tool.

No tool here reads or writes a caption, and none of them produces an image.
Everything they generate stays inside the folder: tool logs go to
`cache\tools\<id>\`.

`tensorboard` is listed in `app/requirements.txt`, which `install.bat`
installs in step 6. If it is missing the tool says so and stays disabled
rather than installing anything behind your back.

## API

`GET /api/modes`, `GET /api/schema/{mode}`, `GET /api/version`, `GET /api/gpu`,
`GET /api/fs?path=`, presets CRUD under `/api/presets`,
`POST /api/dataset` (the Dataset preview's numbers), `POST /api/preview`
(command + warnings, runs nothing), `POST /api/train`, `POST /api/stop`,
`GET /api/job`, `GET /api/events` (SSE: log lines, progress, state),
`GET /api/runs`, `GET /api/runs/{name}`, `/metrics`, `/epochs`, `/samples`,
`DELETE /api/runs/{name}`.
`GET/POST /api/settings`, `POST /api/runconfig/import`, and
`POST /api/runconfig/export` manage the train folder and portable run configs.

Tools: `GET /api/tools` (specs plus which optional packages are present),
`POST /api/tools/{id}/preview`, `POST /api/tools/{id}/run`,
`POST /api/tools/stop` (refuses to touch a training run),
`POST /api/tools/dataset_check`, `POST /api/tools/lora_inspect`,
`GET /api/tools/tensorboard` and its `/start` and `/stop`.

## Tests

```
venv\Scripts\python -m pytest tests -q
```

`tests/test_schema_help.py` checks every `(flag, mode)` pair in the schema
against the real `--help` output of that mode's script, and
`tests/test_parse_accepts.py` builds each base preset's command and feeds it to
the script's own argument parser (stopping before training).
`tests/test_tools_parse.py` does the same for each Tools command.
`tests/test_tools.py` covers command building and the dataset check, and
`tests/test_dataset.py` covers every folder resolution rule and every count,
neither needing sd-scripts. The parser tests skip automatically when
`sd-scripts\` or `venv\` is missing.

## Adding a model family

1. Write `app/schema/<family>.py` exposing `options()` (a list of
   `app.schema.common.Option`) and `MODES` (one entry per mode, with `script`
   and `network_module`).
2. Add the family's mode ids to the mode-set constants in
   `app/schema/common.py` and add the module to `_FAMILIES` in
   `app/schema/__init__.py`.
3. Drop base presets into `presets/base/`.

`builder.py`, `runner.py`, `presets.py`, `runs.py` and `server.py` are
family-agnostic and need no changes. `schema_for(mode)` picks up the new
options automatically, and the two verification tests will immediately tell
you whether the new flags are real.
