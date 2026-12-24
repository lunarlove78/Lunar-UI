# Lunar Master UI

Lunar WebUI and LunarTrain in one window: generate, tag and train from the same
page, on one graphics card.

A non-Gradio image diffusion WebUI. SDXL, NoobAI, Illustrious, Pony and
v-prediction models, tuned for RTX 3090 through 5090.

## Run it

Windows needs two files, and [Git for Windows](https://git-scm.com/download/win):

- **`Install-Update.bat`** installs everything, then starts Lunar. Run it again
  any time to update everything.
- **`RunLunarMaster.bat`** starts Lunar.

The first install downloads `uv`, a private Python and PyTorch (about 3 GB), once
for generating and once more for training, so give it a while. After that Lunar
starts in seconds, and your browser opens on its own when the server is ready.

An update pulls the latest version with git. Your models, outputs,
`config/user.yaml` and saved training presets are left alone. If you have edited
Lunar's own files it stops and changes nothing.

The torch, torchvision and torchaudio wheels come from PyTorch's **CUDA 13.0**
index, which is what Blackwell cards (sm_120, RTX 50-series) need and what the
vendored engine's fused kernels expect. Nothing else is pinned to a CUDA
version; your driver does the rest.

**Linux / macOS:** `./lunar.sh`

Nothing is installed outside this folder. No system Python is touched, no
`AppData`, no `~/.cache`. Delete the folder and Lunar is gone.

## Training

The **Train** tab is the whole of LunarTrain: every mode, preset, tool and saved
run, described in [trainer/README.md](trainer/README.md). It runs in the same
server at `/train`, but training itself uses its own Python environment in
`trainer/venv`, because sd-scripts and the generation engine need different
package versions. `Install-Update.bat` installs it and keeps sd-scripts up to date.
Training is Windows only, and only works in a browser on the same PC.

You can generate and tag while a run is going. Training has first claim on the
VRAM:

- Starting a run unloads idle generation and tagger models first.
- A job started during a run leaves extra VRAM free, and is not started at all
  when there is next to none left.
- If the card fills up, idle models are unloaded. A job that is running gets a
  warning, then is stopped (with anything queued behind it) if the card stays
  full.

The limits are under **Settings > Training**. Set "When training needs VRAM" to
`warn` to be told about these without Lunar acting on them.

**Unload models** frees one side at a time: the generation models on the
generation tabs, the tagger models on the Tagger tab. On the Train tab it stops
the active run after asking, because training only holds VRAM while it runs.

Restarting Lunar is refused while a run is going. Closing Lunar stops the run.

## Flags

Pass them to `RunLunarMaster.bat` or `lunar.sh`:

| Flag | Effect |
| --- | --- |
| `--port 7861` | bind a different port |
| `--host 192.168.1.5` | bind a specific address |
| `--listen` | bind `0.0.0.0` so other machines on your LAN can connect |
| `--auth user:password` | require HTTP basic auth on every route |
| `--no-browser` | do not open a browser |
| `--log-level DEBUG` | more detail in the console and log file |

Persistent settings live in `config/user.yaml` and override
`config/defaults.yaml`. Edit them in the UI, not by hand.

### A word about `--listen`

On the default `127.0.0.1` bind there is no authentication and none is needed.
`--listen` changes that: anything that can reach the port can load model files,
generate images, change your settings and read everything under `outputs/`.
Lunar will still start without `--auth`, but it prints a loud warning and
suggests a password. With `--auth user:password` every route is behind HTTP
basic auth -- the REST API, the WebSocket, the UI and the generated images.

It is basic auth over plain HTTP, so on an untrusted network put it behind a
reverse proxy with TLS rather than relying on this alone.

## Where things go

```
models/checkpoints    put your .safetensors here
models/lora           LoRAs
models/vae            standalone VAEs
models/embeddings     textual inversions
models/upscale        ESRGAN / spandrel upscalers
models/taesd          tiny autoencoders for live previews
outputs/              generated images
vendor/comfyui        the pinned, headless ComfyUI engine (see vendor/VENDOR.md)
plugins/              drop-in extensions (see plugins/README.md)
trainer/              LunarTrain: its app, presets, environment and sd-scripts
config/               defaults.yaml (ours) and user.yaml (yours)
logs/lunar.log        rotating log
.runtime/  .venv/     uv, the private Python and the environment
cache/  tmp/          every cache any dependency wants, redirected in here
```

Every model folder is scanned **recursively**, so `models/checkpoints/anime/x.safetensors`
shows up as `anime/x.safetensors` and you can organise them however you like.
`.safetensors`, `.ckpt`, `.pt`, `.pth` and `.sft` are all recognised. Drop a new
file in and hit refresh; no restart.

Images land in `outputs/YYMMDD/t2i-YYMMDD-seed.png` -- one folder per day and
nothing below it, a prefix per tab (`t2i`, `i2i`, `inpa`, `ext`, `t2i-grid`),
and the last five digits of the seed at the end -- with A1111
infotext in the PNG's `parameters` chunk -- so they paste straight into
A1111 / Forge / civitai, and Lunar can read theirs back.

## Models and samplers

The engine is a pinned, headless copy of ComfyUI's `comfy/` package under
`vendor/`, wrapped by `lunar/engine/`. That means the **sampler and scheduler
lists are ComfyUI's**, updated by bumping one pin -- but they are shown under
the names A1111 users know (`DPM++ 2M`, `Euler a`, `Karras`, `SGM Uniform`),
and that is what goes into infotext. Names from either world are accepted when
parsing, including the pre-1.7 `DPM++ 2M Karras` style.

`Align Your Steps` is added on top of ComfyUI's schedulers, using NVIDIA's
published SDXL noise levels. A plugin can register more.

SDXL is detected automatically, including v-prediction (`v_pred`) and
zero-terminal-SNR (`ztsnr`) checkpoints. If a v-pred model shipped without
those marker keys, override it with `engine.prediction` / `engine.ztsnr` in
`config/user.yaml`.

### Live previews

`ui.live_preview: taesd` downloads a ~5 MB decoder from
[madebyollin/taesd](https://github.com/madebyollin/taesd) into `models/taesd`
the first time it is needed, and logs that it did. Set
`ui.taesd_autodownload: false` to stay fully offline; previews then fall back
to a cheap latent-to-RGB approximation, which is also what happens if the
download fails.

### Keeping VRAM for everything else

By default Lunar keeps models resident on the GPU and lets the allocator hold
whatever is free — fastest, and fine on a dedicated machine. If you use the
same PC for anything else while generating, cap it:

```yaml
# config/user.yaml
performance:
  max_vram_gb: 20        # 0 = no cap (the default)
  vram_warn_percent: 90  # 0 = never warn
  reserve_vram_gb: 1.5   # left free for the desktop
```

The cap is a hard ceiling on the worker process, applied before any model
loads. Past it a job reports an out-of-memory error — which Lunar recovers
from by unloading and returning to idle — instead of pushing your desktop,
browser and games out of VRAM. `reserve_vram_gb` is the same idea from the
other side: it is what the engine is told to leave alone when it plans a
load. Setting `max_vram_gb` raises the reserve automatically, because the
cap itself is invisible to the engine's own planning.

Independently of the cap, Lunar warns once per job (in the log and in the UI)
when VRAM crosses `vram_warn_percent`, and warns before starting a job whose
estimated size will not fit. That warning never blocks the job.

A 1024×1024 SDXL job needs roughly 18 GB with everything resident.

### On Windows: turn off the sysmem fallback

Since driver 536.40, NVIDIA's Windows driver silently spills an allocation
that does not fit in VRAM into system RAM over PCIe instead of failing. For a
game that is a blessing. For a diffusion VAE decode it is the worst possible
outcome: no out-of-memory error is ever raised, so neither Lunar's recovery
nor the engine's tiled-decode retry can fire, and a large hires job simply
appears to hang at 100% VRAM for minutes.

Lunar works around it by deciding tiled-vs-whole *before* each VAE pass
(`performance.tiled_vae_threshold_px`, default 1536×1536) rather than waiting
for a failure. Even so, it is worth turning the fallback off:

> **NVIDIA Control Panel → Manage 3D settings → Program Settings**, add the
> Python executable Lunar runs (`.venv\Scripts\python.exe`), and set
> **CUDA - Sysmem Fallback Policy** to **Prefer No Sysmem Fallback**.

With that set, a job that genuinely does not fit raises a real out-of-memory
error, which Lunar reports and recovers from in a second or two.

### Optional: SageAttention

Lunar uses PyTorch SDPA by default and does **not** install SageAttention --
it is not on PyPI as a normal wheel and its build is card-specific. If you
install it yourself into `.venv`, Lunar finds it and uses it automatically
(`performance.attention: auto`), or force it with `performance.attention: sage`.
Set `sdpa` to pin the default.

```
.runtime\uv\uv.exe pip install <your sageattention wheel>
```

If it is not importable, `sage` logs a warning and falls back to SDPA.

## How it is put together

Two processes. The server (FastAPI + uvicorn) serves the UI, the REST API and a
WebSocket for progress, and never imports torch. A separate worker process does
all GPU work. **Stop & Unload All** soft-interrupts the worker, asks it to
unload, and if it does not answer within three seconds kills the process and
respawns it, so the driver frees the VRAM no matter what state torch was in. The
UI never hangs.

There is no extensions tab and no installer. Extensions are folders in
`plugins/`.

## Rebuilding the UI (developers only)

Running Lunar never needs Node: the built UI is committed in `web/dist` and the
server serves it from there. You only need this if you change anything in
`web/src`:

```bash
cd web
npm ci
node node_modules/esbuild/install.js   # npm 11 blocks esbuild's postinstall
npm run build
```

## Status

Phase 2: the engine works. txt2img with the full A1111 prompt syntax
(`(word:1.3)`, `[a:b:0.5]`, `[a|b]`, `BREAK`, `<lora:name:0.8>`), hires fix,
variation seeds, CFG rescale, LoRAs, embeddings and live
previews -- all reachable over the REST API.

The page is still the placeholder console, now with a small txt2img form
bolted on so the engine can be driven without curl. The real Preact UI arrives
in phase 3.

Measured on an RTX 5090: about **10 it/s** for SDXL 1024×1024, batch 1, Euler,
20 steps, fp16, SDPA — roughly 2 seconds per image.

## License

GPL-3.0-or-later. See `LICENSE`.
