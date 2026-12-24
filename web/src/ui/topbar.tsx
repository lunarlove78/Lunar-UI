import { api } from "../lib/api";
import { gb } from "../lib/format";
import {
  checkpointLoading,
  checkpointOptions,
  currentModel,
  fields,
  loadModels,
  modelArch,
  modelsLoading,
  pickCheckpoint,
  reportError,
  setField,
  system,
  textEncoderOptions,
  vaeOptions,
  connected,
} from "../lib/store";
import { IconButton, Select, useWheelStep } from "./controls";
import { Mark, Refresh } from "./icons";
import { ModelPicker } from "./modelpicker";

function Vram() {
  const state = system.value;
  const gpu = state?.gpu;
  if (!gpu?.available) {
    return (
      <div class="vram">
        <div class="row">
          <span>VRAM</span>
          <span class="mono">no CUDA device</span>
        </div>
        <div class="track" />
      </div>
    );
  }

  const total = gpu.vram_total ?? 0;
  const used = gpu.vram_used ?? 0;
  const percent = total ? (100 * used) / total : 0;
  const warnAt = gpu.warn_percent ?? 90;

  let level: "ok" | "warn" | "alert" = "ok";
  if (state?.vram_warning) level = "alert";
  else if (percent >= warnAt) level = "warn";

  const cap = gpu.vram_cap && total && gpu.vram_cap < total ? (100 * gpu.vram_cap) / total : null;

  return (
    <div class="vram" data-level={level} title={gpu.name ?? "GPU"}>
      <div class="row">
        <span>VRAM</span>
        <span class="mono">
          {gb(used)} / {gb(total)} GB
        </span>
      </div>
      <div class="track">
        <div class="fill" style={{ width: `${Math.min(100, percent)}%` }} />
        {cap !== null ? (
          <div class="cap" style={{ left: `${cap}%` }} title={`cap ${gb(gpu.vram_cap)} GB`} />
        ) : null}
      </div>
    </div>
  );
}

function Arch() {
  const current = currentModel.value;
  if (checkpointLoading.value) {
    return <div class="arch">loading&hellip;</div>;
  }
  if (!current?.arch) {
    return <div class="arch">{current?.name ? current.name : "no checkpoint loaded"}</div>;
  }
  const arch = current.arch;
  const bits = [arch.label || arch.name];
  if (arch.prediction) bits.push(arch.prediction === "v_pred" ? "v-pred" : arch.prediction);
  if (arch.ztsnr) bits.push("ZTSNR");
  return (
    <div class="arch" title={current.name}>
      <b>{bits[0]}</b>
      {bits.slice(1).map((bit) => (
        <span key={bit}> &middot; {bit}</span>
      ))}
    </div>
  );
}

export function TopBar() {
  const f = fields.value;

  // The one number box outside `controls.tsx`; it steps on the wheel like
  // all the others, because a box that behaves differently is a box you
  // stop trusting.
  const clipSkip = useWheelStep({
    value: f.clip_skip,
    min: 1,
    max: 12,
    step: 1,
    onChange: (next) => setField("clip_skip", next),
  });

  const pickVae = async (name: string) => {
    setField("vae", name);
    // Nothing is loaded until a job runs, and set_vae needs a resident model
    // to hang the override on. With none, the job's own `vae` field carries it.
    if (!currentModel.value) return;
    try {
      await api.setVae(name);
    } catch (error) {
      reportError(error);
    }
  };

  return (
    <header class="top">
      <div class="wordmark">
        <Mark />
        <b>LUNAR</b>
      </div>

      <div class="quick" style={{ flex: "1 0.35 330px", maxWidth: 420 }}>
        <span class="label">Checkpoint</span>
        <ModelPicker
          label="Checkpoint"
          value={f.checkpoint ?? ""}
          options={checkpointOptions.value}
          arch={modelArch.value}
          placeholder="put a .safetensors in models/checkpoints"
          disabled={checkpointLoading.value}
          onChange={(name) => pickCheckpoint(name)}
        />
        <IconButton
          label="Rescan the model folders"
          disabled={modelsLoading.value}
          onClick={() => void loadModels(true)}
        >
          <Refresh />
        </IconButton>
      </div>

      <div class="quick" style={{ flex: "0 1 150px" }}>
        <span class="label">VAE</span>
        <Select
          label="VAE"
          value={f.vae}
          options={vaeOptions.value}
          onChange={pickVae}
        />
      </div>

      {/* Always here. A split diffusion model has to name one; a checkpoint
          sits on "Built-in" and naming a file is an override. */}
      <div class="quick" style={{ flex: "0 1 160px" }}>
        <span class="label" title="Text encoder">Encoder</span>
        <Select
          label="Text encoder"
          value={f.text_encoder}
          options={textEncoderOptions.value}
          placeholder="put one in models/text_encoders"
          onChange={(name) => setField("text_encoder", name)}
        />
      </div>

      <div class="quick" style={{ flex: "0 0 auto" }}>
        <span class="label">Clip skip</span>
        <input
          ref={clipSkip}
          type="number"
          aria-label="Clip skip"
          min={1}
          max={12}
          step={1}
          style={{ width: 54 }}
          value={f.clip_skip}
          onInput={(event) => {
            const next = Number((event.currentTarget as HTMLInputElement).value);
            if (next >= 1 && next <= 12) setField("clip_skip", next);
          }}
        />
      </div>

      <div class="spacer" />

      <Arch />
      <Vram />
      {!connected.value ? <span class="offline">reconnecting</span> : null}
    </header>
  );
}
