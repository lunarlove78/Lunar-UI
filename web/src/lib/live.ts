/**
 * One WebSocket to `/ws` (server -> client only) with backoff reconnect, plus
 * the `/api/system` poll. The poll runs only while the tab is visible: there
 * is nothing to see on a hidden tab and the request costs the server an NVML
 * read every two seconds.
 */

import { batch } from "@preact/signals";
import { api, type TrainingStatus } from "./api";
import { noteTaggerStep, taggerLog } from "./tagger";
import {
  applyJob,
  connected,
  hiresPass,
  loadModels,
  noteQueueCleared,
  noteRunning,
  progress,
  queued,
  say,
  setPreview,
  system,
  training,
  vramWarning,
  workerState,
  xyzCell,
} from "./store";

const POLL_MS = 2000;
const BACKOFF_MS = [500, 1000, 2000, 4000, 8000, 15000];

let socket: WebSocket | null = null;
let attempt = 0;
let pollTimer: number | undefined;
let closedByUs = false;

/**
 * The job an event is about. The worker's frames carry `job_id` flat; the
 * queue's carry the whole job, so both spellings are read here rather than at
 * every case that needs one.
 */
function jobIdOf(event: Record<string, unknown>): string {
  if (typeof event.job_id === "string") return event.job_id;
  const job = event.job as { id?: unknown } | undefined;
  return typeof job?.id === "string" ? job.id : "";
}

function handle(event: Record<string, unknown>): void {
  switch (event.type) {
    case "worker_state":
      workerState.value = String(event.state ?? "unknown");
      break;

    case "job_queued":
      queued.value = queued.value + 1;
      break;

    // The queue has picked the next job up. Which tab it came from decides
    // whose button is Interrupt and where its preview and results go, so this
    // is where a job queued from another tab takes the readouts over.
    case "job_running":
      noteRunning(jobIdOf(event));
      break;

    case "job_start":
      batch(() => {
        noteRunning(jobIdOf(event));
        setPreview(null);
        hiresPass.value = null;
        progress.value = { step: 0, steps: Number(event.steps ?? 0), itS: 0, eta: 0 };
      });
      break;

    // One of these lands before each cell of a plot; the ordinary progress
    // events keep running inside the cell.
    case "xyz_progress":
      xyzCell.value = { cell: Number(event.cell ?? 0), cells: Number(event.cells ?? 0) };
      break;

    case "progress":
      progress.value = {
        step: Number(event.step ?? 0),
        steps: Number(event.steps ?? 0),
        itS: Number(event.it_s ?? 0),
        eta: Number(event.eta ?? 0),
      };
      // A tag_batch counts images, not sampler steps, and names the file it is
      // on; the generation frames carry no `file` and this ignores them.
      noteTaggerStep(event);
      break;

    // The only sign that a multi-gigabyte model is being fetched: the first
    // progress frame of a fresh mode can be minutes after job_start.
    case "tagger_log":
      taggerLog.value = String(event.message ?? "");
      break;

    case "preview":
      if (typeof event.data === "string") {
        setPreview(`data:image/${event.format ?? "jpeg"};base64,${event.data}`);
      }
      break;

    case "hires_start":
      hiresPass.value = {
        width: Number(event.width ?? 0),
        height: Number(event.height ?? 0),
        upscaler: String(event.upscaler ?? ""),
      };
      break;

    case "vram_warning":
      vramWarning.value = String(event.message ?? "");
      break;

    // The server moved models out of a training run's way, or is about to.
    case "training_vram": {
      const level = event.level === "warn" || event.level === "error" ? event.level : "info";
      say(level, String(event.message ?? ""));
      void loadModels();
      break;
    }

    case "training_state":
      training.value = event.training as TrainingStatus;
      break;

    case "wildcard_warning":
      say("warn", String(event.message ?? "unknown wildcard"));
      break;

    case "job_finished":
      batch(() => {
        queued.value = Math.max(0, queued.value - 1);
        applyJob(event.job as never);
      });
      break;

    // The worker is done with this one. Whether anything is still running is
    // the queue's business, not this event's: a job waiting behind it starts
    // next and `job_running` hands the readouts to whichever tab owns it.
    case "job_end":
      batch(() => {
        setPreview(null);
        hiresPass.value = null;
        xyzCell.value = null;
        progress.value = { step: 0, steps: 0, itS: 0, eta: 0 };
        if (event.oom) say("error", "out of memory -- lower the resolution or the batch size");
        else if (event.error) say("error", String(event.error));
      });
      // A job can load, swap or drop a checkpoint, so the arch readout is
      // only trustworthy once the worker has been asked again.
      void loadModels();
      break;

    case "queue_cleared":
      noteQueueCleared();
      break;

    // Only the job on the worker is stopped; anything queued behind it still
    // runs, so this clears the plot readout and nothing else.
    case "interrupt":
      xyzCell.value = null;
      break;

    default:
      break;
  }
}

function connect(): void {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(`${protocol}//${location.host}/ws`);

  socket.onopen = () => {
    attempt = 0;
    connected.value = true;
  };

  socket.onmessage = (message) => {
    try {
      handle(JSON.parse(message.data));
    } catch {
      /* a malformed frame is not worth tearing the socket down for */
    }
  };

  socket.onclose = () => {
    connected.value = false;
    socket = null;
    if (closedByUs) return;
    const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)];
    attempt += 1;
    setTimeout(connect, delay);
  };

  socket.onerror = () => socket?.close();
}

async function poll(): Promise<void> {
  try {
    const data = await api.system();
    batch(() => {
      system.value = data;
      workerState.value = data.worker?.state ?? "unknown";
      vramWarning.value = data.vram_warning?.message ?? null;
      training.value = data.training ?? null;
    });
  } catch {
    system.value = null;
  }
}

function schedulePoll(): void {
  clearInterval(pollTimer);
  if (document.hidden) return;
  void poll();
  pollTimer = setInterval(poll, POLL_MS) as unknown as number;
}

export function startLive(): () => void {
  connect();
  schedulePoll();
  document.addEventListener("visibilitychange", schedulePoll);
  return () => {
    closedByUs = true;
    clearInterval(pollTimer);
    document.removeEventListener("visibilitychange", schedulePoll);
    socket?.close();
  };
}
