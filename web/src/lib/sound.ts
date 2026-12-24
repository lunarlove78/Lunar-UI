/**
 * The one noise the UI makes: two notes when a run finishes.
 *
 * Synthesised rather than shipped as a file, because a two-note chime is a dozen
 * lines of oscillator and an asset would have to be fetched, cached and kept in
 * step with the build. Nothing here is allowed to matter: a browser that refuses
 * audio, a context that will not start, a tab that was never clicked in -- every
 * one of those ends with a silent generation, which is what the user had before.
 *
 * The gate is a separate pure function because it is the part with a decision in
 * it: whose job finished, whether it finished well, and whether the user asked.
 */

/** A page-wide context, made on the first sound and kept for the rest. */
let context: AudioContext | null = null;

/** The whole chime, start to silence. */
const LENGTH = 0.35;
/** The two notes, in Hz: a fifth, which reads as "done" rather than as an alarm. */
const NOTES = [660, 990];

/**
 * Whether a finished job should make a sound.
 *
 * `owned` is whether `jobTabOf` found this page's tab for it: a job from another
 * window, or from before a reload, is not this page's business and must not
 * chime here. Only a clean finish counts -- an error already says so out loud,
 * and an interrupt was the user's own doing.
 */
export function shouldPlayDone(owned: boolean, status: string, setting: unknown): boolean {
  return owned && status === "completed" && setting === true;
}

/** 0 to 100 out of whatever the setting holds; anything unreadable is 60. */
export function doneVolume(setting: unknown): number {
  if (typeof setting !== "number" || !Number.isFinite(setting)) return 60;
  return Math.min(100, Math.max(0, Math.round(setting)));
}

/**
 * Two soft notes, the second a fifth over the first. A triangle wave with the
 * attack ramped over a few milliseconds: a bare oscillator gated on and off
 * clicks, and a click is the one thing a notification must not do.
 */
export function playDone(volume: number): void {
  const level = doneVolume(volume) / 100;
  if (level <= 0) return;
  try {
    const Ctor =
      typeof AudioContext !== "undefined"
        ? AudioContext
        : (globalThis as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return;
    if (!context) context = new Ctor();
    // A context made before the page was ever clicked in starts suspended; the
    // resume is a promise nobody waits on, so a first chime may be the one lost.
    if (context.state === "suspended") void context.resume();

    const now = context.currentTime;
    NOTES.forEach((hz, index) => {
      const at = now + index * (LENGTH / 2);
      const until = at + LENGTH / 2;
      const tone = context!.createOscillator();
      const gain = context!.createGain();
      tone.type = "triangle";
      tone.frequency.value = hz;
      gain.gain.setValueAtTime(0, at);
      gain.gain.linearRampToValueAtTime(0.14 * level, at + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, until);
      tone.connect(gain).connect(context!.destination);
      tone.start(at);
      tone.stop(until);
    });
  } catch {
    /* no audio on this page: a silent finish is the old behaviour, not a fault */
  }
}
