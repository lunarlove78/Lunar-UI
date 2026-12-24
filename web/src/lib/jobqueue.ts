/**
 * Which tab each job in flight belongs to.
 *
 * The server's queue takes several jobs and runs them one at a time, so the
 * tab that started a run is no longer simply "the tab that is busy": one job
 * can be on the worker while another waits behind it, posted from somewhere
 * else entirely. The server knows nothing about tabs, so the owner of each job
 * is remembered here, by the id the submit came back with, and every event
 * that names a job is routed with it.
 *
 * Plain data and plain functions: the signals that hold this live in ./store,
 * and nothing in here touches them.
 */

import type { GenTab } from "./outputs";

export interface JobQueueState {
  /** The tab that posted each job the server has not finished, by job id. */
  readonly tabs: Readonly<Record<string, GenTab>>;
  /** The job on the worker right now, or null between jobs. */
  readonly current: string | null;
}

export const NO_JOBS: JobQueueState = { tabs: {}, current: null };

/** Remember a job we have just posted, and where its results belong. */
export function noteJob(state: JobQueueState, id: string, which: GenTab): JobQueueState {
  if (!id) return state;
  return { ...state, tabs: { ...state.tabs, [id]: which } };
}

/**
 * The worker has picked a job up. An id we have never seen still becomes the
 * current one: the POST that would have named its tab may not have answered
 * yet, and a job started before this page loaded has no tab here at all.
 */
export function startJob(state: JobQueueState, id: string): JobQueueState {
  if (!id || state.current === id) return state;
  return { ...state, current: id };
}

/** That job is over: forget it, and the worker is free. */
export function finishJob(state: JobQueueState, id: string): JobQueueState {
  const current = state.current === id ? null : state.current;
  if (!(id in state.tabs)) return current === state.current ? state : { ...state, current };
  const tabs = { ...state.tabs };
  delete tabs[id];
  return { tabs, current };
}

/**
 * The waiting jobs were dropped. The one on the worker is not touched by a
 * queue clear, so it is the only owner worth keeping.
 */
export function dropQueued(state: JobQueueState): JobQueueState {
  const { current } = state;
  const kept = current && current in state.tabs ? { [current]: state.tabs[current] } : {};
  return { tabs: kept, current };
}

/** Whose job that is, or null when we never saw it posted. */
export function jobTabOf(state: JobQueueState, id: string): GenTab | null {
  return state.tabs[id] ?? null;
}

/** The tab whose job is on the worker, or null when we cannot say. */
export function runningJobTab(state: JobQueueState): GenTab | null {
  return state.current ? jobTabOf(state, state.current) : null;
}
