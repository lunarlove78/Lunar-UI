/**
 * Who owns which job while several are in flight.
 *
 * The queue takes work from any tab, so the only thing that says where a
 * preview, a progress frame or a finished batch belongs is the id the submit
 * came back with. These pin down that the bookkeeping survives the awkward
 * orders the server can deliver events in: a job picked up before its POST
 * answered, a queue cleared behind a run that keeps going, and a finish for a
 * job this page never posted.
 */

import { describe, expect, it } from "vitest";
import {
  NO_JOBS,
  dropQueued,
  finishJob,
  jobTabOf,
  noteJob,
  runningJobTab,
  startJob,
} from "./jobqueue";

describe("the owners", () => {
  it("remembers a tab per job and keeps them apart", () => {
    let state = noteJob(NO_JOBS, "a", "txt2img");
    state = noteJob(state, "b", "inpaint");
    expect(jobTabOf(state, "a")).toBe("txt2img");
    expect(jobTabOf(state, "b")).toBe("inpaint");
  });

  it("says nothing about a job it never saw posted", () => {
    expect(jobTabOf(NO_JOBS, "ghost")).toBeNull();
    expect(runningJobTab(startJob(NO_JOBS, "ghost"))).toBeNull();
  });

  it("ignores an empty id rather than tracking a job with no name", () => {
    expect(noteJob(NO_JOBS, "", "txt2img")).toBe(NO_JOBS);
    expect(startJob(NO_JOBS, "")).toBe(NO_JOBS);
  });
});

describe("the job on the worker", () => {
  it("names the tab that posted it", () => {
    const state = startJob(noteJob(NO_JOBS, "a", "img2img"), "a");
    expect(state.current).toBe("a");
    expect(runningJobTab(state)).toBe("img2img");
  });

  it("can be picked up before its POST has answered", () => {
    // job_running lands first; the tab arrives with the response afterwards.
    let state = startJob(NO_JOBS, "a");
    expect(runningJobTab(state)).toBeNull();
    state = noteJob(state, "a", "extras");
    expect(state.current).toBe("a");
    expect(runningJobTab(state)).toBe("extras");
  });

  it("hands over to the next job without losing the ones still waiting", () => {
    let state = noteJob(noteJob(NO_JOBS, "a", "txt2img"), "b", "inpaint");
    state = startJob(state, "a");
    state = finishJob(state, "a");
    expect(state.current).toBeNull();
    expect(jobTabOf(state, "a")).toBeNull();
    state = startJob(state, "b");
    expect(runningJobTab(state)).toBe("inpaint");
  });

  it("frees the worker for a finish of a job it never posted", () => {
    const state = finishJob(startJob(NO_JOBS, "ghost"), "ghost");
    expect(state.current).toBeNull();
  });

  it("leaves the running job alone when another one finishes", () => {
    let state = noteJob(noteJob(NO_JOBS, "a", "txt2img"), "b", "img2img");
    state = startJob(state, "a");
    state = finishJob(state, "b");
    expect(state.current).toBe("a");
    expect(runningJobTab(state)).toBe("txt2img");
  });
});

describe("clearing the queue", () => {
  it("drops what is waiting and keeps the one that is running", () => {
    let state = noteJob(noteJob(NO_JOBS, "a", "txt2img"), "b", "inpaint");
    state = noteJob(state, "c", "img2img");
    state = startJob(state, "a");
    state = dropQueued(state);
    expect(state.current).toBe("a");
    expect(runningJobTab(state)).toBe("txt2img");
    expect(jobTabOf(state, "b")).toBeNull();
    expect(jobTabOf(state, "c")).toBeNull();
  });

  it("empties the lot when nothing is on the worker", () => {
    const state = dropQueued(noteJob(NO_JOBS, "a", "txt2img"));
    expect(state).toEqual(NO_JOBS);
  });
});
