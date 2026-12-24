import { describe, expect, it } from "vitest";
import {
  clampPromptFont,
  PROMPT_FONT_DEFAULT,
  PROMPT_FONT_MAX,
  PROMPT_FONT_MIN,
} from "./promptfont";

describe("clampPromptFont", () => {
  it("keeps a size that is already legal", () => {
    expect(clampPromptFont(13)).toBe(13);
    expect(clampPromptFont(PROMPT_FONT_MIN)).toBe(PROMPT_FONT_MIN);
    expect(clampPromptFont(PROMPT_FONT_MAX)).toBe(PROMPT_FONT_MAX);
  });

  it("pulls a size back into range", () => {
    expect(clampPromptFont(2)).toBe(PROMPT_FONT_MIN);
    expect(clampPromptFont(400)).toBe(PROMPT_FONT_MAX);
  });

  it("rounds to whole pixels", () => {
    expect(clampPromptFont(15.6)).toBe(16);
  });

  it("reads anything unusable as the default", () => {
    expect(clampPromptFont(undefined)).toBe(PROMPT_FONT_DEFAULT);
    expect(clampPromptFont("15")).toBe(PROMPT_FONT_DEFAULT);
    expect(clampPromptFont(NaN)).toBe(PROMPT_FONT_DEFAULT);
    expect(clampPromptFont(Infinity)).toBe(PROMPT_FONT_DEFAULT);
  });
});
