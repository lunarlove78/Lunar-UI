import { describe, expect, it } from "vitest";
import { myTagKey, myTagNames } from "./mytags";

describe("My tags names", () => {
  it("reads tags, category rows and replacement names with one identity rule", () => {
    const names = myTagNames("Long_Hair\nMq => masterpiece, high quality\nSolo, Character, alias|other");
    expect([...names]).toEqual(["long hair", "mq", "solo"]);
    expect(names.has(myTagKey("LONG HAIR"))).toBe(true);
    expect(names.has("masterpiece")).toBe(false);
    expect(names.has("alias")).toBe(false);
  });

  it("skips comments and malformed lines the server cannot read", () => {
    expect([...myTagNames("# solo\n\n => target\nbad =>\n, category\na,b,c,d\n good ")]).toEqual(["good"]);
  });

  it("keeps a replacement name's commas, as the server parser does", () => {
    expect([...myTagNames("some, name => target")]).toEqual(["some, name"]);
  });
});
