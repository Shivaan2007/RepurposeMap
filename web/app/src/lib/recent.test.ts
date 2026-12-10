import { describe, expect, it } from "vitest";

import { pushRecent } from "./recent.js";

describe("pushRecent", () => {
  it("puts the newest first and drops case-insensitive repeats", () => {
    expect(pushRecent(["b", "A"], "a")).toEqual(["a", "b"]);
  });
  it("caps the list and ignores blanks", () => {
    expect(pushRecent(["1", "2", "3", "4", "5"], "6")).toEqual(["6", "1", "2", "3", "4"]);
    expect(pushRecent(["x"], "  ")).toEqual(["x"]);
  });
});
