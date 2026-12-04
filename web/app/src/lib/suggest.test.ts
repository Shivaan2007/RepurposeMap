import { describe, expect, it } from "vitest";

import { suggest } from "./suggest.js";

const names = ["breast cancer", "breast neoplasm", "hereditary breast carcinoma", "squamous cell carcinoma of the corpus uteri"];

describe("suggest", () => {
  it("offers the right name for a typo", () => {
    expect(suggest("breast cancr", names)[0]).toBe("breast cancer");
  });
  it("never suggests the exact name that was typed", () => {
    expect(suggest("breast cancer", names)).not.toContain("breast cancer");
  });
  it("suggests nothing for unrelated text or very short input", () => {
    expect(suggest("zzzz qqqq", names)).toEqual([]);
    expect(suggest("br", names)).toEqual([]);
  });
});
