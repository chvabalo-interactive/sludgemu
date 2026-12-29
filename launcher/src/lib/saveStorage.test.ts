import { describe, expect, it } from "vitest";
import { saveBytes } from "./saveStorage";

describe("Save data sizes", () => {
  it("formats on-disk bytes without rounding empty files up", () => {
    expect(saveBytes(0)).toBe("0 B");
    expect(saveBytes(1023)).toBe("1023 B");
    expect(saveBytes(1024)).toBe("1.0 KB");
    expect(saveBytes(1048576)).toBe("1.0 MB");
    expect(saveBytes(2147483648)).toBe("2.0 GB");
  });
});
