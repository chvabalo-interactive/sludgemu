import { describe, expect, it } from "vitest";
import { settingsAreaForError } from "./settings-model";
import { validateProfile, validateHotkeys } from "./args";
import { DEFAULT_PROFILE } from "./types";

describe("settings validation navigation", () => {
  it("finds input and system fields, including duplicate hotkeys", () => {
    expect(settingsAreaForError(validateProfile({ ...DEFAULT_PROFILE, lanPort: 99 }))).toBe("system");
    expect(settingsAreaForError(validateProfile({ ...DEFAULT_PROFILE, shaderNoticePosition: 6 as 3 }))).toBe("system");
    expect(settingsAreaForError(validateHotkeys({ overlay: "Insert", settings: "Insert" }))).toBe("system");
  });

  it("finds display preferences", () => {
    expect(settingsAreaForError(validateProfile({ ...DEFAULT_PROFILE, outputHeight: 100 }))).toBe("display");
    expect(settingsAreaForError(validateProfile({ ...DEFAULT_PROFILE, dlssMode: -1 }))).toBe("display");
  });

  it("finds advanced numeric and text settings", () => {
    expect(settingsAreaForError(validateProfile({ ...DEFAULT_PROFILE, frameDumpAt: -1 }))).toBe("advanced");
    expect(settingsAreaForError(validateProfile({ ...DEFAULT_PROFILE, watchWrite: "x".repeat(128) }))).toBe("advanced");
  });

  it("leaves unknown errors in the footer and does not invent an invalid category", () => {
    expect(settingsAreaForError(validateProfile(DEFAULT_PROFILE))).toBeUndefined();
    expect(settingsAreaForError("Some unknown error")).toBeUndefined();
  });
});