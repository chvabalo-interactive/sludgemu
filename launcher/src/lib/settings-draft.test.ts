import { describe, expect, it } from "vitest";
import { reconcileDraft } from "./settings-draft";
import { DEFAULT_HOTKEYS, DEFAULT_PROFILE, type Profile } from "./types";

describe("settings draft reconciliation", () => {
  it("refreshes unchanged fields and keeps local edits", () => {
    expect(reconcileDraft({ ...DEFAULT_PROFILE, kbm: true }, DEFAULT_PROFILE,
      { ...DEFAULT_PROFILE, outputHeight: 1080 })).toEqual({ ...DEFAULT_PROFILE, kbm: true, outputHeight: 1080 });
  });
  it("preserves a concurrent edit back to a pre-save value and adopts normalized native results", () => {
    const submitted: Profile = { ...DEFAULT_PROFILE, kbm: true, upscaler: "auto" };
    const local: Profile = { ...submitted, kbm: false, vsync: true };
    const persisted: Profile = { ...submitted, upscaler: "fsr" };
    expect(reconcileDraft(local, submitted, persisted)).toEqual({ ...persisted, kbm: false, vsync: true });
  });
  it("makes an unchanged submitted draft equal to its persisted snapshot", () => {
    const persisted: Profile = { ...DEFAULT_PROFILE, outputHeight: 1080 };
    expect(reconcileDraft(DEFAULT_PROFILE, DEFAULT_PROFILE, persisted)).toEqual(persisted);
  });
  it("preserves changes to hotkeys while adopting refreshed untouched choices", () => {
    expect(reconcileDraft({ ...DEFAULT_HOTKEYS, overlay: "F2" }, DEFAULT_HOTKEYS,
      { ...DEFAULT_HOTKEYS, settings: "F8" })).toEqual({ overlay: "F2", settings: "F8" });
  });
});
