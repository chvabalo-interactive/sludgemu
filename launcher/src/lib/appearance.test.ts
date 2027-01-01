import { beforeEach, describe, expect, it, vi } from "vitest";
import { invoke } from "@tauri-apps/api/core";
import { APPEARANCE_THEMES, DEFAULT_APPEARANCE_THEME, isAppearanceTheme, isAppearancePreference, appearancePreference, splitAppearance } from "./appearance";
import { getAppearanceTheme, saveAppearanceTheme } from "./api";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
const call = vi.mocked(invoke);
beforeEach(() => call.mockReset());

describe("global appearance preference", () => {
  it.each(APPEARANCE_THEMES)("round-trips %s at the native preference boundary", async (theme) => {
    expect(isAppearanceTheme(theme)).toBe(true);
    call.mockResolvedValueOnce(theme).mockResolvedValueOnce(undefined);
    expect(await getAppearanceTheme()).toBe(theme);
    await saveAppearanceTheme(theme);
    expect(call.mock.calls).toEqual([["get_appearance_theme", undefined], ["save_appearance_theme", { theme }]]);
  });
  it.each(APPEARANCE_THEMES)("round-trips both surface styles for %s", async (theme) => {
    for (const style of ["classic", "tinted"] as const) {
      const preference = appearancePreference(theme, style);
      expect(isAppearancePreference(preference)).toBe(true);
      expect(splitAppearance(preference)).toEqual({ theme, style });
      call.mockResolvedValueOnce(preference).mockResolvedValueOnce(undefined);
      expect(await getAppearanceTheme()).toBe(preference);
      await saveAppearanceTheme(preference);
      expect(call.mock.calls.slice(-2)).toEqual([["get_appearance_theme", undefined], ["save_appearance_theme", { theme: preference }]]);
    }
  });
  it("uses Midnight for missing or unrecognized values without writing over them", async () => {
    expect(DEFAULT_APPEARANCE_THEME).toBe("midnight");
    for (const invalid of [null, undefined, {}, "", "default", "Midnight", "arctic ", "__proto__", "arctic-tinted-tinted", "tinted", "Crimson-tinted"]) {
      call.mockResolvedValueOnce(invalid);
      expect(isAppearanceTheme(invalid)).toBe(false);
      expect(isAppearancePreference(invalid)).toBe(false);
      expect(await getAppearanceTheme()).toBe("midnight");
    }
    expect(call.mock.calls.every(([cmd]) => cmd === "get_appearance_theme")).toBe(true);
  });
  it("propagates a failed write rather than acknowledging the new theme", async () => {
    call.mockRejectedValueOnce(new Error("Preference is read-only"));
    await expect(saveAppearanceTheme("arctic")).rejects.toThrow("read-only");
  });
});
