import { describe, expect, it } from "vitest";
import { validateHotkeys, validateProfile } from "./args";
import { DEFAULT_HOTKEYS, DEFAULT_PROFILE, HOTKEY_KEYS, gameProfileFromDefaults } from "./types";
import type { Hotkeys, Profile } from "./types";

function patched(patch: Partial<Profile>): Profile {
  return { ...DEFAULT_PROFILE, ...patch };
}

describe("validateProfile", () => {
  it("accepts the default profile", () => {
    expect(validateProfile(DEFAULT_PROFILE)).toBeNull();
  });

  it("defaults to the automatic upscaler and accepts explicit choices", () => {
    expect(DEFAULT_PROFILE.upscaler).toBe("auto");
    expect(validateProfile(patched({ upscaler: "auto" }))).toBeNull();
    expect(validateProfile(patched({ upscaler: "fsr" }))).toBeNull();
    expect(validateProfile(patched({ upscaler: "dlss" }))).toBeNull();
    expect(validateProfile(patched({ upscaler: "xess" as Profile["upscaler"] }))).not.toBeNull();
  });

  it("validates local seats and the optional UDP preference", () => {
    for (const lanPort of [0, 1024, 65535])
      expect(validateProfile(patched({ lanPort, localPlayers: 4 }))).toBeNull();
    for (const lanPort of [-1, 1, 1023, 65536, 3074.5])
      expect(validateProfile(patched({ lanPort }))).not.toBeNull();
    for (const localPlayers of [0, 1.5, 5])
      expect(validateProfile(patched({ localPlayers }))).not.toBeNull();
  });

  it("distinguishes explicit false and automatic modes from inheritance", () => {
    expect(validateProfile(patched({ fullscreen: false, vsync: false, outputHeight: 0, dlssMode: 0, fsrMode: 0 }))).toBeNull();
    expect(validateProfile(patched({ outputHeight: 768 }))).not.toBeNull();
    expect(validateProfile(patched({ dlssMode: 2.5 }))).not.toBeNull();
    expect(validateProfile(patched({ fsrMode: 5 }))).not.toBeNull();
  });

  it("validates all six toast anchors and game-default inheritance", () => {
    expect(DEFAULT_PROFILE.achievementToastPosition).toBeNull();
    for (const achievementToastPosition of [0, 1, 2, 3, 4, 5, null] as const)
      expect(validateProfile(patched({ achievementToastPosition }))).toBeNull();
    for (const invalid of [-1, 6, 2.5, "top-left"])
      expect(validateProfile(patched({ achievementToastPosition: invalid as Profile["achievementToastPosition"] }))).not.toBeNull();
  });

  it("validates all six shader notice anchors and an unset preference", () => {
    for (const shaderNoticePosition of [0, 1, 2, 3, 4, 5, null] as const)
      expect(validateProfile(patched({ shaderNoticePosition }))).toBeNull();
    for (const invalid of [-1, 6, 2.5, "3"])
      expect(validateProfile(patched({ shaderNoticePosition: invalid as Profile["shaderNoticePosition"] })))
        .toBe("Unknown shader compilation position.");
  });

  it("does not freeze shared preferences in a new game profile", () => {
    expect(gameProfileFromDefaults(patched({
      upscaler: "fsr", fullscreen: true, vsync: false, outputHeight: 900, dlssMode: 3, fsrMode: 4, console: true,
    }))).toMatchObject({
      upscaler: "auto", fullscreen: null, vsync: null, outputHeight: null, dlssMode: null, fsrMode: null, console: true,
    });
  });

  it("counts multibyte diagnostics text against the native buffer sizes", () => {
    const watchWrite = "é".repeat(63) + "x";
    const traceExec = "😀".repeat(63) + "xyz";
    expect(validateProfile(patched({ watchWrite, traceExec }))).toBeNull();
    expect(validateProfile(patched({ watchWrite: watchWrite + "x" }))).not.toBeNull();
    expect(validateProfile(patched({ traceExec: traceExec + "x" }))).not.toBeNull();
  });

  it("rejects unknown enums, bad ranges and control characters", () => {
    expect(validateProfile(patched({ model: "series-z" as Profile["model"] }))).not.toBeNull();
    expect(validateProfile(patched({ overlay: "yes" as Profile["overlay"] }))).not.toBeNull();
    expect(validateProfile(patched({ frameDumpAt: -1 }))).not.toBeNull();
    expect(validateProfile(patched({ frameDumpAt: 90000 }))).not.toBeNull();
    expect(validateProfile(patched({ watchWrite: "bad\u0007" }))).not.toBeNull();
    expect(validateProfile(patched({ watchWrite: "x".repeat(128) }))).not.toBeNull();
  });
});

describe("validateHotkeys", () => {
  it("accepts the default pair and every offered key", () => {
    expect(validateHotkeys(DEFAULT_HOTKEYS)).toBeNull();
    for (const key of HOTKEY_KEYS) {
      const other = key === "Insert" ? "Home" : "Insert";
      expect(validateHotkeys({ overlay: other, settings: key })).toBeNull();
      expect(validateHotkeys({ overlay: key, settings: other })).toBeNull();
    }
  });

  it("never offers F1, F9 or F10", () => {
    for (const reserved of ["F1", "F9", "F10"]) {
      expect(HOTKEY_KEYS).not.toContain(reserved);
      const pair = { overlay: reserved, settings: "Home" } as unknown as Hotkeys;
      expect(validateHotkeys(pair)).not.toBeNull();
    }
  });

  it("rejects the same key for both windows", () => {
    expect(validateHotkeys({ overlay: "F5", settings: "F5" })).not.toBeNull();
    expect(validateHotkeys({ overlay: "Insert", settings: "Insert" })).not.toBeNull();
  });
});
