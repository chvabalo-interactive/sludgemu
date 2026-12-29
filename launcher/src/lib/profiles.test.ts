import { describe, expect, it } from "vitest";
import { DEFAULT_PROFILE, effectiveGameProfile, inheritGameField, patchGameProfile, sameGameProfile } from "./types";

describe("per-game settings", () => {
  it("overrides VSync alone and follows unrelated global changes", () => {
    const game = patchGameProfile({}, { vsync: false });
    expect(game).toEqual({ vsync: false });
    expect(effectiveGameProfile({ ...DEFAULT_PROFILE, kbm: true, model: "series-x", upscaler: "dlss" }, game))
      .toMatchObject({ vsync: false, kbm: true, model: "series-x", upscaler: "auto" });
    expect(effectiveGameProfile({ ...DEFAULT_PROFILE, gpuDebug: true, model: "series-s" }, game))
      .toMatchObject({ vsync: false, gpuDebug: true, model: "series-s" });
  });

  it("keeps explicit false and zero, and resets only the requested field", () => {
    const game = patchGameProfile({}, { vsync: false, outputHeight: 0, kbm: false });
    expect(patchGameProfile(game, { vsync: null })).toEqual({ outputHeight: 0, kbm: false });
    expect(inheritGameField(game, "kbm")).toEqual({ vsync: false, outputHeight: 0 });
    expect(sameGameProfile(game, { kbm: false, outputHeight: 0, vsync: false })).toBe(true);
    expect(sameGameProfile(game, { outputHeight: 0, vsync: false })).toBe(false);
  });
});
