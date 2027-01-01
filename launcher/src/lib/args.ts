import { ACHIEVEMENT_TOAST_POSITIONS, HOTKEY_KEYS, OUTPUT_HEIGHTS, UPSCALE_MODES } from "./types";
import type { Hotkeys, Profile } from "./types";

/** Frontend validation mirrors the limits enforced by the Rust launcher. */
export const LIMITS = {
  watchWrite: 127,
  traceExec: 255,
  titleArgs: 1024,
  frameDumpAtMax: 86400,
  dumpThreadsAfterMax: 86400,
} as const;

function exceedsUtf8Limit(value: string, limit: number): boolean {
  let bytes = 0;
  for (const char of value) {
    const unit = char.charCodeAt(0);
    bytes += char.length === 2 ? 4 : unit < 0x80 ? 1 : unit < 0x800 ? 2 : 3;
    if (bytes > limit) return true;
  }
  return false;
}

const invalidControl = /[\u0000-\u0008\u000a-\u001f\u007f-\u009f]/;

export function validateProfile(p: Profile): string | null {
  if (!Number.isInteger(p.localPlayers) || p.localPlayers < 1 || p.localPlayers > 4)
    return "Choose one to four local players.";
  if (!Number.isInteger(p.lanPort) || (p.lanPort !== 0 && (p.lanPort < 1024 || p.lanPort > 65535)))
    return "Use an automatic UDP port or a number from 1024 to 65535.";
  if (!["auto", "series-x", "series-s"].includes(p.model)) return "Unknown console model.";
  if (!["auto", "fsr", "dlss"].includes(p.upscaler)) return "Unknown upscaler.";
  for (const [label, value] of [["Fullscreen", p.fullscreen], ["VSync", p.vsync]] as const) {
    if (value !== null && typeof value !== "boolean") return "Unknown " + label + " setting.";
  }
  const heights: readonly number[] = OUTPUT_HEIGHTS;
  if (p.outputHeight !== null && !heights.includes(p.outputHeight)) return "Unsupported output resolution.";
  for (const mode of [p.dlssMode, p.fsrMode]) {
    if (mode !== null && (!Number.isInteger(mode) || mode < 0 || mode >= UPSCALE_MODES.length))
      return "Unknown upscaling mode.";
  }
  if (p.achievementToastPosition !== null && !ACHIEVEMENT_TOAST_POSITIONS.includes(p.achievementToastPosition))
    return "Unknown achievement toast position.";
  if (p.shaderNoticePosition !== null && !ACHIEVEMENT_TOAST_POSITIONS.includes(p.shaderNoticePosition))
    return "Unknown shader compilation position.";
  if (!["trace", "debug", "info", "warn", "error"].includes(p.logLevel)) return "Unknown log level.";
  if (!["inherit", "on", "off"].includes(p.overlay)) return "Unknown overlay setting.";
  if (!["inherit", "on", "off"].includes(p.shaderCache)) return "Unknown shader cache setting.";
  if (!["inherit", "dxil", "hlsl"].includes(p.shaderBackend)) return "Unknown shader backend.";
  if (!Number.isInteger(p.frameDumpAt) || !(p.frameDumpAt >= 0) || p.frameDumpAt > LIMITS.frameDumpAtMax)
    return "Frame dump-at must be a whole number of seconds between 0 and " + LIMITS.frameDumpAtMax + ".";
  if (!Number.isInteger(p.dumpThreadsAfter) || !(p.dumpThreadsAfter >= 0) || p.dumpThreadsAfter > LIMITS.dumpThreadsAfterMax)
    return "Dump-threads interval must be a whole number of seconds between 0 and " + LIMITS.dumpThreadsAfterMax + ".";
  if (exceedsUtf8Limit(p.watchWrite, LIMITS.watchWrite)) return "Watch-write exceeds the native 127-byte UTF-8 limit.";
  if (exceedsUtf8Limit(p.traceExec, LIMITS.traceExec)) return "Trace-exec exceeds the native 255-byte UTF-8 limit.";
  if (p.titleArgs.length > LIMITS.titleArgs) return "Title arguments exceed the 1024-character limit.";
  if (invalidControl.test(p.watchWrite)) return "Watch-write contains control characters.";
  if (invalidControl.test(p.traceExec)) return "Trace-exec contains control characters.";
  if (invalidControl.test(p.titleArgs)) return "Title arguments contain control characters.";
  return null;
}

/**
 * Mirrors validate_hotkeys in src-tauri/src/config.rs. The two shortcuts are
 * independent windows and must differ; the native side restores the default
 * pair for invalid or conflicting values instead of failing a launch.
 */
export function validateHotkeys(hotkeys: Hotkeys): string | null {
  const keys: readonly string[] = HOTKEY_KEYS;
  if (!keys.includes(hotkeys.overlay)) return "Unknown overlay shortcut.";
  if (!keys.includes(hotkeys.settings)) return "Unknown settings shortcut.";
  if (hotkeys.overlay === hotkeys.settings)
    return hotkeys.overlay + " is used for both shortcuts. Choose a different key.";
  return null;
}
