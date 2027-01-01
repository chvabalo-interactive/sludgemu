export type ConsoleModel = "auto" | "series-x" | "series-s";
export type Upscaler = "auto" | "fsr" | "dlss";
export type LogLevel = "trace" | "debug" | "info" | "warn" | "error";
export type TriState = "inherit" | "on" | "off";
export type ShaderBackend = "inherit" | "dxil" | "hlsl";
/** Native anchor values; keep these in sync with the runtime. */
export const ACHIEVEMENT_TOAST_POSITIONS = [0, 1, 2, 3, 4, 5] as const;
export type AchievementToastPosition = typeof ACHIEVEMENT_TOAST_POSITIONS[number];

export const OUTPUT_HEIGHTS = [0, 720, 900, 1080, 1440, 2160] as const;
export const UPSCALE_MODES = ["Automatic", "Quality", "Balanced", "Performance", "Ultra Performance"] as const;

export interface Profile {
  localPlayers: number;
  lanPort: number;
  model: ConsoleModel;
  upscaler: Upscaler;
  fullscreen: boolean | null;
  vsync: boolean | null;
  outputHeight: number | null;
  dlssMode: number | null;
  fsrMode: number | null;
  achievementToastPosition: AchievementToastPosition | null;
  shaderNoticePosition: AchievementToastPosition | null;
  logLevel: LogLevel;
  kbm: boolean;
  console: boolean;
  gpuDebug: boolean;
  gpuDred: boolean;
  gpuSerialize: boolean;
  gpuWarp: boolean;
  frameStats: boolean;
  noWarmPipelines: boolean;
  overlay: TriState;
  shaderCache: TriState;
  shaderBackend: ShaderBackend;
  dxilValidate: boolean;
  frameDump: boolean;
  frameDumpAt: number;
  breakOnStub: boolean;
  profile: boolean;
  dumpThreadsAfter: number;
  watchWrite: string;
  traceExec: string;
  titleArgs: string;
}

export const DEFAULT_PROFILE: Profile = {
  localPlayers: 1,
  lanPort: 0,
  model: "auto",
  upscaler: "auto",
  fullscreen: null,
  vsync: null,
  outputHeight: null,
  dlssMode: null,
  fsrMode: null,
  achievementToastPosition: null,
  shaderNoticePosition: null,
  logLevel: "info",
  kbm: false,
  console: false,
  gpuDebug: false,
  gpuDred: false,
  gpuSerialize: false,
  gpuWarp: false,
  frameStats: false,
  noWarmPipelines: false,
  overlay: "inherit",
  shaderCache: "inherit",
  shaderBackend: "inherit",
  dxilValidate: false,
  frameDump: false,
  frameDumpAt: 0,
  breakOnStub: false,
  profile: false,
  dumpThreadsAfter: 0,
  watchWrite: "",
  traceExec: "",
  titleArgs: "",
};

/** Stored game settings contain only fields that the user explicitly overrides. */
export type GameProfile = Partial<Omit<Profile, "achievementToastPosition" | "shaderNoticePosition">>;

/** A game without overrides follows freshly read defaults, while these native preferences
 * stay unset so the runtime can use its saved preference and allow in-game adjustments. */
export function gameProfileFromDefaults(defaults: Profile): Profile {
  return {
    ...defaults,
    upscaler: "auto",
    fullscreen: null,
    vsync: null,
    outputHeight: null,
    dlssMode: null,
    fsrMode: null,
  };
}

export function effectiveGameProfile(defaults: Profile, overrides: GameProfile): Profile {
  return {
    ...gameProfileFromDefaults(defaults),
    ...overrides,
    achievementToastPosition: defaults.achievementToastPosition,
    shaderNoticePosition: defaults.shaderNoticePosition,
  };
}

export function sameGameProfile(a: GameProfile, b: GameProfile): boolean {
  const keys = Object.keys(a) as (keyof GameProfile)[];
  return keys.length === Object.keys(b).length && keys.every((key) => a[key] === b[key]);
}

export function inheritGameField(overrides: GameProfile, key: keyof Profile): GameProfile {
  const next = { ...overrides };
  if (key !== "achievementToastPosition" && key !== "shaderNoticePosition") delete next[key];
  return next;
}

export function patchGameProfile(overrides: GameProfile, patch: GameProfile): GameProfile {
  const next = { ...overrides, ...patch };
  // These editor choices already mean follow the global native preference.
  for (const key of ["fullscreen", "vsync", "outputHeight", "dlssMode", "fsrMode"] as const)
    if (patch[key] === null) delete next[key];
  if (patch.upscaler === "auto") delete next.upscaler;
  return next;
}

/**
 * Bindings the native window accepts (src/platform/window.cpp k_hotkeys). F1 is
 * GameInput's menu button, F9 captures frame dumps and F10 opens the system
 * menu, so those stay unassignable.
 */
export const HOTKEY_KEYS = ["Insert", "Home", "F2", "F3", "F4", "F5", "F6", "F7", "F8"] as const;

export type HotkeyKey = (typeof HOTKEY_KEYS)[number];

export interface Hotkeys {
  overlay: HotkeyKey;
  settings: HotkeyKey;
}

export const DEFAULT_HOTKEYS: Hotkeys = { overlay: "Insert", settings: "Home" };

export type TitleKind = "package" | "exe";

export interface TitleEntry {
  id: string;
  /** Display-only copy of the stored path. Rust commands never accept paths back from JS. */
  pathLabel: string;
  kind: TitleKind;
  displayName: string;
  titleId: string;
  storeId: string;
  publisher: string;
  description: string;
  version: string;
  exeName: string;
  addedAt: number;
  favorite?: boolean;
  /** Unix seconds of the last native title-entry event, not time played. */
  lastPlayedAt?: number | null;
}

export interface LauncherState {
  titles: TitleEntry[];
  defaults: Profile;
  profiles: { [id: string]: GameProfile };
  hotkeys: Hotkeys;
  offlineSaves: boolean;
  offlineGamertag: string | null;
}

export interface LaunchResult {
  pid: number;
}
