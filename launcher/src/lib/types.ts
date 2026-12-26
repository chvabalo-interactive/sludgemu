export type ConsoleModel = "auto" | "series-x" | "series-s";
export type Upscaler = "auto" | "fsr" | "dlss";
export type LogLevel = "trace" | "debug" | "info" | "warn" | "error";
export type TriState = "inherit" | "on" | "off";
export type ShaderBackend = "inherit" | "dxil" | "hlsl";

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

/** A new game profile follows shared preferences until explicitly overridden. */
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
}

export interface LauncherState {
  titles: TitleEntry[];
  defaults: Profile;
  profiles: { [id: string]: Profile };
  hotkeys: Hotkeys;
  offlineSaves: boolean;
}

export interface LaunchResult {
  pid: number;
}
