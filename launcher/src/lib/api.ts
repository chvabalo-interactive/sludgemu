import { invoke } from "@tauri-apps/api/core";
import { DEFAULT_APPEARANCE_THEME, isAppearancePreference, type AppearancePreference } from "./appearance";
import type { GameProfile, Hotkeys, LauncherState, Profile, TitleEntry } from "./types";

/**
 * IPC boundary to the Rust commands. Commands that operate on imported titles
 * take their library ID, not a path.
 */
type Args = { [key: string]: unknown };

function call(cmd: string, args?: Args) {
  return invoke(cmd, args);
}

export interface TitleStatus {
  exists: boolean;
  exeExists: boolean;
}

export interface Artwork {
  mime: string;
  dataBase64: string;
}

export interface AchievementItem {
  id: string;
  name: string;
  description: string;
  score: number;
  progress: number;
  unlocked: number;
  rare: boolean;
  rarity: number;
  medal: "Platinum" | "Gold" | "Silver" | "Bronze" | "Unranked";
  /** Sanitized JPEG/PNG data URL; omitted for secret or missing icons. */
  icon?: string;
}

export interface AchievementList {
  source: "manual" | "cache" | "offline" | "failed";
  items: AchievementItem[];
  progressOwner?: string;
}

export function getAchievements(id: string, forceOffline: boolean): Promise<AchievementList> {
  return call("get_achievements", { id, forceOffline }) as Promise<AchievementList>;
}

export interface FriendList {
  /** False without a connected Xbox profile. */
  connected: boolean;
  columns: { name: string; percent: boolean }[];
  /** One value per column; null where Xbox has none. */
  players: { name: string; you: boolean; minutes: number | null; values: (number | null)[] }[];
}

export function getFriends(id: string): Promise<FriendList> {
  return call("get_friends", { id }) as Promise<FriendList>;
}

export interface LocalSaves {
  titleId: string;
  owner: string;
  profile: string;
  folderExists: boolean;
  backupExists: boolean;
  providers: { name: string; files: number; bytes: number }[];
  revision: string | null;
  files: number;
  bytes: number;
}

export function getLocalSaves(id: string, forceOffline: boolean): Promise<LocalSaves> {
  return call("get_local_saves", { id, forceOffline }) as Promise<LocalSaves>;
}

export function openLocalSaveFolder(id: string, forceOffline: boolean, owner: string, backups = false): Promise<void> {
  return call("open_local_save_folder", { id, forceOffline, owner, backups }) as Promise<void>;
}

export function backupLocalSaves(id: string, forceOffline: boolean, owner: string, revision: string): Promise<{ name: string; files: number; bytes: number }> {
  return call("backup_local_saves", { id, forceOffline, owner, revision }) as Promise<{ name: string; files: number; bytes: number }>;
}

export interface CloudSave {
  name: string;
  label: string;
  size: number;
  /** ISO time of the last change on the console. */
  time: string;
  /** Milliseconds since 1970 of the local save it would replace, if there is one. */
  local: number | null;
  local_revision: string | null;
}

export interface CloudSaves {
  /** False without a connected Xbox profile. */
  connected: boolean;
  saves: CloudSave[];
  account: string | null;
}

export function getCloudSaves(id: string): Promise<CloudSaves> {
  return call("get_cloud_saves", { id }) as Promise<CloudSaves>;
}

/** Resolves to the folder the replaced local saves were copied to, if any were. */
export function downloadCloudSaves(id: string, account: string, names: string[], replace: [string, string][]): Promise<string | null> {
  return call("download_cloud_saves", { id, account, names, replace }) as Promise<string | null>;
}

/** Shared appearance preference; independent of the gameplay profile, layout and account. */
export async function getAppearanceTheme(): Promise<AppearancePreference> {
  const stored = await call("get_appearance_theme");
  return isAppearancePreference(stored) ? stored : DEFAULT_APPEARANCE_THEME;
}

export function saveAppearanceTheme(theme: AppearancePreference): Promise<void> {
  return call("save_appearance_theme", { theme }) as Promise<void>;
}

export function getState(): Promise<LauncherState> {
  return call("get_state") as Promise<LauncherState>;
}

export function addTitleFromPicker(kind: "exe" | "folder"): Promise<TitleEntry | null> {
  return call("add_title_from_picker", { kind }) as Promise<TitleEntry | null>;
}

export function setTitleFavorite(id: string, favorite: boolean): Promise<TitleEntry> {
  return call("set_title_favorite", { id, favorite }) as Promise<TitleEntry>;
}

export function relinkTitleFromPicker(id: string): Promise<TitleEntry | null> {
  return call("relink_title_from_picker", { id }) as Promise<TitleEntry | null>;
}

export function removeTitle(id: string): Promise<void> {
  return call("remove_title", { id }) as Promise<void>;
}

export function saveProfile(id: string, profile: GameProfile): Promise<void> {
  return call("save_profile", { id, profile }) as Promise<void>;
}

export function resetProfile(id: string): Promise<void> {
  return call("reset_profile", { id }) as Promise<void>;
}

export function clearArtworkCache(): Promise<number> {
  return call("clear_artwork_cache") as Promise<number>;
}

export function openAppDataFolder(): Promise<void> {
  return call("open_app_data_folder") as Promise<void>;
}

export function saveDefaults(profile: Profile, hotkeys: Hotkeys): Promise<void> {
  return call("save_defaults", { profile, hotkeys }) as Promise<void>;
}

export function saveOfflineSaves(offline: boolean): Promise<void> {
  return call("save_offline_saves", { offline }) as Promise<void>;
}

export function saveOfflineGamertag(name: string | null): Promise<void> {
  return call("save_offline_gamertag", { name }) as Promise<void>;
}

export type SessionPhase =
  | "starting"
  | "resolving"
  | "initializing"
  | "loading"
  | "warming"
  | "graphics"
  | "running"
  | "failed"
  | "crashed"
  | "exited";

export interface RuntimeSession {
  pid: number;
  titleId: string;
  phase: SessionPhase;
  detail: string;
  exitCode: number | null;
}

export function isTerminalSession(phase: SessionPhase): boolean {
  return phase === "failed" || phase === "crashed" || phase === "exited";
}

export function dlssInstalled(): Promise<boolean> {
  return call("dlss_installed") as Promise<boolean>;
}

export function openDlssTerms(nvidia: boolean): Promise<void> {
  return call("open_dlss_terms", { nvidia }) as Promise<void>;
}

export function installDlss(): Promise<void> {
  return call("install_dlss") as Promise<void>;
}

export function nativeXboxAvailable(): Promise<boolean> {
  return call("native_xbox_available") as Promise<boolean>;
}

export type AccountMode = "profile" | "offline" | "native" | "linked";
export function launchTitle(id: string, mode: AccountMode): Promise<{ pid: number }> {
  return call("launch_title", { id, mode }) as Promise<{ pid: number }>;
}

export type AccountAction = "restore" | "signin" | "signout" | "xbox";
export interface AccountProfile {
  ready: boolean;
  name: string;
  tag: string;
  xuid: string;
  picture: string;
  error: string;
}

export function accountAction(action: AccountAction): Promise<AccountProfile> {
  return call("account_action", { action }) as Promise<AccountProfile>;
}

export function cancelAccount(): Promise<void> {
  return call("cancel_account") as Promise<void>;
}

export function getSession(): Promise<RuntimeSession | null> {
  return call("get_session") as Promise<RuntimeSession | null>;
}

export function dismissSession(pid: number): Promise<void> {
  return call("dismiss_session", { pid }) as Promise<void>;
}

export function getArtwork(id: string): Promise<Artwork | null> {
  return call("get_artwork", { id }) as Promise<Artwork | null>;
}

export function checkTitle(id: string): Promise<TitleStatus> {
  return call("check_title", { id }) as Promise<TitleStatus>;
}

export function openLogFolder(): Promise<void> {
  return call("open_log_folder") as Promise<void>;
}

export function revealTitle(id: string): Promise<void> {
  return call("reveal_title", { id }) as Promise<void>;
}
