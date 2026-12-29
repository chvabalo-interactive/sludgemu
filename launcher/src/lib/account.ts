import type { AccountProfile } from "./api";

/**
 * The saves a Play launch uses. Offline saves never depend on the account
 * helper: when they are chosen, or when no profile is verified (no stored
 * session, the helper missing or failing, a restore that failed), Play
 * launches with the original offline player.
 */
export function playMode(offline: boolean, profile: AccountProfile | null): "profile" | "offline" {
  return !offline && profile?.ready ? "profile" : "offline";
}

/**
 * A notice shown before Play (it never stops a launch) when a signed-in
 * profile could not be verified, so the launch falls back to offline saves.
 * Empty when there is nothing to say.
 */
export function profileNotice(offline: boolean, profile: AccountProfile | null, error: string): string {
  if (offline || !profile?.name || profile.ready) return "";
  return `${profile.tag || "Your account"} is not verified${error ? ` (${error})` : ""}: Play uses offline saves until you refresh it in Accounts.`;
}

/** Explain the local save identity without promising game-service authorization. */
export function saveIdentity(offline: boolean, profile: AccountProfile | null, busy: string | null): string {
  if (offline) return "Saves: Offline player";
  if (busy === "restore") return "Checking save profile…";
  if (busy) return "Account request in progress";
  if (!profile?.ready) return "Saves: Offline player";
  if (profile.xuid) return profile.tag ? `Saves: Xbox · ${profile.tag}` : "Saves: Xbox profile";
  return "Saves: Microsoft account (local)";
}
