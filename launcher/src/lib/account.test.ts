import { describe, expect, it } from "vitest";
import type { AccountProfile } from "./api";
import { playMode, profileNotice, saveIdentity, offlineGamertagError } from "./account";

const signedIn: AccountProfile = { ready: true, name: "Player", tag: "", xuid: "", picture: "", error: "" };
const failed: AccountProfile = { ...signedIn, ready: false, error: "network unreachable" };

describe("playMode", () => {
  it("uses a verified profile unless offline saves are chosen", () => {
    expect(playMode(false, signedIn)).toBe("profile");
    expect(playMode(true, signedIn)).toBe("offline");
  });

  it("launches offline without a verified profile", () => {
    // No stored session, the helper missing or failing, a failed restore.
    expect(playMode(false, null)).toBe("offline");
    expect(playMode(false, { ...signedIn, ready: false, name: "" })).toBe("offline");
    expect(playMode(false, failed)).toBe("offline");
  });
});

describe("profileNotice", () => {
  it("explains a failed restore of a signed-in profile", () => {
    const text = profileNotice(false, failed, failed.error);
    expect(text).toContain("Your account"); // not the real name of the Microsoft account
    expect(text).not.toContain("Player");
    expect(text).toContain("network unreachable");
    expect(text).toContain("offline saves");
  });

  it("stays quiet when there is nothing to explain", () => {
    expect(profileNotice(false, signedIn, "")).toBe("");
    expect(profileNotice(true, failed, "")).toBe("");
    expect(profileNotice(false, null, "Account helper unavailable.")).toBe("");
  });
});

describe("saveIdentity", () => {
  it("matches offline and unverified profile fallback", () => {
    expect(saveIdentity(true, signedIn, "restore")).toBe("Saves: Offline player");
    expect(saveIdentity(false, failed, null)).toBe("Saves: Offline player");
    expect(saveIdentity(false, null, "restore")).toBe("Checking save profile…");
  });
  it("does not imply an Xbox-linked identity for a Microsoft-only profile", () => {
    expect(saveIdentity(false, signedIn, null)).toBe("Saves: Microsoft account (local)");
    expect(saveIdentity(false, { ...signedIn, tag: "TestPlayer", xuid: "123" }, null)).toBe("Saves: Xbox · TestPlayer");
  });
});

describe("offline gamertag", () => {
  it("keeps the custom display name strictly local", () => {
    expect(saveIdentity(true, signedIn, null, "Chrona")).toBe("Saves: Offline · Chrona");
    expect(saveIdentity(false, failed, null, "Chrona")).toBe("Saves: Offline · Chrona");
    expect(saveIdentity(false, signedIn, null, "Chrona")).toBe("Saves: Microsoft account (local)");
    expect(saveIdentity(false, { ...signedIn, tag: "XboxPlayer", xuid: "123" }, null, "Chrona")).toBe("Saves: Xbox · XboxPlayer");
  });
  it("rejects too many Unicode scalars, bytes, controls, empty and unpaired surrogates", () => {
    for (const name of ["Chrona", "123456789012", "éééééééa", "😀😀😀abc"]) expect(offlineGamertagError(name)).toBeNull();
    for (const name of ["", "   ", "1234567890123", "éééééééé", "😀😀😀😀", "bad\n", "bad\u0085", "bad\ud800"]) expect(offlineGamertagError(name)).not.toBeNull();
  });
});
