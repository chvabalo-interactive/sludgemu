import { describe, expect, it } from "vitest";
import type { AccountProfile } from "./api";
import { playMode, profileNotice } from "./account";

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
