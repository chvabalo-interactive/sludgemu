import { describe, expect, it } from "vitest";
import { libraryRoute, navigationIntent } from "./navigation";
import type { PageRoute } from "./navigation";

const settings: PageRoute = { tab: "settings", editorId: null };
const accounts: PageRoute = { tab: "accounts", editorId: null };
const game: PageRoute = { tab: "library", editorId: "title" };

describe("launcher navigation", () => {
  it("does not offer to discard a draft when reselecting its own page", () => {
    expect(navigationIntent(settings, { ...settings }, true)).toBe("stay");
    expect(navigationIntent(game, { ...game }, true)).toBe("stay");
  });
  it("guards actual navigation away from a dirty global or game profile", () => {
    expect(navigationIntent(settings, accounts, true)).toBe("confirm");
    expect(navigationIntent(settings, libraryRoute, true)).toBe("confirm");
    expect(navigationIntent(game, libraryRoute, true)).toBe("confirm");
    expect(navigationIntent(game, settings, true)).toBe("confirm");
  });
  it("returns from game settings to the Library root, not to the same editor", () => {
    expect(navigationIntent(game, libraryRoute, false)).toBe("navigate");
    expect(navigationIntent(libraryRoute, game, false)).toBe("navigate");
  });
});
