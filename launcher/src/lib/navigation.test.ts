import { afterEach, describe, expect, it, vi } from "vitest";
import { libraryRoute, loadNavigationLayout, NAVIGATION_LAYOUT_KEY, navigationIntent, storeNavigationLayout } from "./navigation";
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


describe("launcher navigation appearance", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("defaults to the sidebar for missing and invalid stored values", () => {
    const getItem = vi.fn<(key: string) => string | null>().mockReturnValue(null);
    vi.stubGlobal("window", { localStorage: { getItem } });
    expect(loadNavigationLayout()).toBe("sidebar");
    expect(getItem).toHaveBeenCalledWith(NAVIGATION_LAYOUT_KEY);
    getItem.mockReturnValue("invalid");
    expect(loadNavigationLayout()).toBe("sidebar");
  });

  it("remembers either layout under one launcher-only key", () => {
    const values = new Map<string, string>();
    vi.stubGlobal("window", { localStorage: {
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => values.set(key, value),
    } });
    storeNavigationLayout("top");
    expect(loadNavigationLayout()).toBe("top");
    storeNavigationLayout("sidebar");
    expect(loadNavigationLayout()).toBe("sidebar");
    expect([...values.entries()]).toEqual([[NAVIGATION_LAYOUT_KEY, "sidebar"]]);
  });

  it("gracefully falls back if the storage getter is unavailable or writes fail", () => {
    vi.stubGlobal("window", { get localStorage() { throw new Error("storage denied"); } });
    expect(loadNavigationLayout()).toBe("sidebar");
    expect(() => storeNavigationLayout("top")).not.toThrow();
    vi.stubGlobal("window", { localStorage: { setItem() { throw new Error("quota exceeded"); } } });
    expect(() => storeNavigationLayout("sidebar")).not.toThrow();
  });
});
