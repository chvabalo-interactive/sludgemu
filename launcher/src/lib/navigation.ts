export type PageRoute =
  | { tab: "library"; editorId: string | null }
  | { tab: "settings" | "accounts"; editorId: null };

export const libraryRoute: PageRoute = { tab: "library", editorId: null };

export function navigationIntent(current: PageRoute, next: PageRoute, dirty: boolean): "stay" | "confirm" | "navigate" {
  if (current.tab === next.tab && current.editorId === next.editorId) return "stay";
  return dirty ? "confirm" : "navigate";
}


export type NavigationLayout = "sidebar" | "top";
export const NAVIGATION_LAYOUT_KEY = "sludgemu.launcher.navigationLayout";

/** Webview appearance only. No runtime/game preferences are touched. */
export function loadNavigationLayout(): NavigationLayout {
  try {
    return window.localStorage.getItem(NAVIGATION_LAYOUT_KEY) === "top" ? "top" : "sidebar";
  } catch {
    // Disabled or unavailable storage must not stop the launcher opening.
    return "sidebar";
  }
}

export function storeNavigationLayout(layout: NavigationLayout): void {
  try {
    window.localStorage.setItem(NAVIGATION_LAYOUT_KEY, layout);
  } catch {
    // The preference still applies for this session.
  }
}
