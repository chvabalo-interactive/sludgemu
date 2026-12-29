export type PageRoute =
  | { tab: "library"; editorId: string | null }
  | { tab: "settings" | "accounts"; editorId: null };

export const libraryRoute: PageRoute = { tab: "library", editorId: null };

export function navigationIntent(current: PageRoute, next: PageRoute, dirty: boolean): "stay" | "confirm" | "navigate" {
  if (current.tab === next.tab && current.editorId === next.editorId) return "stay";
  return dirty ? "confirm" : "navigate";
}
