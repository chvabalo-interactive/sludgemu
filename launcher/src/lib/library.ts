import type { TitleEntry } from "./types";

export type LibraryFilter = "all" | "recent" | "favorites";

/** Pins come first in the library; recency never invents history for a new or failed launch. */
export function libraryTitles(all: readonly TitleEntry[], search: string, filter: LibraryFilter): TitleEntry[] {
  const q = search.trim().toLowerCase();
  return all.filter(t => {
    if (filter === "recent" && !t.lastPlayedAt) return false;
    if (filter === "favorites" && !t.favorite) return false;
    return !q || [t.displayName, t.pathLabel, t.titleId].some(value => value.toLowerCase().includes(q));
  }).sort((a, b) => {
    const pinned = filter === "all" ? Number(!!b.favorite) - Number(!!a.favorite) : 0;
    return pinned || (b.lastPlayedAt ?? 0) - (a.lastPlayedAt ?? 0);
  });
}

export function lastPlayedLabel(title: TitleEntry): string | null {
  if (!title.lastPlayedAt) return null;
  const date = new Date(title.lastPlayedAt * 1000);
  return Number.isNaN(date.getTime()) ? null : "Last played " + date.toLocaleDateString(undefined, {
    month: "short", day: "numeric", year: "numeric",
  });
}

/** Replace by stable library ID, never by file path or store title ID. */
export function replaceLibraryEntry(titles: TitleEntry[], entry: TitleEntry): TitleEntry[] {
  return titles.map(current => current.id === entry.id ? entry : current);
}
