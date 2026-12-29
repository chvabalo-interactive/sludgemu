import { describe, expect, it } from "vitest";
import { libraryTitles, lastPlayedLabel, replaceLibraryEntry } from "./library";
import type { TitleEntry } from "./types";

function title(id: string, favorite = false, lastPlayedAt: number | null = null): TitleEntry {
  return {
    id, displayName: "Game " + id, pathLabel: "old/" + id, kind: "exe", titleId: id,
    storeId: "", publisher: "", description: "", version: "", exeName: "game.exe",
    addedAt: 1, favorite, lastPlayedAt,
  };
}

describe("library ordering and filters", () => {
  const games = [title("A"), title("B", false, 40), title("C", true, 20), title("D", true)];
  it("pins favorites while keeping one tile per game", () => {
    expect(libraryTitles(games, "", "all").map(x => x.id)).toEqual(["C", "D", "B", "A"]);
    expect(games.map(x => x.id)).toEqual(["A", "B", "C", "D"]);
  });
  it("shows only recorded entries in recent order, not attempted launches", () => {
    expect(libraryTitles(games, "", "recent").map(x => x.id)).toEqual(["B", "C"]);
    expect(libraryTitles(games, "old/C", "recent").map(x => x.id)).toEqual(["C"]);
    expect(lastPlayedLabel(games[0])).toBeNull();
  });
  it("combines favorites with the search", () => {
    expect(libraryTitles(games, "game C", "favorites").map(x => x.id)).toEqual(["C"]);
    expect(libraryTitles(games, "old/A", "favorites")).toEqual([]);
  });
  it("updates the existing stable entry on relink and keeps the remaining library", () => {
    const relinked = { ...games[1], pathLabel: "moved/game.exe" };
    const updated = replaceLibraryEntry(games, relinked);
    expect(updated.map(x => x.id)).toEqual(["A", "B", "C", "D"]);
    expect(updated[1]).toEqual(relinked);
    expect(updated[1].lastPlayedAt).toBe(40);
    expect(replaceLibraryEntry(games, title("unknown"))).toEqual(games);
  });
});
