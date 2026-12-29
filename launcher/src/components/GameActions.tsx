import { CloudDownload, MoreHorizontal, Play, Settings as SettingsIcon, Star, Trophy } from "lucide-react";
import type { TitleEntry } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { lastPlayedLabel } from "@/lib/library";

export interface GameActionsProps {
  title: TitleEntry;
  launchDisabled: boolean;
  saveIdentity: string;
  favoriteBusy: boolean;
  onFavorite: (title: TitleEntry) => void;
  onPlay: (title: TitleEntry) => void;
  onGear: (title: TitleEntry) => void;
  onManage: (title: TitleEntry) => void;
  onProgress: (title: TitleEntry) => void;
  onSaves: (title: TitleEntry) => void;
}

/** The one-game and many-game library surfaces expose the same actions. */
export function GameActions({ title, launchDisabled, saveIdentity, favoriteBusy, onFavorite, onPlay, onGear, onManage, onProgress, onSaves }: GameActionsProps) {
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <Button size="lg" className="min-w-32 px-6" disabled={launchDisabled} onClick={() => onPlay(title)}>
          <Play /> Play
        </Button>
        <Button size="lg" variant="secondary" className="px-3" onClick={() => onProgress(title)}>
          <Trophy /> Achievements
        </Button>
        <Button size="lg" variant="secondary" className="px-3" onClick={() => onSaves(title)}>
          <CloudDownload /> Saves
        </Button>
        <Button size="lg" variant="secondary" className="size-10 p-0" aria-label="Game settings" title="Game settings" onClick={() => onGear(title)}>
          <SettingsIcon />
        </Button>
        <Button size="lg" variant="ghost" className="size-10 p-0" disabled={favoriteBusy}
          aria-label={title.favorite ? "Remove from favorites" : "Add to favorites"} aria-pressed={!!title.favorite}
          title={title.favorite ? "Remove from favorites" : "Add to favorites"} onClick={() => onFavorite(title)}>
          <Star className={title.favorite ? "fill-primary text-primary" : ""} />
        </Button>
        <Button size="lg" variant="ghost" className="size-10 p-0" aria-label="Manage game" title="Manage game" onClick={() => onManage(title)}>
          <MoreHorizontal />
        </Button>
      </div>
      <p className="text-xs leading-relaxed text-muted-foreground" role="status">{saveIdentity}</p>
      {lastPlayedLabel(title) ? <p className="text-xs text-muted-foreground">{lastPlayedLabel(title)}</p> : null}
    </div>
  );
}
