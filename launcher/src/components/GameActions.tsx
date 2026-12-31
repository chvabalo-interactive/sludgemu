import { CircleUserRound, Clock3, CloudDownload, MoreHorizontal, Play, Settings as SettingsIcon, Star, Trophy } from "lucide-react";
import type { TitleEntry } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { lastPlayedLabel } from "@/lib/library";
import "./library.css";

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

export function GamePlay({ title, launchDisabled, onPlay }: Pick<GameActionsProps, "title" | "launchDisabled" | "onPlay">) {
  return (
    <Button size="lg" className="game-play" disabled={launchDisabled} onClick={() => onPlay(title)}>
      <Play aria-hidden="true" fill="currentColor" /> Play
    </Button>
  );
}

/** An unboxed utility row shared by the library feature and game details. */
export function GameActions({ title, saveIdentity, favoriteBusy, onFavorite, onGear, onManage, onProgress, onSaves }: GameActionsProps) {
  const lastPlayed = lastPlayedLabel(title);
  return (
    <div className="game-utility">
      <div className="game-utility-row" role="group" aria-label="Game actions">
        <div className="game-utility-links">
          <Button type="button" variant="ghost" data-game-action="progress" onClick={() => onProgress(title)}><Trophy aria-hidden="true" /> Achievements</Button>
          <Button type="button" variant="ghost" data-game-action="saves" onClick={() => onSaves(title)}><CloudDownload aria-hidden="true" /> Saves</Button>
          <Button type="button" variant="ghost" aria-label="Game settings" onClick={() => onGear(title)}><SettingsIcon aria-hidden="true" /> Settings</Button>
        </div>
        <div className="game-utility-tools">
          <Button type="button" size="icon" variant="ghost" disabled={favoriteBusy}
            aria-label={title.favorite ? "Remove from favorites" : "Add to favorites"} aria-pressed={!!title.favorite}
            title={title.favorite ? "Remove from favorites" : "Add to favorites"} onClick={() => onFavorite(title)}>
            <Star aria-hidden="true" className={title.favorite ? "fill-primary text-primary" : ""} />
          </Button>
          <Button type="button" size="icon" variant="ghost" data-game-action="manage" aria-label="Manage game" title="Manage game" onClick={() => onManage(title)}>
            <MoreHorizontal aria-hidden="true" />
          </Button>
        </div>
      </div>
      <div className="game-meta">
        <p role="status"><CircleUserRound aria-hidden="true" />{saveIdentity}</p>
        {lastPlayed ? <p><Clock3 aria-hidden="true" />{lastPlayed}</p> : null}
      </div>
    </div>
  );
}
