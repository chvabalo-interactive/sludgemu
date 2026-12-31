import { useEffect, useState } from "react";
import {
  File,
  FolderOpen,
  ChevronRight,
  Link2,
  Trash2,
} from "lucide-react";
import type { TitleEntry } from "@/lib/types";
import { checkTitle, revealTitle } from "@/lib/api";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { GameCover } from "@/components/FeaturedGame";
import { GameActions, GamePlay, type GameActionsProps } from "@/components/GameActions";

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

interface GameDialogProps extends Omit<GameActionsProps, "title"> {
  title: TitleEntry | null;
  onClose: () => void;
}

export function GameDialog({ title, onClose, ...actions }: GameDialogProps) {
  return (
    <Dialog open={title !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="game-details max-h-[calc(100dvh-48px)] w-[calc(100%-32px)] max-w-[720px] gap-0 overflow-y-auto p-0">
        {title ? (
          <>
            <GameCover title={title}>
              <DialogDescription className={title.publisher ? "game-cover-publisher" : "sr-only"}>{title.publisher || "Game actions"}</DialogDescription>
              <DialogTitle className="game-cover-heading">{title.displayName}</DialogTitle>
              <GamePlay title={title} {...actions} />
            </GameCover>
            <div className="game-details-utilities">
              <GameActions title={title} {...actions} />
            </div>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

export function ManageDialog({
  title,
  onClose,
  relinkBusy,
  onRelink,
  onRemove,
}: {
  title: TitleEntry | null;
  onClose: () => void;
  relinkBusy: boolean;
  onRelink: (title: TitleEntry) => void;
  onRemove: (title: TitleEntry) => void;
}) {
  const titleId = title?.id;
  const [fileError, setFileError] = useState<string | null>(null);

  useEffect(() => {
    setFileError(null);
    if (!titleId) return;
    let active = true;
    checkTitle(titleId)
      .then(({ exists, exeExists }) => {
        if (active && (!exists || !exeExists)) {
          setFileError("Game files are missing. Reconnect the drive, or locate the same installation to keep your game settings.");
        }
      })
      .catch((e) => {
        if (active) setFileError(`Could not check the game files: ${errorText(e)}`);
      });
    return () => { active = false; };
  }, [titleId, title?.pathLabel]);

  return (
    <Dialog open={title !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent>
        <DialogTitle>Manage game</DialogTitle>
        <DialogDescription>{title ? title.displayName : ""}</DialogDescription>
        {title ? (
          <div className="game-install-actions">
            <div className="game-install-path">
              <FolderOpen aria-hidden="true" />
              <p title={title.pathLabel}>{title.pathLabel}</p>
            </div>
            {fileError ? <p role="alert" className="game-file-error">{fileError}</p> : null}
            <Button
              variant="ghost"
              className="justify-start"
              onClick={() => revealTitle(title.id).then(() => setFileError(null), (e) => setFileError(errorText(e)))}
            >
              <FolderOpen />
              Show game files
            </Button>
            <Button variant="ghost" className="justify-start" disabled={relinkBusy} onClick={() => onRelink(title)}>
              <Link2 />
              Locate installation…
            </Button>
            <div className="my-2 border-t border-border" />
            <Button
              variant="ghost"
              className="justify-start text-destructive hover:text-destructive"
              onClick={() => onRemove(title)}
            >
              <Trash2 />
              Remove from library
            </Button>
          </div>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

export function AddGameDialog({
  open,
  busy,
  onClose,
  onPick,
}: {
  open: boolean;
  busy: boolean;
  onClose: () => void;
  onPick: (kind: "exe" | "folder") => void;
}) {
  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent>
        <DialogTitle>Add a game</DialogTitle>
        <DialogDescription>
          Select an Xbox Series or Xbox One game. Your original files stay untouched.
        </DialogDescription>
        <div className="game-picker">
          <Button
            variant="ghost"
            className="game-picker-option"
            disabled={busy}
            onClick={() => onPick("exe")}
          >
            <File aria-hidden="true" />
            <span className="text-left">
              <span className="block">Game executable</span>
              <span className="block text-[11px] font-normal text-muted-foreground">A single .exe file</span>
            </span>
            <ChevronRight className="game-picker-arrow" aria-hidden="true" />
          </Button>
          <Button
            variant="ghost"
            className="game-picker-option"
            disabled={busy}
            onClick={() => onPick("folder")}
          >
            <FolderOpen aria-hidden="true" />
            <span className="text-left">
              <span className="block">Package folder</span>
              <span className="block text-[11px] font-normal text-muted-foreground">
                A folder containing MicrosoftGame.Config or AppxManifest.xml
              </span>
            </span>
            <ChevronRight className="game-picker-arrow" aria-hidden="true" />
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
