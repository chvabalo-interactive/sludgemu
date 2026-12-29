import { useEffect, useState } from "react";
import {
  File,
  FolderOpen,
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
import { ArtworkImage } from "@/components/ArtworkImage";
import { GameActions, type GameActionsProps } from "@/components/GameActions";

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
      <DialogContent className="max-h-[calc(100dvh-48px)] max-w-[min(680px,max(480px,calc((100dvh-270px)*16/9)))] gap-0 overflow-y-auto p-0">
        {title ? (
          <>
            <div className="launcher-featured-art motion-safe:animate-[launcher-art-enter_180ms_ease-out] aspect-video w-full overflow-hidden rounded-t-xl bg-secondary">
              <ArtworkImage id={title.id} name={title.displayName} className="h-full w-full" />
            </div>
            <div className="px-5 pb-5 pt-4">
              <DialogTitle className="break-words text-xl font-semibold">{title.displayName}</DialogTitle>
              <DialogDescription className="mt-1 text-sm text-muted-foreground">{title.publisher || "Game actions"}</DialogDescription>
              <div className="mt-4">
                <GameActions title={title} {...actions} />
              </div>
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
          <div className="grid gap-1">
            <p className="break-all px-3 py-1 text-[11px] text-muted-foreground" title={title.pathLabel}>{title.pathLabel}</p>
            {fileError ? <p role="alert" className="break-words px-3 py-1 text-xs text-destructive">{fileError}</p> : null}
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
          Choose a game executable, or its package folder (Xbox Series or Xbox One).
          Nothing in the game folder is modified.
        </DialogDescription>
        <div className="grid gap-2">
          <Button
            variant="outline"
            className="h-auto justify-start px-3 py-3"
            disabled={busy}
            onClick={() => onPick("exe")}
          >
            <File />
            <span className="text-left">
              <span className="block">Choose executable…</span>
              <span className="block text-[11px] font-normal text-muted-foreground">A single .exe file</span>
            </span>
          </Button>
          <Button
            variant="outline"
            className="h-auto justify-start px-3 py-3"
            disabled={busy}
            onClick={() => onPick("folder")}
          >
            <FolderOpen />
            <span className="text-left">
              <span className="block">Choose package folder…</span>
              <span className="block text-[11px] font-normal text-muted-foreground">
                A folder containing MicrosoftGame.Config or AppxManifest.xml
              </span>
            </span>
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
