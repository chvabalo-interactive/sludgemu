import { ArtworkImage } from "@/components/ArtworkImage";
import { GameActions, type GameActionsProps } from "@/components/GameActions";

/** One content edge for the title, artwork and actions, even at minimum height. */
export function FeaturedGame(props: GameActionsProps) {
  const { title } = props;
  return (
    <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">
      <div className="mx-auto w-full max-w-[min(980px,max(360px,calc((100dvh-290px)*16/9)))] space-y-4">
        <header>
          <h2 className="break-words text-2xl font-semibold tracking-tight text-foreground">{title.displayName}</h2>
          {title.publisher ? <p className="mt-0.5 text-sm text-muted-foreground">{title.publisher}</p> : null}
        </header>
        <div className="launcher-featured-art motion-safe:animate-[launcher-art-enter_180ms_ease-out] aspect-video w-full overflow-hidden rounded-xl border border-border bg-secondary">
          <ArtworkImage id={title.id} name={title.displayName} className="h-full w-full" />
        </div>
        <GameActions {...props} />
        {title.description ? <p className="text-sm leading-relaxed text-muted-foreground">{title.description}</p> : null}
      </div>
    </div>
  );
}
