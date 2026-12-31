import type { ReactNode } from "react";
import { ArtworkImage } from "@/components/ArtworkImage";
import { GameActions, GamePlay, type GameActionsProps } from "@/components/GameActions";
import type { TitleEntry } from "@/lib/types";

/** A shared jacket for the single-title view and the multi-title details dialog. */
export function GameCover({ title, children }: { title: TitleEntry; children: ReactNode }) {
  return (
    <div className="game-cover">
      <ArtworkImage id={title.id} name={title.displayName} className="game-cover-art" />
      <div className="game-cover-copy">{children}</div>
    </div>
  );
}

export function FeaturedGame(props: GameActionsProps) {
  const { title } = props;
  return (
    <div className="game-feature-scroller">
      <article className="game-feature-body" aria-labelledby="featured-game-title">
        <GameCover title={title}>
          {title.publisher ? <p className="game-cover-publisher">{title.publisher}</p> : null}
          <h2 id="featured-game-title" className="game-cover-heading">{title.displayName}</h2>
          <GamePlay {...props} />
        </GameCover>
        <GameActions {...props} />
        {title.description ? <p className="game-synopsis">{title.description}</p> : null}
      </article>
    </div>
  );
}
