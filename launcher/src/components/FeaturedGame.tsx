import { useState } from "react";
import { motion } from "motion/react";
import { MoreHorizontal, Play, Settings as SettingsIcon, Trophy } from "lucide-react";
import type { TitleEntry } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { ArtworkImage } from "@/components/ArtworkImage";
import { AchievementsDialog } from "@/components/Achievements";

interface GameActionsProps {
  title: TitleEntry;
  launchDisabled: boolean;
  onPlay: (title: TitleEntry) => void;
  onGear: (title: TitleEntry) => void;
  onManage: (title: TitleEntry) => void;
}

/**
 * One-game library surface: title/publisher, artwork spanning the width
 * (height-bounded so Play stays visible without scrolling at minimum
 * window size), then compact Play + gear + manage actions.
 */
export function FeaturedGame({ title, launchDisabled, onPlay, onGear, onManage }: GameActionsProps) {
  const [achievementsOpen, setAchievementsOpen] = useState(false);

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-[980px] px-6 pb-6 pt-5">
        <h2 className="truncate text-2xl font-semibold text-foreground">{title.displayName}</h2>
        {title.publisher ? (
          <p className="mt-0.5 truncate text-sm text-muted-foreground">{title.publisher}</p>
        ) : null}
        <motion.div
          initial={{ opacity: 0.55, scale: 0.995 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.25, ease: "easeOut" }}
          className="mx-auto mt-4 aspect-video max-w-[980px] overflow-hidden rounded-xl border border-border bg-secondary [width:min(100%,calc((100dvh-240px)*16/9))]">
          <ArtworkImage id={title.id} name={title.displayName} className="h-full w-full" />
        </motion.div>
        <div className="mt-4 flex items-center gap-2">
          <motion.div whileTap={launchDisabled ? undefined : { scale: 0.97 }} transition={{ duration: 0.12 }}>
            <Button size="lg" className="px-8" disabled={launchDisabled} onClick={() => onPlay(title)}>
              <Play />
              Play
            </Button>
          </motion.div>
          <Button size="lg" variant="secondary" className="px-4" onClick={() => setAchievementsOpen(true)}>
            <Trophy />
            Achievements
          </Button>
          <Button
            size="lg"
            variant="secondary"
            className="size-10 p-0 transition-transform hover:scale-105 active:scale-95"
            aria-label="Game settings"
            title="Game settings"
            onClick={() => onGear(title)}
          >
            <SettingsIcon />
          </Button>
          <Button
            size="lg"
            variant="ghost"
            className="size-10 p-0 transition-transform hover:scale-105 active:scale-95"
            aria-label="Manage game"
            title="Manage game"
            onClick={() => onManage(title)}
          >
            <MoreHorizontal />
          </Button>
        </div>
        {title.description ? (
          <p className="mt-4 max-w-2xl text-xs leading-relaxed text-muted-foreground">{title.description}</p>
        ) : null}
      </div>
      <AchievementsDialog
        title={achievementsOpen ? title : null}
        onClose={() => setAchievementsOpen(false)}
      />
    </div>
  );
}
