import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import {
  AlertTriangle,
  Award,
  Check,
  LoaderCircle,
  Lock,
  RefreshCw,
  Trophy,
  WifiOff,
  X,
} from "lucide-react";
import type { TitleEntry } from "@/lib/types";
import { getAchievements } from "@/lib/api";
import type { AchievementItem, AchievementList } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { FriendsTable } from "@/components/Friends";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";

type StatusFilter = "all" | "unlocked" | "locked";
type MedalFilter = "all" | AchievementItem["medal"];

const MEDALS: Exclude<MedalFilter, "all">[] = ["Platinum", "Gold", "Silver", "Bronze", "Unranked"];

const MEDAL_TONE: Record<Exclude<MedalFilter, "all">, string> = {
  Platinum: "text-[#9fe8d8]",
  Gold: "text-[#e8c766]",
  Silver: "text-[#c8d2dc]",
  Bronze: "text-[#d59259]",
  Unranked: "text-muted-foreground",
};

function catalogWarning(source: AchievementList["source"]) {
  if (source === "offline") return "Connect your Xbox profile in Accounts, then refresh to load the catalog.";
  if (source === "failed") return "Could not load a complete catalog from Xbox. Check your Xbox profile in Accounts, then refresh.";
  return null;
}

const unlockDate = new Intl.DateTimeFormat(undefined, { year: "numeric", month: "short", day: "numeric" });

function FilterPill({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={cn(
        "rounded-full border px-2.5 py-1 text-[11px] font-medium transition-[color,background-color,border-color,scale] focus-visible:ring-2 focus-visible:ring-ring active:scale-95",
        active
          ? "border-primary/40 bg-primary/15 text-primary"
          : "border-transparent text-muted-foreground hover:bg-accent/60 hover:text-foreground"
      )}
    >
      {children}
    </button>
  );
}

function achievementIconSrc(icon: string | undefined): string | null {
  if (!icon) return null;
  return icon.startsWith("data:image/jpeg;base64,") || icon.startsWith("data:image/png;base64,")
    ? icon
    : null;
}

function AchievementImage({
  item,
  unlocked,
}: {
  item: AchievementItem;
  unlocked: boolean;
}) {
  const src = achievementIconSrc(item.icon);
  const [failedSrc, setFailedSrc] = useState<string | null>(null);

  if (src && failedSrc !== src) {
    return (
      <span className="block aspect-video w-28 shrink-0 overflow-hidden rounded-lg bg-secondary">
        <img
          src={src}
          alt=""
          draggable={false}
          decoding="async"
          className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
          onError={() => setFailedSrc(src)}
        />
      </span>
    );
  }

  return (
    <Award
      className={cn(
        "size-7",
        unlocked ? MEDAL_TONE[item.medal] : "text-muted-foreground/50"
      )}
      aria-hidden="true"
    />
  );
}

function AchievementCard({ item }: { item: AchievementItem }) {
  const unlocked = item.unlocked > 0;
  const { medal, progress, rarity } = item;

  return (
    <li
      className={cn(
        "group flex items-center gap-4 rounded-xl border p-3 transition-colors hover:border-white/15 hover:bg-accent/40",
        unlocked ? "border-primary/25 bg-primary/5" : "border-white/5 bg-card/50"
      )}
    >
      <div className="grid aspect-video w-28 shrink-0 place-items-center rounded-lg bg-black/15">
        <AchievementImage item={item} unlocked={unlocked} />
      </div>
      <div className="min-w-0 flex-1">
        <div className="flex items-start gap-2">
          <p className="min-w-0 flex-1 text-[13px] font-medium text-foreground">{item.name}</p>
          <span className="shrink-0 text-[11px] font-medium tabular-nums text-muted-foreground">
            {item.score}G
          </span>
        </div>
        {item.description ? (
          <p className="mt-0.5 text-[11px] leading-relaxed text-muted-foreground">{item.description}</p>
        ) : null}
        {!unlocked && progress > 0 ? (
          <div className="mt-1.5">
            <div className="h-1 overflow-hidden rounded-full bg-secondary">
              <div className="h-full rounded-full bg-primary" style={{ width: `${progress}%` }} />
            </div>
            <p className="mt-1 text-[10px] text-muted-foreground">{progress}% complete</p>
          </div>
        ) : null}
        <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[10px] text-muted-foreground">
          <span className="inline-flex items-center gap-1">
            {unlocked ? <Check className="size-3 text-primary" /> : <Lock className="size-3" />}
            {unlocked ? `Unlocked ${unlockDate.format(item.unlocked * 1000)}` : "Locked"}
          </span>
          <span className={cn("inline-flex items-center gap-1", MEDAL_TONE[medal])}>
            <Award className="size-3" aria-hidden="true" />
            {medal}
          </span>
          {item.rare ? (
            <span className="rounded-full border border-primary/40 bg-primary/10 px-1.5 py-px font-medium text-primary">
              Rare
            </span>
          ) : null}
          {rarity >= 0 ? (
            <span className="tabular-nums">
              {rarity.toFixed(2)}% of players
            </span>
          ) : null}
        </div>
      </div>
    </li>
  );
}

/**
 * Nested Radix dialog over the game surfaces. The native backend owns catalog
 * lookup and secret masking, so cards render exactly what it returns; this
 * view summarizes and filters the local results.
 */
export function AchievementsDialog({
  title,
  onClose,
  forceOffline,
  identityPending,
  identityKey,
}: {
  title: TitleEntry | null;
  onClose: () => void;
  forceOffline: boolean;
  identityPending: boolean;
  identityKey: string;
}) {
  const titleId = title?.id ?? null;
  const [list, setList] = useState<AchievementList | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [friends, setFriends] = useState(false);
  // Counts requests, so 0 is a tab that was never opened: nothing is fetched for it.
  const [friendsReload, setFriendsReload] = useState(0);
  const [status, setStatus] = useState<StatusFilter>("all");
  const [medal, setMedal] = useState<MedalFilter>("all");

  useEffect(() => {
    setStatus("all");
    setMedal("all");
    setFriends(false);
    setFriendsReload(0);
    setError(null);
    setList(null);
    setLoading(false);
  }, [titleId]);

  useEffect(() => {
    if (!titleId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setList(null);
    if (identityPending) return;
    getAchievements(titleId, forceOffline)
      .then((result) => {
        if (!cancelled) setList(result);
      })
      .catch((e) => {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : String(e));
          setList(null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [titleId, reload, forceOffline, identityPending, identityKey]);

  const items = list?.items ?? [];
  const unlockedCount = items.reduce((count, item) => count + (item.unlocked > 0 ? 1 : 0), 0);
  const earnedScore = items.reduce((score, item) => score + (item.unlocked > 0 ? item.score : 0), 0);
  const totalScore = items.reduce((score, item) => score + item.score, 0);
  const completion = items.length > 0 ? Math.round((unlockedCount / items.length) * 100) : 0;
  const filtered = items.filter((item) => {
    if (status === "unlocked" && item.unlocked === 0) return false;
    if (status === "locked" && item.unlocked > 0) return false;
    return medal === "all" || item.medal === medal;
  });
  const warning = list && catalogWarning(list.source);
  const refresh = () => (friends ? setFriendsReload : setReload)((count) => count + 1);

  return (
    <Dialog open={title !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent showClose={false} className="flex h-[min(760px,calc(100dvh-48px))] max-w-[800px] flex-col gap-0 overflow-hidden p-0">
        <div className="flex shrink-0 items-center gap-3 border-b border-white/10 px-5 py-4">
          <Trophy className="size-6 shrink-0 text-primary" aria-hidden="true" />
          <div className="min-w-0 flex-1">
            <DialogTitle className="truncate text-base font-semibold">{friends ? "Friends’ progress" : "Achievements"}</DialogTitle>
            <DialogDescription className="truncate text-xs text-muted-foreground">
              {title?.displayName ?? ""}{!friends && list?.progressOwner ? ` · Local progress: ${list.progressOwner}` : ""}
            </DialogDescription>
          </div>
          <Button
            variant="ghost"
            size="sm"
            className="shrink-0"
            disabled={(!friends && loading) || !titleId}
            aria-label={friends ? "Refresh friends" : "Refresh achievements"}
            title={friends ? "Refresh friends" : "Refresh achievements"}
            onClick={refresh}
          >
            {!friends && loading ? <LoaderCircle className="animate-spin" /> : <RefreshCw />}
            Refresh
          </Button>
          <DialogClose asChild>
            <Button variant="ghost" size="icon" className="size-8 text-muted-foreground" aria-label="Close">
              <X />
            </Button>
          </DialogClose>
        </div>

        <div className="flex shrink-0 gap-1 border-b border-white/10 px-5 py-2" role="group" aria-label="View">
          <FilterPill active={!friends} onClick={() => setFriends(false)}>Achievements</FilterPill>
          <FilterPill
            active={friends}
            onClick={() => {
              setFriends(true);
              setFriendsReload((count) => count || 1);
            }}
          >
            Friends
          </FilterPill>
        </div>

        {titleId && friendsReload > 0 ? (
          <div hidden={!friends} className="flex min-h-0 flex-1 flex-col">
            <FriendsTable titleId={titleId} reload={friendsReload} />
          </div>
        ) : null}

        <div hidden={friends} className="flex min-h-0 flex-1 flex-col justify-center">
          {error ? (
            <div className="flex flex-col items-center gap-1.5 py-10 text-center">
              <AlertTriangle className="size-8 text-destructive" aria-hidden="true" />
              <p className="text-sm font-medium text-foreground">Could not load achievements</p>
              <p className="max-w-md break-words text-xs leading-relaxed text-muted-foreground">{error}</p>
            </div>
          ) : loading && !list ? (
            <div className="flex items-center justify-center gap-2 py-10 text-sm text-muted-foreground">
              <LoaderCircle className="size-4 animate-spin" />
              {identityPending ? "Checking the local profile…" : "Loading achievements…"}
            </div>
          ) : list && items.length === 0 ? (
            <div className="flex flex-col items-center gap-1.5 py-10 text-center">
              {list.source === "offline" ? (
                <WifiOff className="size-8 text-muted-foreground" aria-hidden="true" />
              ) : (
                <Trophy className="size-8 text-muted-foreground" aria-hidden="true" />
              )}
              <p className="text-sm font-medium text-foreground">
                {list.source === "offline"
                  ? "No achievement catalog yet"
                  : list.source === "failed"
                    ? "Achievements unavailable"
                    : "No achievements"}
              </p>
              {warning && <p className="max-w-md text-xs leading-relaxed text-muted-foreground">{warning}</p>}
            </div>
          ) : list ? (
            <>
              <div className="shrink-0 px-5 pt-4 text-xs tabular-nums">
                <div className="flex items-baseline gap-2">
                  <span className="font-semibold">{unlockedCount} of {items.length} unlocked</span>
                  <span className="text-primary">{completion}%</span>
                  <span className="ml-auto text-muted-foreground">{earnedScore} of {totalScore} Gamerscore</span>
                </div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white/10">
                  <div className="achievement-fill h-full rounded-full bg-primary transition-[width] duration-500"
                       style={{ width: `${completion}%` }} />
                </div>
                {warning && <p className="mt-2 text-muted-foreground">{warning}</p>}
              </div>

              <div className="flex shrink-0 flex-wrap items-center gap-1 px-5 py-3" role="group" aria-label="Filter achievements">
                <FilterPill active={status === "all"} onClick={() => setStatus("all")}>
                  All {items.length}
                </FilterPill>
                <FilterPill active={status === "unlocked"} onClick={() => setStatus("unlocked")}>
                  Unlocked {unlockedCount}
                </FilterPill>
                <FilterPill active={status === "locked"} onClick={() => setStatus("locked")}>
                  Locked {items.length - unlockedCount}
                </FilterPill>
                <span className="ml-auto h-4 w-px bg-white/15" aria-hidden="true" />
                <FilterPill active={medal === "all"} onClick={() => setMedal("all")}>
                  All medals
                </FilterPill>
                {MEDALS.map((value) => (
                  <FilterPill key={value} active={medal === value} onClick={() => setMedal(value)}>
                    {value}
                  </FilterPill>
                ))}
              </div>

              {filtered.length === 0 ? (
                <div className="flex flex-1 flex-col items-center justify-center gap-1 text-center">
                  <p className="text-sm font-medium text-foreground">No achievements match these filters.</p>
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => {
                      setStatus("all");
                      setMedal("all");
                    }}
                  >
                    Clear filters
                  </Button>
                </div>
              ) : (
                <ul key={`${status}-${medal}`} className="achievement-list min-h-0 flex-1 space-y-2 overflow-y-auto overscroll-contain px-5 pb-5">
                  {filtered.map((item) => (
                    <AchievementCard key={item.id} item={item} />
                  ))}
                </ul>
              )}
            </>
          ) : null}
        </div>
      </DialogContent>
    </Dialog>
  );
}
