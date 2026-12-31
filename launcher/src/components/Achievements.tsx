import { useEffect, useState } from "react";
import "./achievements.css";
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
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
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
  active, onClick, children,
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
      className="achievement-filter rounded-lg px-3 font-medium text-xs focus-visible:outline-2 focus-visible:outline-ring"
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

function AchievementImage({ item }: { item: AchievementItem }) {
  const src = achievementIconSrc(item.icon);
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const visible = Boolean(src && failedSrc !== src);

  return (
    <span className="achievement-art">
      {src && visible ? (
        <img
          src={src}
          alt=""
          draggable={false}
          decoding="async"
          loading="lazy"
          className="h-full w-full object-contain"
          onError={() => setFailedSrc(src)}
        />
      ) : (
        <Award
          className={cn("size-8", item.unlocked > 0 ? MEDAL_TONE[item.medal] : "text-muted-foreground/60")}
          aria-hidden="true"
        />
      )}
    </span>
  );
}

function AchievementMetadata({ item }: { item: AchievementItem }) {
  const unlocked = item.unlocked > 0;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] leading-relaxed text-muted-foreground">
      <span className={cn("inline-flex items-center gap-1", unlocked && "text-foreground")}>
        {unlocked ? <Check className="size-3.5 text-primary" aria-hidden="true" /> : <Lock className="size-3.5" aria-hidden="true" />}
        {unlocked ? `Unlocked ${unlockDate.format(item.unlocked * 1000)}` : "Locked"}
      </span>
      <span className={cn("inline-flex items-center gap-1", MEDAL_TONE[item.medal])}>
        <Award className="size-3.5" aria-hidden="true" />
        {item.medal}
      </span>
    </div>
  );
}

function AchievementProgress({ item }: { item: AchievementItem }) {
  if (item.unlocked > 0 || item.progress <= 0) return null;
  return (
    <div className="flex max-w-[360px] items-center gap-2">
      <div
        className="achievement-progress-track h-1.5 flex-1 overflow-hidden rounded-full"
        role="progressbar"
        aria-label={`${item.name} progress`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={item.progress}
      >
        <div className="h-full rounded-full bg-primary" style={{ width: `${item.progress}%` }} />
      </div>
      <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground">{item.progress}% complete</span>
    </div>
  );
}

// Optional exact user-supplied path compiled by Vite, not parsed in the UI.
// The clean distributable checkout has no private payload and retains the
// original launcher-drawn G-in-circle symbol.
const suppliedGamerscore = Object.values(import.meta.glob<{ viewBox: string; path: string }>(
  "./private-toast-assets/gamerscore.ts", { eager: true, import: "default" },
))[0];

function GamerscoreGlyph({ size = 16 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox={suppliedGamerscore?.viewBox ?? "0 0 24 24"}
      fill="currentColor"
      aria-hidden="true"
      focusable="false"
      className="gamerscore-glyph shrink-0"
    >
      <path
        fillRule="evenodd"
        d={suppliedGamerscore?.path ?? "M12 1.5a10.5 10.5 0 1 0 0 21 10.5 10.5 0 0 0 0-21Zm4.5 6.75-1.6 1.35c-.75-.95-1.76-1.5-2.98-1.5-2.26 0-3.87 1.63-3.87 3.9 0 2.28 1.61 3.9 3.87 3.9 1.9 0 3.22-1.06 3.57-2.74h-3.44V11.2h5.65v.97c0 3.61-2.32 5.83-5.78 5.83-3.46 0-6.07-2.54-6.07-6s2.61-6 6.07-6c1.87 0 3.46.84 4.58 2.25Z"}
      />
    </svg>
  );
}

function AchievementCard({ item }: { item: AchievementItem }) {
  const unlocked = item.unlocked > 0;
  return (
    <li className={cn("achievement-row achievement-row-content", unlocked && "achievement-row-earned")}>
      <AchievementImage item={item} />
      <div className="min-w-0 flex-1 space-y-1.5">
        <div className="flex min-w-0 items-start justify-between gap-3">
          <p className="min-w-0 break-words text-sm font-semibold leading-5 text-foreground">{item.name}</p>
          <span className="achievement-score shrink-0 text-[13px] font-medium tabular-nums">
            <GamerscoreGlyph />
            <span aria-hidden="true">{item.score}</span>
            <span className="sr-only">{item.score} Gamerscore</span>
          </span>
        </div>
        {item.description ? (
          <p className="break-words text-xs leading-[1.4] text-muted-foreground">{item.description}</p>
        ) : null}
        <AchievementProgress item={item} />
        <AchievementMetadata item={item} />
      </div>
    </li>
  );
}

function AchievementOverview({ unlockedCount, count, completion, earnedScore, totalScore, warning }: {
  unlockedCount: number;
  count: number;
  completion: number;
  earnedScore: number;
  totalScore: number;
  warning: string | null;
}) {
  return (
    <section aria-label="Achievement progress" className="achievement-overview shrink-0 px-5 py-4 tabular-nums">
      <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-2">
        <div className="flex items-baseline gap-2">
          <span className="text-xl font-semibold leading-none text-foreground">{unlockedCount}<span className="text-sm font-normal text-muted-foreground"> / {count}</span></span>
          <span className="text-xs text-muted-foreground">Unlocked</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-muted-foreground" aria-hidden="true">Gamerscore</span>
          <GamerscoreGlyph size={20} />
          <span aria-hidden="true" className="text-xl font-semibold leading-none text-foreground">{earnedScore}<span className="text-sm font-normal text-muted-foreground"> / {totalScore}</span></span>
          <span className="sr-only">{earnedScore} of {totalScore} Gamerscore</span>
        </div>
      </div>
      <div className="mt-2 flex items-center gap-3">
        <div
          role="progressbar"
          aria-label="Achievements unlocked"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={completion}
          className="achievement-progress-track h-1.5 min-w-0 flex-1 overflow-hidden rounded-full"
        >
          <div className="h-full rounded-full bg-primary" style={{ width: `${completion}%` }} />
        </div>
        <span className="text-[11px] font-medium text-secondary-foreground" aria-hidden="true">{completion}%</span>
      </div>
      {warning ? <p className="mt-2 text-xs leading-relaxed text-muted-foreground">{warning}</p> : null}
    </section>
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
  xboxPending,
  xboxXuid,
}: {
  title: TitleEntry | null;
  onClose: () => void;
  forceOffline: boolean;
  identityPending: boolean;
  identityKey: string;
  xboxPending: boolean;
  xboxXuid: string | null;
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
      <DialogContent showClose={false} className="achievements-dialog flex h-[min(760px,calc(100dvh-40px))] w-[calc(100%_-_24px)] max-w-[880px] flex-col gap-0 overflow-hidden p-0">
        <div className="achievement-header flex shrink-0 items-center gap-3 border-b border-border px-5 py-3.5">
          <span className="achievement-trophy-icon grid size-10 shrink-0 place-items-center rounded-lg"><Trophy className="size-5 text-primary" aria-hidden="true" /></span>
          <div className="min-w-0 flex-1">
            <DialogTitle className="truncate text-xl font-semibold tracking-tight" title={title?.displayName}>{title?.displayName || "Game progress"}</DialogTitle>
            <DialogDescription className={cn("truncate text-xs text-muted-foreground", (friends || !list?.progressOwner) && "sr-only")}>
              {!friends && list?.progressOwner ? `Local progress: ${list.progressOwner}` : friends ? "Friends’ Xbox stats for this game." : "Achievements for this game."}
            </DialogDescription>
          </div>
          <Button
            variant="ghost"
            size="sm"
            className="shrink-0"
            disabled={(friends ? xboxPending || !xboxXuid : loading) || !titleId}
            aria-label={friends ? "Refresh friends" : "Refresh achievements"}
            title={friends ? "Refresh friends" : "Refresh achievements"}
            onClick={refresh}
          >
            {!friends && loading ? <LoaderCircle className="animate-spin" /> : <RefreshCw />}
            <span className="hidden sm:inline">Refresh</span>
          </Button>
          <DialogClose asChild>
            <Button variant="ghost" size="icon" className="size-8 text-muted-foreground" aria-label="Close">
              <X />
            </Button>
          </DialogClose>
        </div>

        <div className="achievement-tabs flex shrink-0 items-center gap-2 border-b border-border px-5" role="group" aria-label="View">
          <button type="button" className="achievement-tab" aria-pressed={!friends} onClick={() => setFriends(false)}>
            Achievements
          </button>
          <button
            type="button"
            className="achievement-tab"
            aria-pressed={friends}
            onClick={() => {
              setFriends(true);
              setFriendsReload((count) => count || 1);
            }}
          >
            Friends
          </button>
        </div>

        {titleId && friendsReload > 0 ? (
          <div hidden={!friends} className="flex min-h-0 flex-1 flex-col">
            {xboxPending || !xboxXuid ? (
              <div role="status" className="progress-state">
                <span className="progress-state-icon">{xboxPending ? <LoaderCircle aria-hidden="true" className="animate-spin" /> : <WifiOff aria-hidden="true" />}</span>
                <p className="text-sm font-medium">{xboxPending ? "Checking Xbox profile…" : "Xbox profile not connected"}</p>
                {!xboxPending && <p className="text-xs text-muted-foreground">Connect your Xbox profile in Accounts to see friend stats.</p>}
              </div>
            ) : <FriendsTable key={JSON.stringify([titleId, xboxXuid])} titleId={titleId} reload={friendsReload} />}
          </div>
        ) : null}

        <div hidden={friends} className="flex min-h-0 flex-1 flex-col justify-center">
          {error ? (
            <div role="alert" className="progress-state">
              <span className="progress-state-icon"><AlertTriangle aria-hidden="true" /></span>
              <p className="text-sm font-medium text-foreground">Could not load achievements</p>
              <p className="max-w-md break-words text-xs leading-relaxed text-muted-foreground">{error}</p>
            </div>
          ) : loading && !list ? (
            <div role="status" className="flex items-center justify-center gap-2 px-4 py-10 text-sm text-muted-foreground">
              <LoaderCircle className="size-4 animate-spin" />
              {identityPending ? "Checking the local profile…" : "Loading achievements…"}
            </div>
          ) : list && items.length === 0 ? (
            <div role="status" className="progress-state">
              <span className="progress-state-icon">{list.source === "offline" ? <WifiOff aria-hidden="true" /> : <Trophy aria-hidden="true" />}</span>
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
              <AchievementOverview
                unlockedCount={unlockedCount}
                count={items.length}
                completion={completion}
                earnedScore={earnedScore}
                totalScore={totalScore}
                warning={warning}
              />
              <div className="achievement-filters flex shrink-0 flex-wrap items-center justify-between gap-2 px-5 py-2.5">
                <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter achievements">
                  <FilterPill active={status === "all"} onClick={() => setStatus("all")}>All {items.length}</FilterPill>
                  <FilterPill active={status === "unlocked"} onClick={() => setStatus("unlocked")}>Unlocked {unlockedCount}</FilterPill>
                  <FilterPill active={status === "locked"} onClick={() => setStatus("locked")}>Locked {items.length - unlockedCount}</FilterPill>
                </div>
                <Select value={medal} onValueChange={(value) => setMedal(value as MedalFilter)}>
                  <SelectTrigger aria-label="Filter by medal" className="h-8 w-[144px] text-xs"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="all">All medals</SelectItem>
                    {MEDALS.map(value => <SelectItem key={value} value={value}>{value}</SelectItem>)}
                  </SelectContent>
                </Select>
              </div>

              {filtered.length === 0 ? (
                <div className="progress-state">
                  <p role="status" className="text-sm font-medium text-foreground">No achievements match these filters.</p>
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
                <ul key={`${status}-${medal}`} tabIndex={0} aria-label="Achievement list" className="achievement-list min-h-0 flex-1 overflow-y-auto overscroll-contain px-5 pb-4">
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
