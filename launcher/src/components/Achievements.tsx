import { useEffect, useRef, useState } from "react";
import "./achievements.css";
import type { ReactNode, RefObject } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Award,
  Check,
  ChevronRight,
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

function AchievementImage({
  item, hero = false,
}: {
  item: AchievementItem;
  hero?: boolean;
}) {
  const src = achievementIconSrc(item.icon);
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const visible = Boolean(src && failedSrc !== src);

  if (hero && !visible) return null;

  return (
    <span className={cn("achievement-art", hero && "achievement-art-hero")}>
      {src && visible ? (
        <img
          src={src}
          alt=""
          draggable={false}
          decoding="async"
          loading={hero ? "eager" : "lazy"}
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
      {item.rare ? (
        <span className="rounded-full border border-primary/40 bg-primary/10 px-2 py-px font-medium text-primary">
          Rare
        </span>
      ) : null}
      {item.rarity >= 0 ? <span className="tabular-nums">{item.rarity.toFixed(2)}% of players</span> : null}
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

function AchievementCard({ item, onSelect }: { item: AchievementItem; onSelect: () => void }) {
  const unlocked = item.unlocked > 0;
  return (
    <li className="achievement-row">
      <button
        type="button"
        onClick={onSelect}
        data-achievement-id={item.id}
        aria-label={`View ${item.name}, ${unlocked ? "unlocked" : "locked"}, ${item.score} Gamerscore${!unlocked && item.progress > 0 ? `, ${item.progress}% complete` : ""}`}
        className={cn("achievement-row-button w-full text-left", unlocked && "achievement-row-earned")}
      >
        <AchievementImage item={item} />
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex min-w-0 items-start justify-between gap-3">
            <p className="min-w-0 break-words text-sm font-semibold leading-5 text-foreground">{item.name}</p>
            <span className="achievement-score shrink-0 text-xs font-medium tabular-nums">
              {item.score} <span className="text-[10px] text-muted-foreground">G</span>
            </span>
          </div>
          {item.description ? (
            <p className="break-words text-xs leading-[1.4] text-muted-foreground">{item.description}</p>
          ) : null}
          <AchievementProgress item={item} />
          <AchievementMetadata item={item} />
        </div>
        <ChevronRight className="achievement-row-arrow size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
      </button>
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
    <section aria-label="Achievement progress" className="achievement-overview shrink-0 px-5 pt-4 pb-3 tabular-nums">
      <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-2">
        <div className="flex items-baseline gap-2">
          <span className="text-xl font-semibold leading-none text-foreground">{unlockedCount}<span className="text-sm font-normal text-muted-foreground"> / {count}</span></span>
          <span className="text-xs text-muted-foreground">Unlocked</span>
          <span className="achievement-complete rounded-full px-2 py-0.5 text-xs font-semibold text-primary">{completion}%</span>
        </div>
        <div className="flex items-baseline gap-2">
          <span className="text-xs text-muted-foreground">Gamerscore</span>
          <span className="text-xl font-semibold leading-none text-foreground">{earnedScore}<span className="text-sm font-normal text-muted-foreground"> / {totalScore}</span></span>
          <span className="achievement-g text-xs font-semibold text-primary">G</span>
        </div>
      </div>
      <div
        role="progressbar"
        aria-label="Achievements unlocked"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={completion}
        className="achievement-progress-track mt-3 h-1.5 overflow-hidden rounded-full"
      >
        <div className="h-full rounded-full bg-primary" style={{ width: `${completion}%` }} />
      </div>
      {warning ? <p className="mt-2 text-xs leading-relaxed text-muted-foreground">{warning}</p> : null}
    </section>
  );
}

function AchievementDetail({ item, onBack, backRef }: {
  item: AchievementItem;
  onBack: () => void;
  backRef: RefObject<HTMLButtonElement | null>;
}) {
  return (
    <section aria-label="Achievement details" className="achievement-detail min-h-0 flex-1 overflow-y-auto overscroll-contain px-5 pb-5 pt-3">
      <Button ref={backRef} variant="ghost" size="sm" className="-ml-2 mb-3" onClick={onBack}>
        <ArrowLeft /> Back to achievements
      </Button>
      <div className="space-y-2">
        <div className="flex items-start justify-between gap-3">
          <h2 className="min-w-0 break-words text-2xl font-semibold leading-tight tracking-tight">{item.name}</h2>
          <span className="achievement-score achievement-score-large shrink-0 font-semibold tabular-nums">{item.score} <span className="text-xs text-muted-foreground">G</span></span>
        </div>
        {item.description ? <p className="max-w-2xl break-words text-sm leading-relaxed text-muted-foreground">{item.description}</p> : null}
        <AchievementMetadata item={item} />
        <AchievementProgress item={item} />
      </div>
      <AchievementImage item={item} hero />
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
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const backRef = useRef<HTMLButtonElement>(null);
  const returnRow = useRef<{ id: string; top: number } | null>(null);

  useEffect(() => {
    setStatus("all");
    setMedal("all");
    setSelectedId(null);
    returnRow.current = null;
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
  const selected = items.find(item => item.id === selectedId);
  const warning = list && catalogWarning(list.source);
  useEffect(() => {
    if (selectedId && list && !loading && !selected) setSelectedId(null);
  }, [selectedId, list, loading, selected]);

  // The detail view replaces the list inside the same dialog. Return keyboard
  // focus and scroll position to the previously selected row when going back.
  useEffect(() => {
    if (selectedId) {
      backRef.current?.focus();
    } else if (returnRow.current && listRef.current) {
      const row = returnRow.current;
      returnRow.current = null;
      listRef.current.scrollTop = row.top;
      for (const button of listRef.current.querySelectorAll<HTMLButtonElement>("[data-achievement-id]")) {
        if (button.dataset.achievementId === row.id) {
          button.focus({ preventScroll: true });
          break;
        }
      }
    }
  }, [selectedId]);

  const openDetail = (id: string) => {
    returnRow.current = { id, top: listRef.current?.scrollTop ?? 0 };
    setSelectedId(id);
  };
  const refresh = () => (friends ? setFriendsReload : setReload)((count) => count + 1);

  return (
    <Dialog open={title !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent showClose={false} className="achievements-dialog flex h-[min(760px,calc(100dvh-48px))] max-w-[880px] flex-col gap-0 overflow-hidden p-0">
        <div className="achievement-header flex shrink-0 items-center gap-3 border-b border-border px-5 py-3.5">
          <span className="achievement-trophy-icon grid size-10 shrink-0 place-items-center rounded-lg"><Trophy className="size-5 text-primary" aria-hidden="true" /></span>
          <div className="min-w-0 flex-1">
            <DialogTitle className="truncate text-xl font-semibold tracking-tight">{friends ? "Friends’ progress" : "Achievements"}</DialogTitle>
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
          ) : selected ? (
            <AchievementDetail item={selected} onBack={() => setSelectedId(null)} backRef={backRef} />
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
                <ul ref={listRef} key={`${status}-${medal}`} className="achievement-list min-h-0 flex-1 overflow-y-auto overscroll-contain px-5 pb-4">
                  {filtered.map((item) => (
                    <AchievementCard key={item.id} item={item} onSelect={() => openDetail(item.id)} />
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
