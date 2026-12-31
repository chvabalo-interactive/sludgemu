import { useEffect, useState } from "react";
import { AlertTriangle, LoaderCircle, Users, WifiOff } from "lucide-react";
import { getFriends } from "@/lib/api";
import type { FriendList } from "@/lib/api";
import { cn } from "@/lib/utils";

const count = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });

/** Fetched when first shown for a game; `reload` asks again. */
export function FriendsTable({ titleId, reload }: { titleId: string; reload: number }) {
  const [list, setList] = useState<FriendList | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    setList(null);
    setError("");
    getFriends(titleId)
      .then((result) => !cancelled && setList(result))
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [titleId, reload]);

  if (!list || list.players.length === 0) {
    const [Icon, heading, text] = error
      ? [AlertTriangle, "Could not load friends", error]
      : !list
        ? [LoaderCircle, "Loading friends…", ""]
        : list.connected
          ? [Users, "No friend stats yet", "None of your friends have played this game, or their privacy settings hide it."]
          : [WifiOff, "Xbox profile not connected", "Connect your Xbox profile in Accounts, then refresh."];
    return (
      <div role={error ? "alert" : "status"} className="progress-state">
        <span className="progress-state-icon"><Icon className={cn(!list && !error && "animate-spin")} aria-hidden="true" /></span>
        <p className="text-sm font-medium text-foreground">{heading}</p>
        {text ? <p className="max-w-sm break-words text-xs leading-relaxed text-muted-foreground">{text}</p> : null}
      </div>
    );
  }

  return (
    <div className="min-h-0 flex-1 overflow-auto px-5 py-3" role="region" tabIndex={0} aria-label="Friends’ Xbox statistics">
      <table className="friend-list w-full text-xs tabular-nums">
        <caption className="sr-only">Friends’ Xbox statistics for this game</caption>
        <thead className="text-muted-foreground">
          <tr>
            <th scope="col" className="font-medium">Player</th>
            <th scope="col" className="font-medium">Hours played</th>
            {list.columns.map((column, i) => (
              <th key={i} scope="col" className="font-medium">{column.name}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {list.players.map((player, row) => (
            <tr key={row}>
              <th scope="row" className={cn("font-medium", player.you && "friend-self")}>{player.name}{player.you && <span className="ml-1.5 text-[11px] font-normal text-muted-foreground">(you)</span>}</th>
              <td>{player.minutes === null ? "–" : count.format(player.minutes / 60)}</td>
              {player.values.map((value, i) => (
                <td key={i}>
                  {value === null ? "–" : count.format(value) + (list.columns[i].percent ? "%" : "")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-3 text-[11px] text-muted-foreground">Xbox stats don’t include time played in SludgeMu.</p>
    </div>
  );
}
