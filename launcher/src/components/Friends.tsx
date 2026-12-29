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
          ? [Users, "No friends' stats", "None of your friends have played this game, or their privacy settings hide it."]
          : [WifiOff, "Xbox profile not connected", "Connect your Xbox profile in Accounts, then refresh."];
    return (
      <div role="status" className="flex flex-1 flex-col items-center justify-center gap-1.5 text-center">
        <Icon className={cn("size-8 text-muted-foreground", !list && !error && "animate-spin")} aria-hidden="true" />
        <p className="text-sm font-medium text-foreground">{heading}</p>
        <p className="max-w-md break-words text-xs leading-relaxed text-muted-foreground">{text}</p>
      </div>
    );
  }

  return (
    <div className="min-h-0 flex-1 overflow-auto px-5 py-4">
      <table className="w-full text-left text-xs tabular-nums">
        <thead className="text-muted-foreground">
          <tr>
            <th scope="col" className="py-2 pr-4 font-medium">Player</th>
            <th scope="col" className="py-2 pr-4 font-medium">Hours played</th>
            {list.columns.map((column, i) => (
              <th key={i} scope="col" className="py-2 pr-4 font-medium">{column.name}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {list.players.map((player, row) => (
            <tr key={row} className={cn("border-t border-white/10", player.you && "text-primary")}>
              <th scope="row" className="py-2 pr-4 font-medium">{player.name}</th>
              <td className="py-2 pr-4">{player.minutes === null ? "–" : count.format(player.minutes / 60)}</td>
              {player.values.map((value, i) => (
                <td key={i} className="py-2 pr-4">
                  {value === null ? "–" : count.format(value) + (list.columns[i].percent ? "%" : "")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-3 text-[11px] text-muted-foreground">From Xbox. Play in sludgemu isn't counted.</p>
    </div>
  );
}
