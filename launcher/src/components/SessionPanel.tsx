import { CircleCheck, CircleX, FolderOpen, LoaderCircle, Play, RefreshCw } from "lucide-react";
import type { SessionPhase } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";

const startupPhases: SessionPhase[] = [
  "starting", "resolving", "initializing", "loading", "warming", "graphics",
];

const phaseLabels: Record<SessionPhase | "unavailable", string> = {
  starting: "Starting session",
  resolving: "Resolving game files",
  initializing: "Initializing runtime",
  loading: "Loading game",
  warming: "Preparing shaders",
  graphics: "Initializing graphics",
  running: "Game is running",
  failed: "Could not start the game",
  crashed: "Game crashed",
  exited: "Game exited",
  unavailable: "Session status unavailable",
};

interface SessionPanelProps {
  phase: SessionPhase | "unavailable";
  titleName?: string;
  detail: string;
  exitCode?: number | null;
  statusError?: string | null;
  dismissing: boolean;
  onDismiss?: () => void;
  onOpenLogs?: () => void;
  onRetry?: () => void;
}

export function SessionPanel({
  phase,
  titleName,
  detail,
  exitCode,
  statusError,
  dismissing,
  onDismiss,
  onOpenLogs,
  onRetry,
}: SessionPanelProps) {
  const step = phase === "unavailable" ? -1 : startupPhases.indexOf(phase);
  const problem = phase === "failed" || phase === "crashed" || phase === "unavailable";
  const Icon = step >= 0 ? LoaderCircle : problem ? CircleX : phase === "running" ? Play : CircleCheck;

  return (
    <section
      aria-label="Game session"
      className={cn(
        "shrink-0 border-b bg-card px-4 py-3",
        problem ? "border-destructive/30 bg-destructive/5" : "border-border"
      )}
    >
      <div className="mx-auto flex max-w-[980px] flex-wrap items-center gap-x-4 gap-y-2">
        <div className="flex min-w-0 flex-1 items-start gap-3" role={problem ? "alert" : "status"} aria-atomic="true">
          <div className={cn(
            "flex size-9 shrink-0 items-center justify-center rounded-md",
            problem ? "bg-destructive/10 text-destructive" : "bg-primary/10 text-primary"
          )}>
            <Icon className={cn("size-4", step >= 0 && "motion-safe:animate-spin")} aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-baseline gap-x-2">
              <h2 className="text-[13px] font-semibold">{phaseLabels[phase]}</h2>
              {titleName ? <p className="min-w-0 break-words text-xs text-muted-foreground">{titleName}</p> : null}
            </div>
            {detail ? <p className="mt-0.5 break-words text-xs text-muted-foreground">{detail}</p> : null}
            {exitCode != null ? <p className="mt-0.5 font-mono text-[11px] text-muted-foreground">Exit code: {exitCode}</p> : null}
            {statusError ? <p className="mt-0.5 break-words text-xs text-destructive">Could not refresh session status: {statusError}</p> : null}
            {step >= 0 ? (
              <div aria-hidden="true" className="mt-2 flex w-32 gap-1">
                {startupPhases.map((stage, index) => (
                  <span key={stage} className={cn("h-1 flex-1 rounded-full", index <= step ? "bg-primary" : "bg-primary/15")} />
                ))}
              </div>
            ) : null}
          </div>
        </div>
        {onOpenLogs || onDismiss || onRetry ? (
          <div className="flex shrink-0 gap-2">
            {onOpenLogs ? (
              <Button variant="secondary" size="sm" onClick={onOpenLogs}>
                <FolderOpen />
                Open logs folder
              </Button>
            ) : null}
            {onRetry ? (
              <Button variant="secondary" size="sm" onClick={onRetry}>
                <RefreshCw />
                Retry status check
              </Button>
            ) : null}
            {onDismiss ? (
              <Button variant="ghost" size="sm" disabled={dismissing} onClick={onDismiss}>
                {dismissing ? "Dismissing…" : "Dismiss"}
              </Button>
            ) : null}
          </div>
        ) : null}
      </div>
    </section>
  );
}
