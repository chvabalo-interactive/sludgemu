import { useId, type ReactNode } from "react";
import "./settings.css";
import { CheckCircle2, CircleAlert, Gamepad2, HardDrive, Monitor, RotateCcw, Save, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";

export type SettingsArea = "display" | "system" | "advanced" | "maintenance";

const AREAS = [
  { id: "display", label: "Graphics", icon: Monitor },
  { id: "system", label: "Input & system", icon: Gamepad2 },
  { id: "advanced", label: "Advanced", icon: SlidersHorizontal },
  { id: "maintenance", label: "Maintenance", icon: HardDrive },
] as const;

export function SettingsLayout({
  title, description, scope, area, onAreaChange, maintenance = false, before, children, footer,
}: {
  title: string;
  description: string;
  scope: string;
  area: SettingsArea;
  onAreaChange: (area: SettingsArea) => void;
  maintenance?: boolean;
  before?: ReactNode;
  children: ReactNode;
  footer: ReactNode;
}) {
  const panelId = useId();
  return (
    <div className="settings-layout flex min-h-0 flex-1 flex-col">
      <header className="shrink-0 border-b border-border bg-background/25">
        <div className="mx-auto w-full max-w-[880px] px-6 pt-4">
          {before}
          <div className="flex items-start justify-between gap-4">
            <div className="min-w-0">
              <h1 className="truncate text-2xl font-semibold tracking-tight text-foreground" title={title}>{title}</h1>
              <p className="mt-1 text-[13px] leading-relaxed text-muted-foreground">{description}</p>
            </div>
            <span className="mt-1 shrink-0 rounded-full border border-border bg-secondary/60 px-3 py-1 text-xs font-medium text-secondary-foreground">{scope}</span>
          </div>
          <nav aria-label="Settings categories" className="mt-3 flex gap-1">
            {AREAS.filter(({ id }) => maintenance || id !== "maintenance").map(({ id, icon: Icon, label }) => (
              <button
                key={id}
                type="button"
                aria-pressed={area === id}
                aria-controls={panelId}
                onClick={() => onAreaChange(id)}
                className={"settings-category flex min-h-10 items-center justify-center gap-2 whitespace-nowrap border-b-2 px-3 text-[13px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-ring " +
                  (area === id ? "border-primary text-primary bg-primary/5 rounded-t-md" : "border-transparent text-muted-foreground hover:text-foreground hover:bg-accent/30")}
              >
                <Icon className="size-4 shrink-0" />
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <div id={panelId} key={area} className="min-h-0 flex-1 overflow-y-auto">
        <div className="settings-form mx-auto w-full max-w-[880px] space-y-3 px-6 py-4">
          {children}
        </div>
      </div>
      {footer}
    </div>
  );
}

export function SettingsGroup({
  title, description, children,
}: { title: string; description?: string; children: ReactNode }) {
  const id = useId();
  return (
    <section aria-labelledby={id} className="settings-group overflow-hidden rounded-xl border border-border bg-card/55">
      <div className="border-b border-border bg-background/20 px-5 py-2.5">
        <h2 id={id} className="text-sm font-semibold tracking-tight text-foreground">{title}</h2>
        {description ? <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">{description}</p> : null}
      </div>
      <div className="settings-rows">{children}</div>
    </section>
  );
}

/** Always outside the scroll container; actions never disappear off screen. */
export function SettingsFooter({
  dirty, error, onFix, onRevert, onSave, saveLabel = "Save settings", trailing, help, saving = false,
}: {
  dirty: boolean;
  saving?: boolean;
  error: string | null;
  onFix?: () => void;
  onRevert: () => void;
  onSave: () => void;
  saveLabel?: string;
  trailing?: ReactNode;
  help?: string;
}) {
  return (
    <footer className="shrink-0 border-t border-border bg-background/45">
      <div className="mx-auto flex min-h-[64px] w-full max-w-[880px] flex-wrap items-center justify-between gap-x-4 gap-y-2 px-6 py-3">
        <div className="flex min-w-0 flex-1 items-start gap-2">
          {error ? <CircleAlert className="mt-0.5 size-4 shrink-0 text-destructive" /> :
            dirty ? <span className="mt-[7px] size-2 shrink-0 rounded-full bg-primary" /> :
              <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-muted-foreground" />}
          <div className="min-w-0 text-xs leading-relaxed">
            {error ? (
              <div role="alert" className="text-destructive">
                {error}
                {onFix ? <button className="ml-1 underline underline-offset-2" onClick={onFix}>Review</button> : null}
              </div>
            ) : (
              <div role="status" className={dirty ? "text-foreground" : "text-muted-foreground"}>
                {saving ? "Saving changes…" : dirty ? "Unsaved changes" : "No unsaved changes"}
              </div>
            )}
            {help && !error ? <p className="text-muted-foreground">{help}</p> : null}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <Button size="default" className="h-10" variant="ghost" disabled={saving || !dirty} onClick={onRevert}>
            <RotateCcw /> Revert
          </Button>
          <Button size="default" className="h-10 disabled:bg-secondary disabled:text-muted-foreground disabled:opacity-70" disabled={saving || !dirty || error !== null} onClick={onSave}>
            <Save /> {saving ? "Saving…" : saveLabel}
          </Button>
          {trailing}
        </div>
      </div>
    </footer>
  );
}
