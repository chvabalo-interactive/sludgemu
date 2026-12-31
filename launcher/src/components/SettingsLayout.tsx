import { useId, type KeyboardEvent, type ReactNode } from "react";
import { Check, CircleAlert, Gamepad2, HardDrive, Monitor, RotateCcw, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import "./settings.css";

export type SettingsArea = "display" | "system" | "advanced" | "maintenance";

const AREAS = [
  { id: "display", label: "Graphics", icon: Monitor },
  { id: "system", label: "Input & system", icon: Gamepad2 },
  { id: "advanced", label: "Advanced", icon: SlidersHorizontal },
  { id: "maintenance", label: "Maintenance", icon: HardDrive },
] as const;

export function SettingsLayout({
  title, description, area, onAreaChange, maintenance = false, before, children, footer,
}: {
  title: string;
  description: string;
  area: SettingsArea;
  onAreaChange: (area: SettingsArea) => void;
  maintenance?: boolean;
  before?: ReactNode;
  children: ReactNode;
  footer: ReactNode;
}) {
  const uid = useId();
  const categories = AREAS.filter(({ id }) => maintenance || id !== "maintenance");
  function navigate(event: KeyboardEvent<HTMLButtonElement>, current: number) {
    const n = categories.length;
    const next = event.key === "ArrowRight" ? (current + 1) % n :
      event.key === "ArrowLeft" ? (current + n - 1) % n :
        event.key === "Home" ? 0 : event.key === "End" ? n - 1 : -1;
    if (next < 0 || event.altKey || event.metaKey || event.ctrlKey) return;
    event.preventDefault();
    onAreaChange(categories[next].id);
    event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus();
  }
  return (
    <div className="settings-layout">
      <header className="settings-header">
        <div className="settings-width">
          {before}
          <h1 className="settings-title" title={title}>{title}</h1>
          <p className="settings-summary">{description}</p>
          <div role="tablist" aria-label="Settings categories" className="settings-categories">
            {categories.map(({ id, icon: Icon, label }, index) => (
              <button
                key={id} type="button" role="tab"
                id={`${uid}-tab-${id}`}
                aria-selected={area === id}
                aria-controls={`${uid}-panel-${id}`}
                tabIndex={area === id ? 0 : -1}
                onClick={() => onAreaChange(id)}
                onKeyDown={(event) => navigate(event, index)}
                className="settings-category"
              >
                <Icon aria-hidden="true" size={16} strokeWidth={1.7} />{label}
              </button>
            ))}
          </div>
        </div>
      </header>
      {categories.map(({ id }) => (
        <div key={id} id={`${uid}-panel-${id}`} role="tabpanel"
          aria-labelledby={`${uid}-tab-${id}`} hidden={area !== id} className="settings-panel">
          {area === id ? <div className="settings-width settings-form">{children}</div> : null}
        </div>
      ))}
      {footer}
    </div>
  );
}

export function SettingsGroup({
  title, description, children,
}: { title: string; description?: string; children: ReactNode }) {
  const id = useId();
  return (
    <section aria-labelledby={id} className="settings-group">
      <div className="settings-group-heading">
        <h2 id={id}>{title}</h2>
        {description ? <p>{description}</p> : null}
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
    <footer className="settings-footer">
      <div className="settings-width settings-footer-inner">
        <div className="settings-footer-feedback">
          {error ? <CircleAlert aria-hidden="true" size={15} className="text-destructive" /> :
            dirty ? <span className="settings-draft-dot" /> : <Check aria-hidden="true" size={15} />}
          <div>
            {error ? (
              <div role="alert" className="text-destructive">
                {error}
                {onFix ? <button type="button" className="ml-1 underline underline-offset-2" onClick={onFix}>Review</button> : null}
              </div>
            ) : (
              <div role="status" className={dirty ? "text-foreground" : undefined}>
                {saving ? "Saving changes…" : dirty ? "Unsaved changes" : "No unsaved changes"}
              </div>
            )}
            {help && !error ? <p>{help}</p> : null}
          </div>
        </div>
        <div className="settings-footer-actions">
          <Button size="default" variant="ghost" disabled={saving || !dirty} onClick={onRevert}>
            <RotateCcw aria-hidden="true" /> Revert
          </Button>
          <Button size="default" className="disabled:bg-secondary disabled:text-muted-foreground"
            disabled={saving || !dirty || error !== null} onClick={onSave}>
            {saving ? "Saving…" : saveLabel}
          </Button>
          {trailing}
        </div>
      </div>
    </footer>
  );
}
