import { useId } from "react";
import type { AchievementToastPosition } from "@/lib/types";

// Layout is the physical screen: native enum order is deliberately different.
const SCREEN_ANCHORS = [
  { value: 4, label: "Top left" },
  { value: 3, label: "Top center" },
  { value: 5, label: "Top right" },
  { value: 1, label: "Bottom left" },
  { value: 0, label: "Bottom center" },
  { value: 2, label: "Bottom right" },
] as const;

export function AchievementToastPositionPicker({ value, onChange, invalid = false }: {
  value: AchievementToastPosition | null;
  onChange: (position: AchievementToastPosition | null) => void;
  invalid?: boolean;
}) {
  const name = useId();
  return (
    <fieldset className="space-y-2">
      <legend className="sr-only">Achievement toast position</legend>
      <label className="relative block cursor-pointer">
        <input type="radio" name={name} className="peer sr-only" checked={value === null} aria-invalid={invalid} onChange={() => onChange(null)} />
        <span className="flex items-center justify-between gap-2 rounded-md border border-border bg-background/30 px-2.5 py-2 text-xs text-muted-foreground peer-checked:border-primary peer-checked:bg-primary/10 peer-checked:text-foreground peer-focus-visible:outline-2 peer-focus-visible:outline-ring">
          Game default
          <span className="text-[10px]">Title chooses</span>
        </span>
      </label>
      <div className="grid grid-cols-3 gap-1 rounded-lg border border-border bg-background/55 p-1.5">
        {SCREEN_ANCHORS.map(({ value: anchor, label }) => (
          <label key={anchor} title={label} className="relative block cursor-pointer">
            <input type="radio" name={name} className="peer sr-only" checked={value === anchor} aria-label={label} aria-invalid={invalid} onChange={() => onChange(anchor)} />
            <span className="flex min-h-[40px] flex-col items-center justify-center gap-1 rounded-sm border border-transparent bg-secondary/35 py-1 text-center text-[10px] leading-tight text-muted-foreground peer-checked:border-primary peer-checked:bg-primary/15 peer-checked:text-primary peer-focus-visible:outline-2 peer-focus-visible:outline-ring peer-hover:bg-accent/70">
              <span aria-hidden="true" className="h-1 w-6 rounded-full bg-current" />
              <span>{label}</span>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}
