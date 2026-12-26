import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, Check, ChevronDown, Play } from "lucide-react";
import { gameProfileFromDefaults, type Profile, type TitleEntry } from "@/lib/types";
import { validateProfile } from "@/lib/args";
import { Button } from "@/components/ui/button";
import { ProfileEditor } from "@/components/ProfileEditor";

export interface ConfirmState {
  title: string;
  message: string;
  confirmLabel: string;
  onConfirm: () => void;
}

function sameProfile(a: Profile, b: Profile): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

interface GameSettingsPageProps {
  title: TitleEntry;
  savedProfile: Profile | undefined;
  defaults: Profile;
  launchDisabled: boolean;
  onLaunch: (draft: Profile) => void;
  onSave: (id: string, draft: Profile) => void;
  onResetToGlobal: (id: string) => void;
  onBack: () => void;
  onDirtyChange: (dirty: boolean) => void;
  onConfirmRequest: (state: ConfirmState) => void;
}

export function GameSettingsPage({
  title,
  savedProfile,
  defaults,
  launchDisabled,
  onLaunch,
  onSave,
  onResetToGlobal,
  onBack,
  onDirtyChange,
  onConfirmRequest,
}: GameSettingsPageProps) {
  const customized = savedProfile !== undefined;
  const inherited = useMemo(() => gameProfileFromDefaults(defaults), [defaults]);
  const effective = savedProfile ?? inherited;
  const [draft, setDraft] = useState<Profile>(() => ({ ...effective }));
  const [devOpen, setDevOpen] = useState(false);
  const dirty = !sameProfile(draft, effective);
  const validationError = validateProfile(draft);

  useEffect(() => {
    onDirtyChange(dirty);
    return () => onDirtyChange(false);
  }, [dirty, onDirtyChange]);

  useEffect(() => {
    if (!savedProfile) setDraft({ ...inherited });
  }, [savedProfile, inherited]);

  const askResetToGlobal = () => {
    const doReset = () => onResetToGlobal(title.id);
    if (dirty) {
      onConfirmRequest({
        title: "Use global settings?",
        message: "This discards your unsaved changes for this game and removes its custom profile. The game will follow the global settings from now on.",
        confirmLabel: "Use global settings",
        onConfirm: doReset,
      });
    } else {
      doReset();
    }
  };

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-[880px] px-4 pb-6 pt-3">
        <Button variant="ghost" size="sm" onClick={onBack}>
          <ArrowLeft />
          Library
        </Button>
        <div className="mt-2 flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="truncate text-xl font-semibold text-foreground">{title.displayName}</h2>
            <p className="mt-0.5 text-[11px] text-muted-foreground">
              {customized
                ? "This game has its own settings."
                : "This game uses the global settings."}
            </p>
          </div>
          <div className="flex shrink-0 gap-2">
            {customized ? (
              <Button variant="ghost" size="sm" onClick={askResetToGlobal}>
                Use global settings
              </Button>
            ) : null}
            <Button
              size="sm"
              variant="secondary"
              disabled={!dirty || validationError !== null}
              onClick={() => onSave(title.id, draft)}
            >
              <Check />
              Save profile
            </Button>
            <Button size="sm" disabled={launchDisabled || validationError !== null} onClick={() => onLaunch(draft)}>
              <Play />
              Play
            </Button>
          </div>
        </div>
        {dirty ? (
          <p className="mt-1.5 text-[11px] text-muted-foreground">
            Unsaved changes are saved automatically when you press Play.
          </p>
        ) : null}
        {validationError ? (
          <p className="mt-1.5 text-[11px] text-destructive">{validationError}</p>
        ) : null}

        <div className="mt-3 rounded-md border border-border bg-card/40">
          <ProfileEditor value={draft} onChange={setDraft} variant="user" />
          <div className="border-t border-border px-4 py-2.5">
            <button
              type="button"
              onClick={() => setDevOpen(!devOpen)}
              aria-expanded={devOpen}
              className="flex w-full items-center gap-1.5 text-left text-[12px] font-medium text-foreground"
            >
              <ChevronDown className={devOpen ? "size-3.5 rotate-180" : "size-3.5"} />
              Advanced settings
            </button>
            {devOpen ? (
              <div className="-mx-4 mt-1 border-t border-border">
                <ProfileEditor value={draft} onChange={setDraft} variant="developer" />
              </div>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  );
}
