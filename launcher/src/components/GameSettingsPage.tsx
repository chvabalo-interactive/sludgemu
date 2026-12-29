import { useEffect, useRef, useState } from "react";
import { ArrowLeft, Play } from "lucide-react";
import { effectiveGameProfile, inheritGameField, patchGameProfile, sameGameProfile, type GameProfile, type Profile, type TitleEntry } from "@/lib/types";
import { validateProfile } from "@/lib/args";
import { Button } from "@/components/ui/button";
import { ProfileEditor } from "@/components/ProfileEditor";
import { SettingsFooter, SettingsLayout, type SettingsArea } from "@/components/SettingsLayout";
import { settingsAreaForError } from "@/lib/settings-model";

export interface ConfirmState {
  title: string;
  message: string;
  confirmLabel: string;
  onConfirm: () => void;
}

interface GameSettingsPageProps {
  title: TitleEntry;
  savedProfile: GameProfile | undefined;
  defaults: Profile;
  launchDisabled: boolean;
  onLaunch: (draft: GameProfile) => void;
  onSave: (id: string, draft: GameProfile) => Promise<boolean>;
  onResetToGlobal: (id: string) => Promise<boolean>;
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
  const customized = !!savedProfile && Object.keys(savedProfile).length > 0;
  const [draft, setDraft] = useState<GameProfile>(() => ({ ...savedProfile }));
  const [area, setArea] = useState<SettingsArea>("display");
  const [saving, setSaving] = useState(false);
  const pendingWrite = useRef(false);
  const effective = effectiveGameProfile(defaults, draft);
  const dirty = !sameGameProfile(draft, savedProfile ?? {});
  const validationError = validateProfile(effective);
  const edit = (patch: GameProfile) => setDraft((current) => patchGameProfile(current, patch));
  const inherit = (key: keyof Profile) => setDraft((current) => inheritGameField(current, key));


  useEffect(() => {
    onDirtyChange(dirty);
    return () => onDirtyChange(false);
  }, [dirty, onDirtyChange]);

  // Keep the draft across async save completion: edits made after submission remain dirty.
  const write = async (operation: () => Promise<boolean>, after?: () => void) => {
    if (pendingWrite.current) return;
    pendingWrite.current = true;
    setSaving(true);
    try {
      if (await operation()) after?.();
    } finally {
      pendingWrite.current = false;
      setSaving(false);
    }
  };
  const askResetToGlobal = () => {
    onConfirmRequest({
      title: "Use global settings?",
      message: dirty
        ? "This discards your unsaved changes and removes the game's overrides."
        : "This removes all overrides for this game. It will follow global settings instead.",
      confirmLabel: "Use global settings",
      onConfirm: () => {
        const requested = draft;
        void write(() => onResetToGlobal(title.id), () => {
          setDraft((current) => sameGameProfile(current, requested) ? {} : current);
        });
      },
    });
  };

  const invalidArea = settingsAreaForError(validationError);
  const review = () => {
    if (!invalidArea) return;
    setArea(invalidArea);
    requestAnimationFrame(() => document.querySelector<HTMLElement>(".settings-form [aria-invalid='true']")?.focus());
  };

  return (
    <SettingsLayout
      title={title.displayName}
      description={customized ? "Game overrides take priority; all other fields follow global settings." : "This game currently uses global settings. Changing a field overrides only that setting."}
      scope="Per game"
      area={area}
      onAreaChange={setArea}
      before={
        <div className="mb-2 flex items-center justify-between gap-2">
          <Button variant="ghost" size="sm" className="-ml-2" onClick={onBack}><ArrowLeft /> Library</Button>
          {customized ? (
            <Button variant="ghost" size="sm" disabled={saving} onClick={askResetToGlobal}>Use global settings</Button>
          ) : null}
        </div>
      }
      footer={
        <SettingsFooter
          dirty={dirty}
          saving={saving}
          error={validationError}
          onFix={invalidArea ? review : undefined}
          onRevert={() => setDraft({ ...savedProfile })}
          onSave={() => void write(() => onSave(title.id, draft))}
          saveLabel="Save profile"
          help={dirty ? "Play saves this draft before launching." : undefined}
          trailing={<Button className="h-10" variant="secondary" disabled={saving || launchDisabled || validationError !== null} onClick={() => onLaunch(draft)}><Play /> Play</Button>}
        />
      }
    >
      {area === "advanced" ? (
        <>
          <div className="rounded-lg border border-border bg-background/30 px-4 py-3 text-xs leading-relaxed text-muted-foreground">
            These settings are for troubleshooting and development. Graphics diagnostics can reduce performance or affect game compatibility.
          </div>
          <ProfileEditor value={effective} onChange={edit} onPatch={edit} defaults={defaults} overrides={draft} onInherit={inherit} variant="developer" />
        </>
      ) : (
        <ProfileEditor value={effective} onChange={edit} onPatch={edit} defaults={defaults} overrides={draft} onInherit={inherit} variant="user" section={area === "system" ? "system" : "display"} />
      )}
    </SettingsLayout>
  );
}
