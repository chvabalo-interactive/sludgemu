import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Download, FolderOpen, LoaderCircle, Trash2 } from "lucide-react";
import type { Hotkeys, Profile } from "@/lib/types";
import { validateHotkeys, validateProfile } from "@/lib/args";
import {
  clearArtworkCache,
  dlssInstalled,
  installDlss,
  openAppDataFolder,
  openDlssTerms,
  openLogFolder,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { ProfileEditor, UserRow } from "@/components/ProfileEditor";
import { SettingsFooter, SettingsGroup, SettingsLayout, type SettingsArea } from "@/components/SettingsLayout";
import { settingsAreaForError } from "@/lib/settings-model";
import { reconcileDraft } from "@/lib/settings-draft";
import { APPEARANCE_THEMES, isAppearanceTheme } from "@/lib/appearance";
import type { useAppearanceTheme } from "@/lib/use-appearance-theme";
import type { NavigationLayout } from "@/lib/navigation";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { HotkeySettings } from "@/components/HotkeySettings";

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function sameProfile(a: Profile, b: Profile): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

type DlssState =
  | { phase: "unchecked" | "checking" | "available" | "installing" | "installed" }
  | { phase: "check-error" | "install-error"; message: string };

interface DlssSetup {
  state: DlssState;
  check: () => Promise<void>;
  install: () => Promise<void>;
}

export function useDlssSetup(active: boolean): DlssSetup {
  // Keep the request and its result alive when the user leaves Settings.
  const [state, setState] = useState<DlssState>({ phase: "unchecked" });
  const check = useCallback(async () => {
    setState({ phase: "checking" });
    try {
      setState({ phase: (await dlssInstalled()) ? "installed" : "available" });
    } catch (e) {
      setState({ phase: "check-error", message: errorText(e) });
    }
  }, []);

  useEffect(() => {
    if (active && state.phase === "unchecked") void check();
  }, [active, check, state.phase]);

  const install = async () => {
    setState({ phase: "installing" });
    try {
      await installDlss();
      setState({ phase: "installed" });
    } catch (e) {
      setState({ phase: "install-error", message: errorText(e) });
    }
  };

  return { state, check, install };
}

const DLSS_TERMS = [
  { nvidia: true, label: "NVIDIA RTX SDKs license" },
  { nvidia: false, label: "NVIDIA Streamline license" },
];

function DlssSettings({
  setup,
  launching,
  onError,
}: {
  setup: DlssSetup;
  launching: boolean;
  onError: (message: string) => void;
}) {
  const [consent, setConsent] = useState(false);
  const { state, check, install } = setup;
  const [open, setOpen] = useState(false);
  const busy = state.phase === "checking" || state.phase === "unchecked" || state.phase === "installing";
  const allowed = state.phase === "available" || state.phase === "install-error";
  const status = state.phase === "installed" ? "Installed" :
    state.phase === "installing" ? "Installing…" :
      busy ? "Checking…" : state.phase === "check-error" ? "Check failed" :
        state.phase === "install-error" ? "Install failed" : "Not installed";
  return (
    <UserRow label="NVIDIA DLSS support" description="Optional download for supported RTX GPUs. FSR is included.">
      <div className="flex items-center justify-between gap-2">
        <span role="status" className="flex items-center gap-1.5 whitespace-nowrap text-xs text-muted-foreground">
          {state.phase === "installed" ? <Check className="size-3.5 text-primary" /> :
            busy ? <LoaderCircle className="size-3.5 animate-spin" /> : <span className="size-1.5 rounded-full bg-muted-foreground" />}
          {status}
        </span>
        <Dialog open={open} onOpenChange={(next) => {
          setOpen(next);
          if (!next) setConsent(false);
        }}>
          <DialogTrigger asChild>
            <Button className="h-10 px-3" variant="secondary">
              {state.phase === "installed" ? "Licenses" : busy ? "Details" : "Set up"}
            </Button>
          </DialogTrigger>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>NVIDIA DLSS</DialogTitle>
              <DialogDescription>Optional upscaling for supported NVIDIA RTX GPUs. FidelityFX (FSR) works without this download.</DialogDescription>
            </DialogHeader>
            <div className="space-y-4 rounded-lg border border-border bg-card/60 p-4 text-sm">
              <div className="space-y-2">
                <h3 className="text-sm font-medium">License terms</h3>
                {DLSS_TERMS.map(({ nvidia, label }) => (
                  <button
                    key={label}
                    type="button"
                    className="block text-left text-primary underline underline-offset-2"
                    onClick={() => openDlssTerms(nvidia).catch((e) => onError(`Could not open the license terms: ${errorText(e)}`))}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {state.phase === "install-error" || state.phase === "check-error" ? (
                <p role="alert" className="break-words text-xs text-destructive">
                  {state.phase === "install-error" ? "Could not install DLSS: " : "Could not check the DLSS installation: "}
                  {state.message} You can still use FSR.
                </p>
              ) : null}
              {allowed ? (
                <label className="flex items-start gap-3 text-xs leading-relaxed">
                  <input type="checkbox" className="mt-0.5 size-4 shrink-0 accent-primary" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
                  I agree to the license terms above and want to download and install DLSS from NVIDIA.
                </label>
              ) : state.phase === "installed" ? (
                <p role="status" className="flex items-center gap-2 text-sm"><Check className="size-4 text-primary" /> NVIDIA DLSS installed</p>
              ) : busy ? (
                <p role="status" className="flex items-center gap-2 text-xs text-muted-foreground">
                  <LoaderCircle className="size-4 animate-spin text-primary" />
                  {state.phase === "installing" ? "Downloading and installing DLSS… Keep the launcher open." : "Checking for an existing DLSS installation…"}
                </p>
              ) : null}
            </div>
            <DialogFooter>
              <DialogClose asChild><Button variant="secondary">{state.phase === "installed" ? "Done" : "Close"}</Button></DialogClose>
              {allowed ? (
                <Button disabled={!consent || launching} onClick={() => void install()}><Download /> {state.phase === "install-error" ? "Retry DLSS install" : "Install DLSS"}</Button>
              ) : state.phase === "check-error" ? (
                <Button onClick={() => void check()}>Check again</Button>
              ) : null}
            </DialogFooter>
          </DialogContent>
        </Dialog>
      </div>
    </UserRow>
  );
}

interface SettingsPageProps {
  defaults: Profile;
  hotkeys: Hotkeys;
  onSave: (draft: Profile, shortcuts: Hotkeys) => Promise<{ defaults: Profile; hotkeys: Hotkeys } | null>;
  saving: boolean;
  onDirtyChange: (dirty: boolean) => void;
  onError: (message: string) => void;
  dlss: DlssSetup;
  launching: boolean;
  appearance: ReturnType<typeof useAppearanceTheme>;
  navigationLayout: NavigationLayout;
  onNavigationLayoutChange: (layout: NavigationLayout) => void;
}

export function SettingsPage({
  defaults,
  hotkeys,
  onSave,
  saving,
  onDirtyChange,
  onError,
  dlss,
  launching,
  appearance,
  navigationLayout,
  onNavigationLayoutChange,
}: SettingsPageProps) {
  const [draft, setDraft] = useState(defaults);
  const [area, setArea] = useState<SettingsArea>("display");
  const [clearing, setClearing] = useState(false);
  const [cacheMsg, setCacheMsg] = useState<string | null>(null);
  const [shortcuts, setShortcuts] = useState(hotkeys);
  const acknowledged = useRef({ defaults, hotkeys });
  const [pendingSnapshot, setPendingSnapshot] = useState<{ defaults: Profile; hotkeys: Hotkeys } | null>(null);
  const dirty = !sameProfile(draft, defaults) ||
    shortcuts.overlay !== hotkeys.overlay || shortcuts.settings !== hotkeys.settings;
  const validationError = validateHotkeys(shortcuts) ?? validateProfile(draft);

  useEffect(() => {
    // The local save continuation reconciles against its submitted snapshot,
    // not the old persisted baseline. Unrelated refreshes may update pristine fields.
    if (pendingSnapshot) return;
    const previous = acknowledged.current;
    acknowledged.current = { defaults, hotkeys };
    setDraft(current => reconcileDraft(current, previous.defaults, defaults));
    setShortcuts(current => reconcileDraft(current, previous.hotkeys, hotkeys));
  }, [defaults, hotkeys, pendingSnapshot]);

  const commitDraft = async () => {
    if (saving || pendingSnapshot) return;
    const submitted = { defaults: draft, hotkeys: shortcuts };
    setPendingSnapshot(submitted);
    try {
      const saved = await onSave(submitted.defaults, submitted.hotkeys);
      if (saved) {
        acknowledged.current = saved;
        setDraft(current => reconcileDraft(current, submitted.defaults, saved.defaults));
        setShortcuts(current => reconcileDraft(current, submitted.hotkeys, saved.hotkeys));
      }
    } finally {
      setPendingSnapshot(null);
    }
  };

  useEffect(() => {
    onDirtyChange(dirty);
    return () => onDirtyChange(false);
  }, [dirty, onDirtyChange]);

  const handleClearCache = () => {
    setClearing(true);
    setCacheMsg(null);
    clearArtworkCache()
      .then((count) => setCacheMsg("Cleared " + count + (count === 1 ? " cached file." : " cached files.")))
      .catch((e) => onError(errorText(e)))
      .finally(() => setClearing(false));
  };

  const invalidArea = settingsAreaForError(validationError);
  const review = () => {
    if (!invalidArea) return;
    setArea(invalidArea);
    requestAnimationFrame(() => document.querySelector<HTMLElement>(".settings-form [aria-invalid='true']")?.focus());
  };

  return (
    <SettingsLayout
      title="Settings"
      description="Defaults for your library. Individual games can override them."
      area={area}
      onAreaChange={setArea}
      maintenance
      footer={
        <SettingsFooter
          dirty={dirty}
          saving={saving || pendingSnapshot !== null}
          error={validationError}
          onFix={invalidArea ? review : undefined}
          onRevert={() => { setDraft(defaults); setShortcuts(hotkeys); }}
          onSave={() => void commitDraft()}
        />
      }
    >
      {area === "display" ? (
        <ProfileEditor value={draft} onChange={setDraft} variant="user" global section="display"
          upscalerSetup={<DlssSettings setup={dlss} launching={launching} onError={onError} />} />
      ) : area === "system" ? (
        <>
          <SettingsGroup title="Appearance">
            <UserRow label="Theme" description="Changes the launcher now and the in-game overlay on your next launch." error={appearance.error}>{(control) => (
              <Select value={appearance.theme} disabled={appearance.phase !== "ready"} onValueChange={(value) => {
                if (isAppearanceTheme(value)) void appearance.choose(value);
              }}>
                <SelectTrigger {...control} aria-label="Theme" aria-busy={appearance.phase !== "ready"}><SelectValue /></SelectTrigger>
                <SelectContent>
                  {APPEARANCE_THEMES.map(([id, name]) => <SelectItem key={id} value={id}>{name}</SelectItem>)}
                </SelectContent>
              </Select>
            )}</UserRow>
            <UserRow label="Surface style" description="Classic uses dark surfaces with colored accents. Tinted colors the entire interface.">{(control) => (
              <Select value={appearance.style} disabled={appearance.phase !== "ready"} onValueChange={(value) => {
                if (value === "classic" || value === "tinted") void appearance.chooseStyle(value);
              }}>
                <SelectTrigger {...control} aria-label="Surface style" aria-busy={appearance.phase !== "ready"}><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="classic">Classic</SelectItem>
                  <SelectItem value="tinted">Tinted</SelectItem>
                </SelectContent>
              </Select>
            )}</UserRow>
            <UserRow label="Navigation layout" description="Changes immediately, without saving game settings.">{(control) => (
              <Select value={navigationLayout} onValueChange={(value) => {
                if (value === "sidebar" || value === "top") onNavigationLayoutChange(value);
              }}>
                <SelectTrigger {...control} aria-label="Navigation layout"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="sidebar">Sidebar (left)</SelectItem>
                  <SelectItem value="top">Top bar</SelectItem>
                </SelectContent>
              </Select>
            )}</UserRow>
          </SettingsGroup>
          <ProfileEditor value={draft} onChange={setDraft} variant="user" global section="system" />
          <HotkeySettings hotkeys={shortcuts} onChange={setShortcuts} />
        </>
      ) : area === "advanced" ? (
        <ProfileEditor value={draft} onChange={setDraft} variant="developer" />
      ) : (
        <SettingsGroup title="Files & storage">
          <UserRow label="Log files" description="Runtime and diagnostic logs.">
            <Button variant="secondary" className="h-10 w-full" onClick={() => openLogFolder().catch((e) => onError(errorText(e)))}><FolderOpen /> Open logs folder</Button>
          </UserRow>
          <UserRow label="Launcher data" description="Local preferences and launcher files.">
            <Button variant="secondary" className="h-10 w-full" onClick={() => openAppDataFolder().catch((e) => onError(errorText(e)))}><FolderOpen /> Open app data</Button>
          </UserRow>
          <UserRow label="Artwork cache" description="Remove downloaded artwork. Game files and saves are untouched.">
            <Button variant="secondary" className="h-10 w-full" disabled={clearing} onClick={handleClearCache}>
              {clearing ? <LoaderCircle className="animate-spin" /> : <Trash2 />} Clear artwork cache
            </Button>
          </UserRow>
          {cacheMsg ? <p role="status" className="settings-operation-note">{cacheMsg}</p> : null}
        </SettingsGroup>
      )}
    </SettingsLayout>
  );
}
