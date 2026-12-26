import { useCallback, useEffect, useState } from "react";
import { Check, ChevronDown, FolderOpen, LoaderCircle } from "lucide-react";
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
import { ProfileEditor } from "@/components/ProfileEditor";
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

  return (
    <section className="mt-3 space-y-3 rounded-md border border-border bg-card/40 px-4 py-3">
      <div>
        <h3 className="text-sm font-medium">NVIDIA DLSS</h3>
        <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">
          Optional upscaling for supported NVIDIA RTX GPUs. FidelityFX (FSR) is included
          and works without this download.
        </p>
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
        {DLSS_TERMS.map(({ nvidia, label }) => (
          <button
            key={label}
            type="button"
            className="text-primary underline underline-offset-2"
            onClick={() => openDlssTerms(nvidia).catch((e) => onError(`Could not open the license terms: ${errorText(e)}`))}
          >
            {label}
          </button>
        ))}
      </div>
      {state.phase === "available" || state.phase === "install-error" ? (
        <div className="space-y-2">
          {state.phase === "install-error" ? (
            <p role="alert" className="break-words text-xs text-destructive">
              Could not install DLSS: {state.message} You can retry or keep using FidelityFX (FSR).
            </p>
          ) : null}
          <label className="flex items-start gap-2 text-xs">
            <input type="checkbox" className="mt-0.5" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
            I agree to the license terms above and want to download and install DLSS from NVIDIA.
          </label>
          <Button size="sm" disabled={!consent || launching} onClick={() => void install()}>
            {state.phase === "install-error" ? "Retry DLSS install" : "Install DLSS"}
          </Button>
        </div>
      ) : state.phase === "check-error" ? (
        <div className="space-y-2">
          <p role="alert" className="break-words text-xs text-destructive">
            Could not check the DLSS installation: {state.message} FidelityFX (FSR) is still available.
          </p>
          <Button size="sm" variant="secondary" onClick={() => void check()}>Check again</Button>
        </div>
      ) : state.phase === "installed" ? (
        <p role="status" className="flex items-center gap-2 text-xs font-medium">
          <Check className="size-4 text-primary" />
          NVIDIA DLSS installed
        </p>
      ) : (
        <p role="status" className="flex items-center gap-2 text-xs text-muted-foreground">
          <LoaderCircle className="size-4 animate-spin text-primary" />
          {state.phase === "installing"
            ? "Downloading and installing DLSS… Keep the launcher open."
            : "Checking for an existing DLSS installation…"}
        </p>
      )}
    </section>
  );
}

interface SettingsPageProps {
  defaults: Profile;
  hotkeys: Hotkeys;
  onSave: (draft: Profile, shortcuts: Hotkeys) => void;
  onDirtyChange: (dirty: boolean) => void;
  onError: (message: string) => void;
  dlss: DlssSetup;
  launching: boolean;
}

export function SettingsPage({
  defaults,
  hotkeys,
  onSave,
  onDirtyChange,
  onError,
  dlss,
  launching,
}: SettingsPageProps) {
  const [draft, setDraft] = useState(defaults);
  const [devOpen, setDevOpen] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [cacheMsg, setCacheMsg] = useState<string | null>(null);
  const [shortcuts, setShortcuts] = useState(hotkeys);
  const dirty = !sameProfile(draft, defaults) ||
    shortcuts.overlay !== hotkeys.overlay || shortcuts.settings !== hotkeys.settings;
  const validationError = validateHotkeys(shortcuts) ?? validateProfile(draft);

  useEffect(() => {
    setDraft(defaults);
    setShortcuts(hotkeys);
  }, [defaults, hotkeys]);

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

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-[880px] px-4 py-3">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-medium text-foreground">Settings</h2>
            <p className="mt-0.5 max-w-lg text-[11px] leading-relaxed text-muted-foreground">
              Shared graphics and diagnostic preferences also update when you change
              them in-game. Per-game overrides take priority.
            </p>
          </div>
          <Button size="sm" disabled={!dirty || validationError !== null} onClick={() => onSave(draft, shortcuts)}>
            <Check />
            Save settings
          </Button>
        </div>
        {validationError ? (
          <p className="mt-2 text-[11px] text-destructive">{validationError}</p>
        ) : null}

        <DlssSettings setup={dlss} launching={launching} onError={onError} />
        <HotkeySettings hotkeys={shortcuts} onChange={setShortcuts} />

        <div className="mt-3 rounded-md border border-border bg-card/40">
          <ProfileEditor value={draft} onChange={setDraft} variant="user" global />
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

        <section className="mt-3 space-y-2 rounded-md border border-border bg-card/40 px-4 py-3">
          <h3 className="text-sm font-medium">Files and support</h3>
          <div className="flex flex-wrap items-center gap-2">
            <Button variant="secondary" size="sm" onClick={() => openLogFolder().catch((e) => onError(errorText(e)))}>
              <FolderOpen />
              Open logs folder
            </Button>
            <Button variant="ghost" size="sm" onClick={() => openAppDataFolder().catch((e) => onError(errorText(e)))}>
              <FolderOpen />
              Open app data folder
            </Button>
            <Button variant="ghost" size="sm" disabled={clearing} onClick={handleClearCache}>
              {clearing ? <LoaderCircle className="animate-spin" /> : null}
              Clear cached artwork
            </Button>
            {cacheMsg ? <span role="status" className="text-[11px] text-muted-foreground">{cacheMsg}</span> : null}
          </div>
        </section>
      </div>
    </div>
  );
}
