import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Archive, Cloud, FolderOpen, HardDrive, RefreshCw, ShieldCheck } from "lucide-react";
import "./social.css";
import type { TitleEntry } from "@/lib/types";
import { backupLocalSaves, downloadCloudSaves, getCloudSaves, getLocalSaves, openLocalSaveFolder } from "@/lib/api";
import type { CloudSaves, LocalSaves } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { saveBytes } from "@/lib/saveStorage";

const when = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

function formattedDate(value: string | number | null): string | null {
  if (value === null || value === "") return null;
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? when.format(date) : null;
}

type View = "local" | "cloud";
type ScopedText = { scope: string; text: string };
const disconnected: CloudSaves = { connected: false, account: null, saves: [] };
type Props = {
  title: TitleEntry;
  forceOffline: boolean;
  identityPending: boolean;
  identityKey: string;
  xboxPending: boolean;
  xboxXuid: string | null;
  profileLabel?: string;
  initialView?: View;
  onClose: () => void;
  onConnect: () => void;
};

export function CloudSavesDialog({ title, forceOffline, identityPending, identityKey, xboxPending, xboxXuid, profileLabel, initialView = "local", onClose, onConnect }: Props) {
  const [view, setView] = useState<View>(initialView);
  const localScope = JSON.stringify(["local", title.id, forceOffline, identityKey]);
  const cloudScope = JSON.stringify(["cloud", title.id, xboxXuid]);
  const scope = view === "local" ? localScope : cloudScope;
  const pendingIdentity = view === "local" ? identityPending : xboxPending;
  const [localResult, setLocalResult] = useState<{ scope: string; data: LocalSaves } | null>(null);
  // Do not display another owner's result even for the render before effects run.
  const local = !identityPending && localResult?.scope === localScope ? localResult.data : null;
  const [cloudResult, setCloudResult] = useState<{ scope: string; data: CloudSaves; chosen: string[] } | null>(null);
  const reviewed = !xboxPending && xboxXuid && cloudResult?.scope === cloudScope ? cloudResult : null;
  const cloud = !xboxPending && !xboxXuid ? disconnected : reviewed?.data ?? null;
  const chosen = reviewed?.chosen ?? [];
  const [busy, setBusy] = useState<"backup" | "open" | "download" | null>(null);
  // Prevent a second click before React has rendered the disabled button.
  const inFlight = useRef(false);
  const [outcome, setOutcome] = useState<ScopedText | null>(null);
  const [failure, setFailure] = useState<ScopedText | null>(null);
  const notice = !pendingIdentity && outcome?.scope === scope ? outcome.text : "";
  const loadError = !pendingIdentity && failure?.scope === scope ? failure.text : "";
  const actionEpoch = useRef(0);
  // An old mutation is still in flight and must keep the close/duplicate guard.
  // Its completion message (including any backup path) belongs only to its opener.
  useLayoutEffect(() => {
    setOutcome(null);
    return () => { actionEpoch.current++; };
  }, [scope, pendingIdentity]);
  const [reload, setReload] = useState(0);
  const [cloudReload, setCloudReload] = useState(0);

  // The default Local view makes no Xbox request, even if an account is connected.
  // Re-resolve on profile changes; native picker-only users are not guessed or mixed.
  useEffect(() => {
    setLocalResult(null);
    if (view !== "local" || identityPending) return;
    setFailure(null);
    let active = true;
    getLocalSaves(title.id, forceOffline)
      .then((result) => active && setLocalResult({ scope: localScope, data: result }))
      .catch((e) => active && setFailure({ scope: localScope, text: String(e) }));
    return () => { active = false; };
  }, [title.id, view, forceOffline, identityPending, profileLabel, localScope, reload]);

  useEffect(() => {
    if (view !== "cloud") return;
    setCloudResult(null);
    setFailure(null);
    if (xboxPending || !xboxXuid) return;
    let active = true;
    getCloudSaves(title.id)
      .then((result) => {
        if (!active) return;
        if (result.account !== null && result.account !== xboxXuid) {
          setFailure({ scope: cloudScope, text: "The Xbox profile changed. Refresh your account in Accounts, then try again." });
          return;
        }
        const data = result.account === null ? disconnected : result;
        // Selection and reviewed revisions are bound to this title and XUID.
        setCloudResult({ scope: cloudScope, data, chosen: data.saves.filter(save => !save.local_revision).map(save => save.name) });
      })
      .catch((e) => active && setFailure({ scope: cloudScope, text: String(e) }));
    return () => { active = false; };
  }, [title.id, view, cloudReload, xboxPending, xboxXuid, cloudScope]);

  const action = async (kind: NonNullable<typeof busy>, work: () => Promise<string | void>) => {
    if (inFlight.current || pendingIdentity) return;
    const epoch = actionEpoch.current;
    inFlight.current = true;
    setBusy(kind);
    setOutcome(null);
    try {
      const text = await work();
      if (epoch !== actionEpoch.current) return;
      if (text) setOutcome({ scope, text });
      if (kind === "backup") setReload(count => count + 1);
      if (kind === "download") setCloudReload(count => count + 1);
    }
    catch (e) { if (epoch === actionEpoch.current) setOutcome({ scope, text: String(e) }); }
    finally { inFlight.current = false; setBusy(null); }
  };

  const backup = () => {
    if (identityPending || !local?.revision || !local.files) return;
    const { owner, revision } = local;
    void action("backup", async () => {
      const folder = await backupLocalSaves(title.id, forceOffline, owner, revision);
      return `Backup created and verified · ${folder.files} files · ${saveBytes(folder.bytes)}. Your existing saves were not changed.`;
    });
  };

  const openFolder = (backups = false) => {
    if (!local || identityPending) return;
    void action("open", () => openLocalSaveFolder(title.id, forceOffline, local.owner, backups));
  };

  const download = () => {
    if (!cloud?.account) return;
    const account = cloud.account;
    const replace: [string, string][] = cloud.saves.flatMap((s) => s.local_revision && chosen.includes(s.name) ? [[s.name, s.local_revision]] : []);
    void action("download", async () => {
      const folder = await downloadCloudSaves(title.id, account, chosen, replace);
      return folder ? `Saved. Backup: ${folder}` : "Saved.";
    });
  };

  const selectView = (next: View) => {
    if (next === view || busy) return;
    setOutcome(null);
    setFailure(null);
    setCloudResult(null);
    setView(next);
  };
  const refresh = () => {
    setOutcome(null);
    setFailure(null);
    setCloudResult(null);
    if (view === "local") setReload((count) => count + 1);
    else setCloudReload((count) => count + 1);
  };

  const localLoading = view === "local" && !local && !loadError;
  const cloudLoading = view === "cloud" && !cloud && !loadError;
  return (
    <Dialog open onOpenChange={(open) => !open && !inFlight.current && onClose()}>
      <DialogContent showClose={!busy} className="save-dialog flex max-h-[calc(100dvh-40px)] w-[calc(100%_-_24px)] max-w-[610px] flex-col gap-0 overflow-hidden p-0">
        <header className="save-header">
          <DialogTitle>Save data</DialogTitle>
          <DialogDescription className="mt-1 truncate" title={title.displayName}>{title.displayName}</DialogDescription>
        </header>
        <div className="save-toolbar">
          <div className="flex items-center gap-3" role="group" aria-label="Save location">
            {([ ["local", HardDrive, "Local"], ["cloud", Cloud, "Xbox cloud"] ] as const).map(([key, Icon, text]) => (
              <button key={key} type="button" aria-pressed={view === key} disabled={!!busy} onClick={() => selectView(key)} className="save-tab">
                <Icon className="size-3.5" aria-hidden="true" />{text}
              </button>
            ))}
          </div>
          <Button size="sm" variant="ghost" aria-label={view === "local" ? "Refresh local saves" : "Refresh Xbox cloud saves"} onClick={refresh} disabled={!!busy || pendingIdentity || (view === "cloud" && !xboxXuid)}><RefreshCw /><span className="hidden sm:inline">Refresh</span></Button>
        </div>

        <div className="save-body min-h-0 overflow-y-auto overscroll-contain">
          {loadError ? (
            <p role="alert" className="save-status"><strong>Couldn’t load {view === "local" ? "local" : "Xbox cloud"} saves.</strong>{loadError}</p>
          ) : localLoading || cloudLoading ? (
            <p role="status" className="save-status">{pendingIdentity ? "Waiting for the account request to finish…" : localLoading ? "Checking local saves…" : "Loading Xbox saves…"}</p>
          ) : view === "local" && local ? (
            <>
              <div className="save-identity">
                <div className="min-w-0">
                  <p className="save-caption">Play profile</p>
                  <h3 className="mt-1 break-words text-base font-semibold">{profileLabel || local.profile}</h3>
                  <p className="mt-1 break-words text-xs text-muted-foreground">{profileLabel && profileLabel !== local.profile ? `${local.profile} · ` : ""}Title ID {local.titleId}</p>
                </div>
                {local.folderExists && <div className="shrink-0 text-right"><p className="text-xl font-semibold tabular-nums">{saveBytes(local.bytes)}</p><p className="text-xs text-muted-foreground">on disk</p></div>}
              </div>
              <p className="account-detail">Local XGameSave data for this profile. Native Xbox sign-in may use different saves.</p>
              {local.providers.length ? (
                <>
                  <ul className="save-provider-list" aria-label="Storage providers">
                    {local.providers.map((provider) => (
                      <li key={provider.name}>
                        <HardDrive className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                        <div className="min-w-0 flex-1"><p className="break-words text-sm font-medium">{provider.name === "default" ? "Default save provider" : provider.name}</p><p className="text-xs text-muted-foreground">{provider.files} {provider.files === 1 ? "file" : "files"}</p></div>
                        <span className="shrink-0 text-xs tabular-nums text-muted-foreground">{saveBytes(provider.bytes)}</span>
                      </li>
                    ))}
                  </ul>
                  <p className="account-note">These totals include old and incomplete versions. They aren’t a count of save slots.</p>
                </>
              ) : <p className="save-status"><strong>No local saves yet</strong>Save in game to create data for this profile.</p>}
              <aside className="save-backup-note">
                <ShieldCheck className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
                <p>Close the game before backing up. Backups are verified local copies; no cloud account is needed. Automatic restore isn’t available.</p>
              </aside>
            </>
          ) : view === "cloud" && cloud ? (
            <>
              <p className="account-detail">Downloads go to the connected Xbox profile’s local storage, not to offline Play saves. Nothing is uploaded.</p>
              {!cloud.account ? <p role="status" className="save-status"><strong>No Xbox profile connected</strong>Connect a profile to see its cloud saves.</p>
              : !cloud.saves.length ? <p role="status" className="save-status"><strong>No Xbox cloud saves</strong>No saves were returned for this profile and game.</p> : (
                <ul className="save-cloud-list" aria-label="Cloud saves to download">
                  {cloud.saves.map((save) => {
                    const localDate = formattedDate(save.local);
                    return (
                      <li key={save.name}><label>
                        <input type="checkbox" disabled={!!busy} checked={chosen.includes(save.name)} onChange={(e) => {
                          const checked = e.currentTarget.checked;
                          setCloudResult(current => current?.scope === cloudScope ? { ...current, chosen: checked
                            ? [...current.chosen, save.name] : current.chosen.filter(name => name !== save.name) } : current);
                        }} />
                        <span className="min-w-0 flex-1">
                          <span className="block break-words text-sm font-medium">{save.label || save.name}</span>
                          <span className="block text-xs text-muted-foreground">{[formattedDate(save.time), saveBytes(save.size)].filter(Boolean).join(" · ")}</span>
                          {save.local_revision ? <span className="mt-1 block text-xs text-primary">{localDate ? `Replaces local save from ${localDate}` : "Replaces an existing local save"}</span> : null}
                        </span>
                      </label></li>
                    );
                  })}
                </ul>
              )}
            </>
          ) : null}
        </div>
        {notice && <p role="status" className="save-notice">{notice}</p>}

        <footer className="save-footer">
          {view === "local" ? (
            <>
              {local?.backupExists && <Button variant="outline" disabled={!!busy || identityPending} onClick={() => openFolder(true)}><Archive />Open backups</Button>}
              <Button variant="outline" disabled={!!busy || identityPending || !local?.folderExists} onClick={() => openFolder()}><FolderOpen />Open folder</Button>
              <Button disabled={!!busy || identityPending || !local?.revision || !local.files} onClick={backup}><Archive />{busy === "backup" ? "Backing up…" : "Create backup"}</Button>
            </>
          ) : cloud && !cloud.account ? <Button disabled={!!busy} onClick={onConnect}>Connect Xbox account</Button> : (
            <Button disabled={!!busy || !cloud || !chosen.length} onClick={download}>{busy === "download" ? "Downloading…" : chosen.length ? `Download ${chosen.length} ${chosen.length === 1 ? "save" : "saves"}` : "Download selected"}</Button>
          )}
        </footer>
      </DialogContent>
    </Dialog>
  );
}
