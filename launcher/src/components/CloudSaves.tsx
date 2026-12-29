import { useEffect, useRef, useState } from "react";
import { Archive, Cloud, FolderOpen, HardDrive, RefreshCw, ShieldCheck } from "lucide-react";
import type { TitleEntry } from "@/lib/types";
import { backupLocalSaves, downloadCloudSaves, getCloudSaves, getLocalSaves, openLocalSaveFolder } from "@/lib/api";
import type { CloudSaves, LocalSaves } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { saveBytes } from "@/lib/saveStorage";

const when = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

type View = "local" | "cloud";
type Props = {
  title: TitleEntry;
  forceOffline: boolean;
  identityPending: boolean;
  identityKey: string;
  profileLabel?: string;
  initialView?: View;
  onClose: () => void;
  onConnect: () => void;
};

export function CloudSavesDialog({ title, forceOffline, identityPending, identityKey, profileLabel, initialView = "local", onClose, onConnect }: Props) {
  const [view, setView] = useState<View>(initialView);
  const localScope = JSON.stringify([title.id, forceOffline, identityKey]);
  const [localResult, setLocalResult] = useState<{ scope: string; data: LocalSaves } | null>(null);
  // Do not display another owner's result even for the render before effects run.
  const local = !identityPending && localResult?.scope === localScope ? localResult.data : null;
  const [cloud, setCloud] = useState<CloudSaves | null>(null);
  const [chosen, setChosen] = useState<string[]>([]);
  const [busy, setBusy] = useState<"backup" | "open" | "download" | null>(null);
  // Prevent a second click before React has rendered the disabled button.
  const inFlight = useRef(false);
  const [notice, setNotice] = useState("");
  const [loadError, setLoadError] = useState("");
  const [reload, setReload] = useState(0);
  const [cloudReload, setCloudReload] = useState(0);

  // The default Local view makes no Xbox request, even if an account is connected.
  // Re-resolve on profile changes; native picker-only users are not guessed or mixed.
  useEffect(() => {
    setLocalResult(null);
    if (view !== "local" || identityPending) return;
    setLoadError("");
    let active = true;
    getLocalSaves(title.id, forceOffline)
      .then((result) => active && setLocalResult({ scope: localScope, data: result }))
      .catch((e) => active && setLoadError(String(e)));
    return () => { active = false; };
  }, [title.id, view, forceOffline, identityPending, profileLabel, localScope, reload]);

  useEffect(() => {
    if (view !== "cloud") return;
    setCloud(null);
    setLoadError("");
    let active = true;
    getCloudSaves(title.id)
      .then((result) => {
        if (!active) return;
        setCloud(result);
        // Replacing a local save is for the player to choose.
        setChosen(result.saves.filter((save) => !save.local_revision).map((save) => save.name));
      })
      .catch((e) => active && setLoadError(String(e)));
    return () => { active = false; };
  }, [title.id, view, cloudReload]);

  const action = async (kind: NonNullable<typeof busy>, work: () => Promise<void>) => {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(kind);
    setNotice("");
    try { await work(); }
    catch (e) { setNotice(String(e)); }
    finally { inFlight.current = false; setBusy(null); }
  };

  const backup = () => {
    if (identityPending || !local?.revision || !local.files) return;
    const { owner, revision } = local;
    void action("backup", async () => {
      const folder = await backupLocalSaves(title.id, forceOffline, owner, revision);
      setNotice(`Backup created and verified · ${folder.files} files · ${saveBytes(folder.bytes)}. Your existing saves were not changed.`);
      setReload((count) => count + 1);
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
      setNotice(folder ? `Saved. Backup: ${folder}` : "Saved.");
      setCloudReload((count) => count + 1);
    });
  };

  const selectView = (next: View) => {
    if (next === view || busy) return;
    setNotice("");
    setLoadError("");
    setView(next);
  };
  const refresh = () => {
    setNotice("");
    setLoadError("");
    if (view === "local") setReload((count) => count + 1);
    else setCloudReload((count) => count + 1);
  };

  return (
    <Dialog open onOpenChange={(open) => !open && !inFlight.current && onClose()}>
      <DialogContent showClose={!busy} className="flex max-h-[calc(100dvh-48px)] max-w-[610px] flex-col gap-4">
        <div className="pr-6">
          <DialogTitle>Save data</DialogTitle>
          <DialogDescription className="mt-1.5 truncate">{title.displayName}</DialogDescription>
        </div>
        <div className="flex items-center justify-between gap-2">
          <div className="inline-flex rounded-lg border border-border bg-black/10 p-1" aria-label="Save location">
            {([ ["local", HardDrive, "Local"], ["cloud", Cloud, "Xbox cloud"] ] as const).map(([key, Icon, text]) => (
              <button key={key} type="button" aria-pressed={view === key} disabled={!!busy} onClick={() => selectView(key)}
                className={cn("inline-flex h-8 items-center gap-2 rounded-md px-3 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-ring disabled:opacity-50", view === key ? "bg-card text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground")}>
                <Icon className="size-3.5" />{text}
              </button>
            ))}
          </div>
          <Button size="sm" variant="ghost" onClick={refresh} disabled={!!busy || (view === "local" && identityPending)}><RefreshCw />Refresh</Button>
        </div>
        <div className="min-h-0 overflow-y-auto overscroll-contain">
          {view === "local" ? (
            <div className="space-y-3">
              <div className="rounded-lg border border-border bg-card/60 p-4">
                <div className="flex items-start gap-3">
                  <div className="grid size-10 shrink-0 place-items-center rounded-lg border border-primary/20 bg-primary/10 text-primary"><HardDrive className="size-5" /></div>
                  <div className="min-w-0 flex-1">
                    <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">Profile used by Play</p>
                    <div className="mt-1 truncate text-sm font-semibold">{identityPending ? "Checking account…" : local ? profileLabel || local.profile : "Local save storage"}</div>
                    {local && <div className="mt-1 text-xs text-muted-foreground">{local.profile} · Title ID {local.titleId}</div>}
                  </div>
                  {local?.folderExists && <div className="text-right"><p className="text-lg font-semibold tabular-nums">{saveBytes(local.bytes)}</p><p className="text-[11px] text-muted-foreground">on disk</p></div>}
                </div>
                <p className="mt-3 text-xs leading-relaxed text-muted-foreground">This is the local XGameSave data for the current Play profile. A separate native Xbox sign-in may use different saves.</p>
              </div>
              {local && local.providers.length > 0 ? (
                <div className="overflow-hidden rounded-lg border border-border">
                  <div className="border-b border-border bg-card/40 px-3 py-2 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">Storage providers</div>
                  {local.providers.map((provider) => (
                    <div key={provider.name} className="flex items-center gap-3 border-b border-border px-3 py-3 last:border-0">
                      <HardDrive className="size-4 shrink-0 text-muted-foreground" />
                      <div className="min-w-0 flex-1"><p className="truncate text-xs font-medium" title={provider.name}>{provider.name === "default" ? "Default save provider" : provider.name}</p><p className="text-[11px] text-muted-foreground">{provider.files} {provider.files === 1 ? "file" : "files"}</p></div>
                      <span className="shrink-0 text-xs tabular-nums text-muted-foreground">{saveBytes(provider.bytes)}</span>
                    </div>
                  ))}
                </div>
              ) : local && <div className="rounded-lg border border-dashed border-border px-4 py-6 text-center"><p className="text-sm font-medium">No provider folders yet</p><p className="mt-1 text-xs text-muted-foreground">Play and save in the game to create local data for this profile.</p></div>}
              {local && local.providers.length > 0 && <p className="text-[11px] text-muted-foreground">File counts and disk use include old and incomplete versions, not individual game save slots.</p>}
              <div className="flex items-start gap-2 rounded-lg border border-border bg-card/30 p-3 text-xs leading-relaxed text-muted-foreground">
                <ShieldCheck className="mt-0.5 size-4 shrink-0 text-primary" />
                <p>Backups keep a verified independent copy of this profile’s save folders. No cloud account is required. Close any running game before copying. Automatic restore is not available yet.</p>
              </div>
            </div>
          ) : (
            <div>
              <p className="mb-3 text-xs leading-relaxed text-muted-foreground">Download saves from the connected Xbox profile to its local storage. Nothing is uploaded. This is separate from offline Play saves.</p>
              {cloud?.saves.map((save) => (
                <label key={save.name} className="flex items-center gap-3 border-b border-border py-3 text-xs text-muted-foreground last:border-0">
                  <input type="checkbox" disabled={!!busy} checked={chosen.includes(save.name)} onChange={(e) => setChosen(e.target.checked ? [...chosen, save.name] : chosen.filter((name) => name !== save.name))} />
                  <span className="min-w-0 flex-1"><span className="block truncate text-sm text-foreground">{save.label || save.name}</span>
                    {save.time && when.format(new Date(save.time))} · {saveBytes(save.size)}
                    {save.local_revision && ` · replaces ${save.local !== null ? when.format(new Date(save.local)) : "local save"}`}
                  </span>
                </label>
              ))}
            </div>
          )}
        </div>
        <p role="status" className="break-words text-xs leading-relaxed text-muted-foreground">
          {notice || loadError || (view === "local" ? identityPending ? "Waiting for the account request to finish…" : !local ? "Checking local saves…" : "" : !cloud ? "Loading Xbox saves…" : !cloud.account ? "Connect Xbox first." : !cloud.saves.length ? "No Xbox cloud saves." : "")}
        </p>
        <div className="flex flex-wrap items-center justify-end gap-2 border-t border-border pt-3">
          <Button variant="ghost" disabled={!!busy} onClick={onClose}>Close</Button>
          {view === "local" ? (
            <>
              {local?.backupExists && <Button variant="outline" disabled={!!busy || identityPending} onClick={() => openFolder(true)}><Archive />Open backups</Button>}
              <Button variant="outline" disabled={!!busy || identityPending || !local?.folderExists} onClick={() => openFolder()}><FolderOpen />Open folder</Button>
              <Button disabled={!!busy || identityPending || !local?.revision || !local.files} onClick={backup}><Archive />{busy === "backup" ? "Backing up…" : "Create backup"}</Button>
            </>
          ) : cloud && !cloud.account ? <Button onClick={onConnect}>Connect Xbox account</Button> : (
            <Button disabled={!!busy || !cloud || !chosen.length} onClick={download}>{busy === "download" ? "Downloading…" : `Download ${chosen.length}`}</Button>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
