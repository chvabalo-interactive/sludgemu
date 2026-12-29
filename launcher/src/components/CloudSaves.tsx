import { useEffect, useState } from "react";
import type { TitleEntry } from "@/lib/types";
import { downloadCloudSaves, getCloudSaves } from "@/lib/api";
import type { CloudSaves } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";

const when = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

export function CloudSavesDialog({ title, onClose, onConnect }: { title: TitleEntry; onClose: () => void; onConnect: () => void }) {
  const [cloud, setCloud] = useState<CloudSaves | null>(null);
  const [chosen, setChosen] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [reload, setReload] = useState(0);

  useEffect(() => {
    setCloud(null);
    let active = true;
    getCloudSaves(title.id)
      .then((result) => {
        if (!active) return;
        setCloud(result);
        // Replacing a local save is for the player to choose.
        setChosen(result.saves.filter((save) => !save.local_revision).map((save) => save.name));
      })
      .catch((e) => active && setNotice(String(e)));
    return () => {
      active = false;
    };
  }, [title.id, reload]);

  const download = () => {
    if (!cloud?.account) return;
    const replace: [string, string][] = cloud.saves.flatMap((s) => s.local_revision && chosen.includes(s.name) ? [[s.name, s.local_revision]] : []);
    setBusy(true);
    setNotice("");
    downloadCloudSaves(title.id, cloud.account, chosen, replace)
      .then((backup) => {
        setNotice(backup ? `Saved. Backup: ${backup}` : "Saved.");
        setReload((count) => count + 1);
      })
      .catch((e) => setNotice(String(e)))
      .finally(() => setBusy(false));
  };

  return (
    <Dialog open onOpenChange={(open) => !open && !busy && onClose()}>
      <DialogContent showClose={!busy} className="flex max-h-[calc(100dvh-48px)] max-w-[560px] flex-col">
        <DialogTitle>Download Xbox saves</DialogTitle>
        <DialogDescription>
          Download {title.displayName}’s cloud saves to your Xbox profile on this PC. Nothing is uploaded.
        </DialogDescription>
        <div className="min-h-0 overflow-y-auto">
          {cloud?.saves.map((save) => (
            <label key={save.name} className="flex items-center gap-3 py-2 text-xs text-muted-foreground">
              <input
                type="checkbox"
                disabled={busy}
                checked={chosen.includes(save.name)}
                onChange={(e) =>
                  setChosen(e.target.checked ? [...chosen, save.name] : chosen.filter((name) => name !== save.name))
                }
              />
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm text-foreground">{save.label || save.name}</span>
                {save.time && when.format(new Date(save.time))} · {Math.ceil(save.size / 1024)} KB
                {save.local_revision && ` · replaces ${save.local !== null ? when.format(new Date(save.local)) : "local save"}`}
              </span>
            </label>
          ))}
        </div>
        <p role="status" className="break-words text-xs text-muted-foreground">
          {notice ||
            (!cloud
              ? "Loading…"
              : !cloud.account
                ? "Connect Xbox first."
                : !cloud.saves.length && "No Xbox cloud saves.")}
        </p>
        <div className="flex items-center justify-end gap-2">
          <Button variant="ghost" disabled={busy} onClick={onClose}>Close</Button>
          {cloud && !cloud.account ? (
            <Button onClick={onConnect}>Connect Xbox account</Button>
          ) : (
            <Button disabled={busy || !cloud || !chosen.length} onClick={download}>
              {busy ? "Downloading…" : `Download ${chosen.length}`}
            </Button>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
