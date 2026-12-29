import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeft, CircleUserRound, LoaderCircle, RefreshCw } from "lucide-react";
import { accountAction, cancelAccount, saveOfflineSaves } from "@/lib/api";
import type { AccountAction, AccountProfile } from "@/lib/api";
import { offlineGamertagError, profileNotice, saveIdentity } from "@/lib/account";
import type { TitleEntry } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

// Keep the request alive across tab changes. Only verified profile data reaches the webview.
interface AccountSnapshot {
  profile: AccountProfile | null;
  error: string;
}

interface AccountState extends AccountSnapshot {
  busy: AccountAction | null;
  offline: boolean;
  setOffline: (offline: boolean) => void;
  run: (action: AccountAction) => Promise<void>;
  cancel: () => Promise<void>;
  // The outcome of the request in flight, if any: Play waits for a restore rather than refusing.
  settled: () => Promise<AccountSnapshot>;
}

// `savedOffline`: the offline choice from the launcher settings, once they are loaded.
export function useAccount(savedOffline: boolean | undefined): AccountState {
  const [profile, setProfile] = useState<AccountProfile | null>(null);
  const [busy, setBusy] = useState<AccountAction | null>("restore");
  const [offline, setOfflineState] = useState(false);
  const [error, setError] = useState("");
  const pending = useRef<Promise<void> | null>(null);
  const latest = useRef<AccountSnapshot>({ profile: null, error: "" });
  useEffect(() => {
    if (savedOffline !== undefined) setOfflineState(savedOffline);
  }, [savedOffline]);
  // Remembered across launcher starts; a failure to store it leaves this session's choice in place.
  const setOffline = useCallback((next: boolean) => {
    setOfflineState(next);
    saveOfflineSaves(next).catch((e) => setError(`Offline choice not saved: ${String(e)}`));
  }, []);
  const run = useCallback((action: AccountAction) => {
    if (pending.current) return pending.current;
    setBusy(action);
    setError("");
    const request = (async () => {
      // The helper missing or failing leaves no verified profile: Play uses offline saves then.
      const next: AccountSnapshot = { profile: action === "restore" ? null : latest.current.profile, error: "" };
      try {
        const answer = await accountAction(action);
        // A declined switch leaves the existing account and its protected grant intact.
        if (!answer.error || answer.name || action === "restore") next.profile = answer;
        next.error = answer.error;
      } catch (e) {
        next.error = String(e);
      }
      latest.current = next;
      setProfile(next.profile);
      setError(next.error);
      pending.current = null;
      setBusy(null);
    })();
    pending.current = request;
    return request;
  }, []);
  const settled = useCallback(async () => {
    while (pending.current) await pending.current;
    return latest.current;
  }, []);
  useEffect(() => {
    void run("restore");
  }, [run]);
  useEffect(() => {
    if (!profile?.name || busy || error) return;
    const timer = window.setTimeout(() => void run("restore"), 45 * 60 * 1000);
    return () => window.clearTimeout(timer);
  }, [profile, busy, error, run]);
  return { profile, busy, error, offline, setOffline, run, settled,
    cancel: () => cancelAccount().catch((e) => setError(String(e))) };
}

// Above the library: a signed-in profile that could not be verified. Play still works, with offline saves.
export function AccountNotice({ account }: { account: AccountState }) {
  const text = account.busy ? "" : profileNotice(account.offline, account.profile, account.error);
  return text ? <p role="status" className="border-b border-border px-4 py-2 text-xs text-muted-foreground">{text}</p> : null;
}

interface Props {
  account: AccountState;
  titles: TitleEntry[];
  launching: boolean;
  launchDisabled: boolean;
  onNativeLaunch?: (id: string) => void;
  returnTitle?: string;
  onReturn?: () => void;
  offlineGamertag: string | null;
  savingGamertag: boolean;
  onSaveGamertag: (name: string | null) => Promise<void>;
}

export function AccountsPage({ account, titles, launching, launchDisabled, onNativeLaunch, returnTitle, onReturn, offlineGamertag, savingGamertag, onSaveGamertag }: Props) {
  const { profile, busy, error, run, cancel } = account;
  const [selected, setSelected] = useState("");
  const [name, setName] = useState(offlineGamertag ?? "");
  const [nameError, setNameError] = useState<string | null>(null);
  useEffect(() => { setName(offlineGamertag ?? ""); }, [offlineGamertag]);
  const validation = offlineGamertagError(name);
  const saveName = async (value: string | null) => {
    setNameError(null);
    try {
      await onSaveGamertag(value);
      setName(value ?? "");
    } catch (e) {
      setNameError(e instanceof Error ? e.message : String(e));
    }
  };
  const interactive = busy === "signin" || busy === "xbox";
  const disabled = !!busy || launching;
  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-[880px] space-y-5 px-6 py-6">
        <header>
          {returnTitle && onReturn ? (
            <Button className="mb-3 max-w-full" size="sm" variant="ghost" onClick={onReturn} disabled={interactive}>
              <ArrowLeft /> <span className="truncate">Back to {returnTitle}’s saves</span>
            </Button>
          ) : null}
          <h1 className="text-2xl font-semibold tracking-tight">Accounts</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Sign in with Microsoft to connect your existing Xbox profile, or keep playing offline.
          </p>
        </header>
        <div>
          <h2 className="mb-2 text-sm font-medium">Connected accounts</h2>
          <section aria-label="Connected accounts" className="launcher-surface divide-y divide-border rounded-xl border border-border bg-card/60">
          <div className="flex flex-wrap items-center gap-3 px-4 py-4">
            <CircleUserRound className="size-9 shrink-0 text-primary" />
            <div className="min-w-0 flex-1">
              <h2 className="truncate text-sm font-medium">Microsoft account</h2>
              <p className="text-xs text-muted-foreground">{profile?.name ? "Signed into sludgemu" : busy === "restore" ? "Checking saved session…" : "Not signed in"}</p>
            </div>
            <div className="flex flex-wrap justify-end gap-2">
              <Button size="sm" disabled={disabled} onClick={() => void run("signin")}>
                {profile?.name ? "Switch account" : "Sign in with Microsoft"}
              </Button>
              {profile?.name || error ? (
                <Button size="sm" variant="secondary" disabled={disabled} onClick={() => void run("signout")}>
                  {profile?.name ? "Sign out" : "Clear saved session"}
                </Button>
              ) : null}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-3 px-4 py-4">
            {profile?.picture ? <img className="size-9 rounded-full" src={profile.picture} alt="Gamerpic" /> : <CircleUserRound className="size-9 text-muted-foreground" />}
            <div className="min-w-0 flex-1">
              <h2 className="truncate text-sm font-medium">{profile?.tag || "Xbox profile"}</h2>
              <p className="mt-1 text-xs text-muted-foreground">
                {profile?.xuid ? "Connected to your Xbox profile." : "After signing in with Microsoft, connect your Xbox profile using the same account."}
              </p>
            </div>
            {profile?.name ? <Button size="sm" variant="secondary" disabled={disabled} onClick={() => void run(profile.xuid ? "restore" : "xbox")}>
              {profile.xuid ? <><RefreshCw />Refresh profile</> : "Connect Xbox"}
            </Button> : null}
          </div>
          {busy || error ? (
            <div role="status" className="flex items-center gap-3 px-4 py-3 text-xs">
              {busy ? <LoaderCircle className="size-4 animate-spin text-primary" /> : null}
              <span className="flex-1">{error || (interactive ? "Complete sign-in in your browser, then return here." : busy === "signout" ? "Removing this session…" : "Checking account…")}</span>
              {interactive ? <Button size="sm" variant="outline" onClick={() => void cancel()}>Cancel</Button> : null}
              {error && !busy ? <Button size="sm" variant="outline" onClick={() => void run("restore")}>Check session</Button> : null}
            </div>
          ) : null}
          </section>
          <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
            Windows protects your session on this PC. Signing out clears it here, not in your browser.
          </p>
        </div>
        <section aria-labelledby="play-saves-title" className="space-y-2">
          <h2 id="play-saves-title" className="text-sm font-medium">Play and saves</h2>
          <div className="launcher-surface rounded-xl border border-border bg-card/60 px-4 py-4">
            <div className="flex items-center justify-between gap-4">
              <div className="min-w-0 flex-1">
                <label htmlFor="offline-saves" className="text-sm font-medium">Always use my offline saves</label>
                <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                  {account.offline ? "Play uses the original offline player." :
                    !profile?.ready ? (profile?.name ? "Not verified: Play uses offline saves until refreshed." : "Play uses offline saves.") :
                    profile.xuid ? "Play uses this Xbox profile, its own saves and the assigned controller. Online services require separate game authorization." :
                    "Play uses separate local saves for this Microsoft account. Connect Xbox to share your gamertag and use Xbox profile saves."}
                </p>
              </div>
              <Switch id="offline-saves" checked={account.offline} disabled={launching} onCheckedChange={account.setOffline} />
            </div>
            <p className="mt-3 border-t border-border pt-3 text-xs text-muted-foreground" role="status">{saveIdentity(account.offline, profile, busy, offlineGamertag)}</p>
          </div>
        </section>
        <section aria-labelledby="offline-profile-title" className="space-y-2">
          <h2 id="offline-profile-title" className="text-sm font-medium">Offline profile</h2>
          <div className="launcher-surface space-y-3 rounded-xl border border-border bg-card/60 px-4 py-4">
            <div>
              <label htmlFor="offline-gamertag" className="text-sm font-medium">Gamertag</label>
              <p className="mt-1 text-xs leading-relaxed text-muted-foreground">Customize the name games see when playing offline. Your saves, achievements and connected Xbox account stay unchanged.</p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Input id="offline-gamertag" className="min-w-[180px] flex-1" value={name} placeholder="Windows username (automatic)" maxLength={24}
                disabled={launching || savingGamertag} aria-invalid={Boolean(name && validation)}
                onChange={e => { setName(e.target.value); setNameError(null); }} />
              <Button size="sm" disabled={launching || savingGamertag || !!validation || name === offlineGamertag} onClick={() => void saveName(name)}>{savingGamertag ? "Saving…" : "Save name"}</Button>
              <Button size="sm" variant="secondary" disabled={launching || savingGamertag || (!offlineGamertag && !name)} onClick={() => void saveName(null)}>Use Windows username</Button>
            </div>
            <p className="text-xs text-muted-foreground">{[...name].length}/12 characters · {new TextEncoder().encode(name).length}/15 UTF-8 bytes. Applies on next launch.</p>
            {nameError || (name && validation) ? <p role="alert" className="text-xs text-destructive">{nameError || validation}</p> : null}
          </div>
        </section>
        {onNativeLaunch && !account.offline ? (
          <section className="space-y-3 rounded-xl border border-border px-4 py-4">
            <h2 className="text-sm font-medium">Native Xbox sign-in</h2>
            <p className="text-xs leading-relaxed text-muted-foreground">
              Requires separate game authorization through Windows. Availability is not verified for all titles. {profile?.xuid
                ? "Windows must sign in to the same Xbox profile shown above."
                : "Windows will ask you to select an Xbox account."}
            </p>
            {titles.length ? <div className="flex flex-wrap items-center gap-3">
              <Select value={selected} onValueChange={setSelected}>
                <SelectTrigger aria-label="Game" className="min-w-[220px] flex-1 text-xs"><SelectValue placeholder="Choose an authorized game" /></SelectTrigger>
                <SelectContent>{titles.map((title) => <SelectItem key={title.id} value={title.id}>{title.displayName}</SelectItem>)}</SelectContent>
              </Select>
              <Button size="sm" variant="secondary" disabled={disabled || launchDisabled || !selected} onClick={() => onNativeLaunch(selected)}>Launch with Xbox sign-in</Button>
            </div> : <p className="text-xs text-muted-foreground">Add a game to your library to use this option.</p>}
          </section>
        ) : null}
      </div>
    </div>
  );
}
