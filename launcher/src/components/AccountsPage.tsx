import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeft, CircleUserRound, Gamepad2, HardDrive, LoaderCircle, RefreshCw } from "lucide-react";
import "./social.css";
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
  const nameInvalid = Boolean(name && validation);
  const canSaveName = !launching && !savingGamertag && !validation && name !== offlineGamertag;
  return (
    <div className="account-scroll min-h-0 flex-1 overflow-y-auto">
      <div className="account-page">
        <header className="account-header">
          {returnTitle && onReturn ? (
            <Button className="mb-3 max-w-full" size="sm" variant="ghost" onClick={onReturn} disabled={interactive}>
              <ArrowLeft /> <span className="truncate">Back to {returnTitle}’s saves</span>
            </Button>
          ) : null}
          <h1>Accounts</h1>
          <p role="status" className="account-current"><HardDrive size={14} aria-hidden="true" />{saveIdentity(account.offline, profile, busy, offlineGamertag)}</p>
        </header>

        <section aria-labelledby="account-connections-title">
          <h2 className="account-section-title" id="account-connections-title">Connections</h2>
          <div className="account-connections">
            <div className="account-connection">
              <span className="account-symbol"><CircleUserRound aria-hidden="true" /></span>
              <div className="account-connection-copy">
                <h3>Microsoft account</h3>
                <p>{profile?.name ? "Signed in on this PC" : busy === "restore" ? "Checking saved session…" : "Not signed in"}</p>
              </div>
              <div className="account-actions">
                <Button size="sm" disabled={disabled} onClick={() => void run("signin")}>
                  {profile?.name ? "Switch account" : "Sign in with Microsoft"}
                </Button>
                {profile?.name || error ? (
                  <Button size="sm" variant="ghost" disabled={disabled} onClick={() => void run("signout")}>
                    {profile?.name ? "Sign out" : "Clear saved session"}
                  </Button>
                ) : null}
              </div>
            </div>
            <div className="account-connection">
              {profile?.picture
                ? <img className="account-picture" src={profile.picture} alt="" />
                : <span className="account-symbol"><Gamepad2 aria-hidden="true" /></span>}
              <div className="account-connection-copy">
                <h3>{profile?.tag || "Xbox profile"}</h3>
                <p>{profile?.xuid ? "Xbox profile connected" : profile?.name ? "Connect using the same Microsoft account." : "Sign in with Microsoft first to connect your Xbox profile."}</p>
              </div>
              {profile?.name ? <div className="account-actions"><Button size="sm" variant="secondary" disabled={disabled} onClick={() => void run(profile.xuid ? "restore" : "xbox")}>
                {profile.xuid ? <><RefreshCw />Refresh profile</> : "Connect Xbox"}
              </Button></div> : null}
            </div>
            {busy || error ? (
              <div role="status" className="account-request">
                {busy ? <LoaderCircle className="size-4 shrink-0 animate-spin text-primary" aria-hidden="true" /> : null}
                <span className="min-w-0 flex-1 break-words">{error || (interactive ? "Complete sign-in in your browser, then return here." : busy === "signout" ? "Removing this session…" : "Checking account…")}</span>
                {interactive ? <Button size="sm" variant="outline" onClick={() => void cancel()}>Cancel</Button> : null}
                {error && !busy ? <Button size="sm" variant="outline" onClick={() => void run("restore")}>Check session</Button> : null}
              </div>
            ) : null}
          </div>
          <p className="account-note">Windows protects the session on this PC. Signing out here won’t sign you out of your browser.</p>
        </section>

        <section aria-labelledby="account-local-title">
          <h2 className="account-section-title" id="account-local-title">Offline play</h2>
          <div className="account-local">
            <form className="account-gamertag" onSubmit={(event) => {
              event.preventDefault();
              if (canSaveName) void saveName(name);
            }}>
              <label htmlFor="offline-gamertag">Offline gamertag</label>
              <p id="offline-gamertag-help" className="account-detail">The name games see offline. Changing it won’t move saves or achievements.</p>
              <div className="account-name-fields">
                <Input id="offline-gamertag" autoComplete="off" className="min-w-0 flex-1" value={name} placeholder="Windows username" maxLength={24}
                  disabled={launching || savingGamertag} aria-invalid={nameInvalid}
                  aria-describedby={"offline-gamertag-help offline-gamertag-limits" + (nameError || nameInvalid ? " offline-gamertag-error" : "")}
                  onChange={e => { setName(e.target.value); setNameError(null); }} />
                <Button type="submit" size="sm" variant="secondary" disabled={!canSaveName}>{savingGamertag ? "Saving…" : "Save name"}</Button>
              </div>
              <p className="account-field-hint" id="offline-gamertag-limits">{[...name].length}/12 characters · {new TextEncoder().encode(name).length}/15 UTF-8 bytes. Applies next launch.</p>
              {nameError || nameInvalid ? <p id="offline-gamertag-error" role="alert" className="mt-1 text-xs text-destructive">{nameError || validation}</p> : null}
              <Button type="button" className="account-reset" size="sm" variant="link" disabled={launching || savingGamertag || (!offlineGamertag && !name)} onClick={() => void saveName(null)}>Use Windows username</Button>
            </form>
            <div className="account-save-choice">
              <div className="flex items-start justify-between gap-3">
                <label htmlFor="offline-saves">Always use offline saves</label>
                <Switch id="offline-saves" aria-describedby="offline-saves-help" checked={account.offline} disabled={launching} onCheckedChange={account.setOffline} />
              </div>
              <p id="offline-saves-help" className="account-detail">
                {account.offline ? "Play always uses the original offline player, even when signed in." :
                  !profile?.ready ? (profile?.name ? "This profile isn’t verified. Play uses offline saves until it’s refreshed." : "With no verified account, Play already uses offline saves.") :
                  profile.xuid ? "Play uses this Xbox profile, its saves and its assigned controller. Online services require separate game authorization." :
                  "Play uses this Microsoft account’s local saves. Connect Xbox to use its gamertag and profile saves."}
              </p>
            </div>
          </div>
        </section>

        {onNativeLaunch && !account.offline ? (
          <section aria-labelledby="native-xbox-title" className="account-native">
            <h2 className="account-section-title" id="native-xbox-title">Native Xbox sign-in</h2>
            <p className="account-detail">
              Requires separate Windows authorization for the game. Not all titles are verified. {profile?.xuid
                ? "Choose the same Xbox profile shown above."
                : "Windows will ask you to select an Xbox account."}
            </p>
            {titles.length ? <div className="mt-3 flex flex-wrap items-center gap-2">
              <Select value={selected} onValueChange={setSelected}>
                <SelectTrigger aria-label="Game" className="min-w-0 max-w-[340px] flex-1 basis-[200px] text-xs"><SelectValue placeholder="Choose an authorized game" /></SelectTrigger>
                <SelectContent>{titles.map((title) => <SelectItem key={title.id} value={title.id}>{title.displayName}</SelectItem>)}</SelectContent>
              </Select>
              <Button size="sm" variant="secondary" disabled={disabled || launchDisabled || !selected} onClick={() => onNativeLaunch(selected)}>Launch with Xbox sign-in</Button>
            </div> : <p className="account-note">Add a game to your library to use this option.</p>}
          </section>
        ) : null}
      </div>
    </div>
  );
}
