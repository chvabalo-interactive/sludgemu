import { useEffect, useMemo, useState } from "react";
import { MotionConfig, motion } from "motion/react";
import {
  CircleUserRound,
  FolderOpen,
  Library,
  LoaderCircle,
  Plus,
  Search,
  Settings as SettingsIcon,
  Trash2,
} from "lucide-react";
import logoUrl from "../../assets/icons/sludgemu128.png";
import { gameProfileFromDefaults } from "@/lib/types";
import type { Hotkeys, LauncherState, Profile, TitleEntry } from "@/lib/types";
import {
  addTitleFromPicker,
  dismissSession,
  getSession,
  getState,
  isTerminalSession,
  launchTitle,
  nativeXboxAvailable,
  openLogFolder,
  removeTitle,
  resetProfile,
  saveDefaults,
  saveProfile,
} from "@/lib/api";
import type { RuntimeSession } from "@/lib/api";
import { playMode } from "@/lib/account";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { Titlebar } from "@/components/Titlebar";
import { FeaturedGame } from "@/components/FeaturedGame";
import { AddGameDialog, GameDialog, ManageDialog } from "@/components/GameDialogs";
import { GameSettingsPage } from "@/components/GameSettingsPage";
import type { ConfirmState } from "@/components/GameSettingsPage";
import { SettingsPage, useDlssSetup } from "@/components/SettingsPage";
import { AccountNotice, AccountsPage, useAccount } from "@/components/AccountsPage";
import { VirtualGrid } from "@/components/VirtualGrid";
import { SessionPanel } from "@/components/SessionPanel";

type Tab = "library" | "settings" | "accounts";

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function sameProfile(a: Profile, b: Profile): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export function App() {
  const [state, setState] = useState<LauncherState | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("library");
  const [editorId, setEditorId] = useState<string | null>(null);
  const [dialogId, setDialogId] = useState<string | null>(null);
  const [manageId, setManageId] = useState<string | null>(null);
  const [showAdd, setShowAdd] = useState(false);
  const [search, setSearch] = useState("");
  const [adding, setAdding] = useState(false);
  const [pendingLaunch, setPendingLaunch] = useState<TitleEntry | null>(null);
  const [launchFailure, setLaunchFailure] = useState<{ titleName: string; detail: string } | null>(null);
  const [session, setSession] = useState<RuntimeSession | null>(null);
  const [sessionRequest, setSessionRequest] = useState<{ pid: number | null }>({ pid: null });
  const [checkingSession, setCheckingSession] = useState(true);
  const [sessionStatusError, setSessionStatusError] = useState<string | null>(null);
  const [dismissingSession, setDismissingSession] = useState(false);
  const [errorDialog, setErrorDialog] = useState<string | null>(null);
  const [confirmDialog, setConfirmDialog] = useState<ConfirmState | null>(null);
  const [removeTarget, setRemoveTarget] = useState<TitleEntry | null>(null);
  const [formDirty, setFormDirty] = useState(false);
  const account = useAccount(state?.offlineSaves);
  const dlss = useDlssSetup(tab === "settings" && state !== null);
  const [hasNativeXbox, setHasNativeXbox] = useState(false);

  useEffect(() => {
    getState()
      .then((loaded) => {
        setState(loaded);
      })
      .catch((e) => setLoadError(errorText(e)));
    nativeXboxAvailable().then(setHasNativeXbox, () => setHasNativeXbox(false));
  }, []);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    let active = sessionRequest.pid !== null;
    let previous: RuntimeSession | null | undefined;

    // Rust retains terminal sessions across WebView teardown. Only keep
    // polling while a launch is known or the last snapshot is active.
    const check = async () => {
      try {
        const current = await getSession();
        if (cancelled) return;
        active = current !== null && !isTerminalSession(current.phase);
        if (previous === undefined) {
          if (current) setLaunchFailure(null);
          if (sessionRequest.pid !== null) setPendingLaunch(null);
        }
        if (
          !current ||
          !previous ||
          previous.pid !== current.pid ||
          previous.titleId !== current.titleId ||
          previous.phase !== current.phase ||
          previous.detail !== current.detail ||
          previous.exitCode !== current.exitCode
        ) {
          setSession(current);
          previous = current;
        }
        setSessionStatusError(null);
        if (active) timer = setTimeout(check, current?.phase === "running" ? 1000 : 200);
      } catch (e) {
        if (cancelled) return;
        setSessionStatusError(errorText(e));
        if (active) timer = setTimeout(check, 1000);
      } finally {
        if (!cancelled) setCheckingSession(false);
      }
    };
    void check();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [sessionRequest]);

  const checkSession = (pid: number | null = null) => {
    setCheckingSession(true);
    setSessionRequest({ pid });
  };

  const sessionTitle = session ? state?.titles.find((t) => t.id === session.titleId) : null;
  const sessionTerminal = session !== null && isTerminalSession(session.phase);
  const launchActive = pendingLaunch !== null || (session !== null && !sessionTerminal);
  const launchDisabled = launchActive || checkingSession || sessionTerminal || sessionStatusError !== null;

  const titles = useMemo(() => {
    const all = state?.titles ?? [];
    const q = search.trim().toLowerCase();
    if (!q) return all;
    return all.filter(
      (t) =>
        t.displayName.toLowerCase().includes(q) ||
        t.pathLabel.toLowerCase().includes(q) ||
        t.titleId.toLowerCase().includes(q)
    );
  }, [state, search]);

  const editorTitle = state?.titles.find((t) => t.id === editorId) ?? null;
  const dialogTitle = state?.titles.find((t) => t.id === dialogId) ?? null;
  const manageTitle = state?.titles.find((t) => t.id === manageId) ?? null;
  const featuredTitle =
    !search.trim() && state && state.titles.length === 1 ? state.titles[0] : null;

  const requestNav = (action: () => void) => {
    if (formDirty) {
      setConfirmDialog({
        title: "Discard unsaved changes?",
        message: "You have unsaved changes. Leaving this page will discard them.",
        confirmLabel: "Discard changes",
        onConfirm: () => {
          setFormDirty(false);
          action();
        },
      });
    } else {
      action();
    }
  };

  const openAdd = () => requestNav(() => setShowAdd(true));

  const refreshState = async () => {
    const loaded = await getState();
    setState(loaded);
    return loaded;
  };

  const handleAdd = async (kind: "exe" | "folder") => {
    setAdding(true);
    setShowAdd(false);
    try {
      const entry = await addTitleFromPicker(kind);
      if (entry) {
        await refreshState();
        setSearch("");
        setTab("library");
        setEditorId(null);
      }
    } catch (e) {
      setErrorDialog(errorText(e));
    } finally {
      setAdding(false);
    }
  };

  const handleSaveProfile = async (id: string, draft: Profile) => {
    try {
      await saveProfile(id, draft);
      setState((current) =>
        current ? { ...current, profiles: { ...current.profiles, [id]: draft } } : current
      );
    } catch (e) {
      setErrorDialog(errorText(e));
    }
  };

  const handleResetProfile = async (id: string) => {
    try {
      await resetProfile(id);
      setState((current) => {
        if (!current) return current;
        const profiles = { ...current.profiles };
        delete profiles[id];
        return { ...current, profiles };
      });
    } catch (e) {
      setErrorDialog(errorText(e));
    }
  };

  const handleSaveDefaults = async (draft: Profile, hotkeys: Hotkeys) => {
    try {
      await saveDefaults(draft, hotkeys);
      await refreshState();
    } catch (e) {
      setErrorDialog(errorText(e));
    }
  };

  const handleLaunch = async (entry: TitleEntry, draft?: Profile, xboxSignIn = false) => {
    if (!state || launchDisabled) return;
    if (dlss.state.phase === "installing") {
      setErrorDialog("Wait for DLSS setup to finish in Settings before launching a game.");
      return;
    }
    setDialogId(null);
    setLaunchFailure(null);
    setPendingLaunch(entry);
    try {
      if (draft && !sameProfile(draft, state.profiles[entry.id] ?? gameProfileFromDefaults(state.defaults))) {
        await saveProfile(entry.id, draft);
        setState((current) =>
          current ? { ...current, profiles: { ...current.profiles, [entry.id]: draft } } : current
        );
      }
      let profile = account.profile;
      if (!xboxSignIn && !account.offline) {
        // A sign-in the user started is theirs to finish. Wait for a restore,
        // then let Play fall back to offline saves without a verified profile.
        if (account.busy && account.busy !== "restore")
          throw new Error("Finish the account request in Accounts first.");
        profile = (await account.settled()).profile;
      }
      const mode = xboxSignIn ? (profile?.xuid ? "linked" : "native") : playMode(account.offline, profile);
      const { pid } = await launchTitle(entry.id, mode);
      checkSession(pid);
    } catch (e) {
      setPendingLaunch(null);
      setLaunchFailure({ titleName: entry.displayName, detail: errorText(e) });
      checkSession();
    }
  };

  const dismissTerminalSession = async () => {
    if (!session || !sessionTerminal || dismissingSession) return;
    setDismissingSession(true);
    try {
      await dismissSession(session.pid);
      setSession(null);
    } catch (e) {
      setErrorDialog(errorText(e));
    } finally {
      setDismissingSession(false);
    }
  };

  const openEditor = (title: TitleEntry) => {
    setDialogId(null);
    setManageId(null);
    setTab("library");
    setEditorId(title.id);
  };

  const handleRemove = async () => {
    if (!removeTarget) return;
    const target = removeTarget;
    setRemoveTarget(null);
    setManageId(null);
    setDialogId(null);
    try {
      await removeTitle(target.id);
      await refreshState();
      if (editorId === target.id) setEditorId(null);
    } catch (e) {
      setErrorDialog(errorText(e));
    }
  };

  const navButton = (id: Tab, label: string, Icon: typeof Library) => (
    <button
      type="button"
      aria-label={label}
      title={label}
      onClick={() => requestNav(() => setTab(id))}
      className={cn(
        "relative flex h-8 w-full items-center gap-2 rounded-md px-2.5 text-[13px] transition-colors max-[1180px]:justify-center max-[1180px]:px-0",
        tab === id
          ? "bg-secondary font-medium text-foreground"
          : "text-muted-foreground hover:bg-accent/60 hover:text-foreground"
      )}
    >
      {tab === id ? (
        <span className="absolute bottom-1.5 left-0 top-1.5 w-[3px] rounded-full bg-primary max-[1180px]:hidden" />
      ) : null}
      <Icon className={cn("size-4 shrink-0", tab === id && "text-primary")} />
      <span className="max-[1180px]:hidden">{label}</span>
    </button>
  );

  const hasTitles = (state?.titles.length ?? 0) > 0;

  return (
    <MotionConfig reducedMotion="user">
    <div className="flex h-screen flex-col overflow-hidden bg-background text-foreground">
      <Titlebar />
      <div className="flex min-h-0 flex-1">
        <aside className="flex w-[204px] shrink-0 select-none flex-col gap-1 border-r border-border bg-[#0f1c1e]/35 p-2 max-[1180px]:w-14 max-[1180px]:items-center">
          <div className="flex items-center gap-2.5 px-2 pb-3 pt-1.5 max-[1180px]:justify-center max-[1180px]:px-0">
            <img src={logoUrl} alt="" className="size-9 shrink-0 rounded-[10px]" draggable={false} />
            <span className="text-[15px] font-semibold tracking-tight text-foreground max-[1180px]:hidden">
              sludgemu
            </span>
          </div>
          {navButton("library", "Library", Library)}
          {navButton("accounts", "Accounts", CircleUserRound)}
          {navButton("settings", "Settings", SettingsIcon)}
          <div className="flex-1" />
          {hasTitles ? (
            <Button
              variant="secondary"
              className="w-full justify-start max-[1180px]:justify-center max-[1180px]:px-0"
              disabled={adding}
              aria-label="Add game"
              title="Add game"
              onClick={openAdd}
            >
              {adding ? <LoaderCircle className="animate-spin" /> : <Plus />}
              <span className="max-[1180px]:hidden">Add game</span>
            </Button>
          ) : null}
        </aside>

        <main className="flex min-w-0 flex-1 flex-col">
          {session || pendingLaunch || launchFailure || sessionStatusError ? (
            <SessionPanel
              phase={session?.phase ?? (pendingLaunch ? "starting" : launchFailure ? "failed" : "unavailable")}
              titleName={sessionTitle?.displayName ?? pendingLaunch?.displayName ?? launchFailure?.titleName}
              detail={session?.detail ?? (pendingLaunch ? "Preparing the game session…" : launchFailure?.detail ?? "")}
              exitCode={session?.exitCode}
              statusError={sessionStatusError}
              dismissing={dismissingSession}
              onDismiss={sessionTerminal
                ? () => void dismissTerminalSession()
                : launchFailure ? () => setLaunchFailure(null) : undefined}
              onRetry={sessionStatusError && !session && !pendingLaunch && !checkingSession ? () => checkSession() : undefined}
              onOpenLogs={launchFailure || sessionStatusError || session?.phase === "crashed" || session?.phase === "failed"
                ? () => void openLogFolder().catch((e) => setErrorDialog(errorText(e)))
                : undefined}
            />
          ) : null}
          {loadError ? (
            <div className="flex flex-1 items-center justify-center p-6">
              <div className="max-w-md text-center">
                <p className="text-sm font-medium text-destructive">Could not load the launcher data.</p>
                <p className="mt-1 break-words text-xs text-muted-foreground">{loadError}</p>
                <Button className="mt-3" variant="secondary" size="sm"
                  onClick={() => openLogFolder().catch((e) => setErrorDialog(errorText(e)))}>
                  <FolderOpen />
                  Open logs folder
                </Button>
              </div>
            </div>
          ) : !state ? (
            <div className="flex flex-1 items-center justify-center gap-2 text-sm text-muted-foreground">
              <LoaderCircle className="size-4 animate-spin" />
              Loading library…
            </div>
          ) : (
            <motion.div
              key={tab}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.15 }}
              className="flex min-h-0 flex-1 flex-col"
            >
              {tab === "library" ? (
                <AccountNotice account={account} />
              ) : null}
              {tab === "library" ? (
                editorTitle ? (
                  <GameSettingsPage
                    key={editorTitle.id}
                    title={editorTitle}
                    savedProfile={state.profiles[editorTitle.id]}
                    defaults={state.defaults}
                    launchDisabled={launchDisabled}
                    onLaunch={(draft) => void handleLaunch(editorTitle, draft)}
                    onSave={(id, draft) => void handleSaveProfile(id, draft)}
                    onResetToGlobal={(id) => void handleResetProfile(id)}
                    onBack={() => requestNav(() => setEditorId(null))}
                    onDirtyChange={setFormDirty}
                    onConfirmRequest={setConfirmDialog}
                  />
                ) : featuredTitle ? (
                  <>
                    <div className="flex h-12 shrink-0 items-center gap-3 border-b border-border px-4">
                      <h1 className="text-sm font-medium text-foreground">Library</h1>
                      <span className="rounded-full bg-secondary px-2 py-0.5 text-[11px] text-muted-foreground">
                        {state.titles.length}
                      </span>
                      <div className="relative ml-auto w-60">
                        <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
                        <Input
                          className="pl-8"
                          placeholder="Search titles"
                          aria-label="Search titles"
                          value={search}
                          onChange={(e) => setSearch(e.target.value)}
                        />
                      </div>
                    </div>
                    <FeaturedGame
                      title={featuredTitle}
                      launchDisabled={launchDisabled}
                      onPlay={(title) => void handleLaunch(title)}
                      onGear={openEditor}
                      onManage={(t) => setManageId(t.id)}
                    />
                  </>
                ) : (
                  <>
                    <div className="flex h-12 shrink-0 items-center gap-3 border-b border-border px-4">
                      <h1 className="text-sm font-medium text-foreground">Library</h1>
                      <span className="rounded-full bg-secondary px-2 py-0.5 text-[11px] text-muted-foreground">
                        {state.titles.length}
                      </span>
                      <div className="relative ml-auto w-60">
                        <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
                        <Input
                          className="pl-8"
                          placeholder="Search titles"
                          aria-label="Search titles"
                          value={search}
                          onChange={(e) => setSearch(e.target.value)}
                        />
                      </div>
                    </div>
                    {state.titles.length === 0 ? (
                      <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-2 px-6 text-center">
                        <FolderOpen className="size-10 text-muted-foreground" />
                        <p className="text-sm font-medium text-foreground">No games yet</p>
                        <p className="max-w-sm text-xs leading-relaxed text-muted-foreground">
                          Add a game executable or a package folder.
                          Nothing in the game folder is modified.
                        </p>
                        <Button className="mt-2" disabled={adding} onClick={openAdd}>
                          <Plus />
                          Add game
                        </Button>
                      </div>
                    ) : titles.length === 0 ? (
                      <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-1.5 px-6 text-center">
                        <p className="text-sm font-medium text-foreground">No games match your search.</p>
                        <p className="text-xs text-muted-foreground">Try a different search.</p>
                      </div>
                    ) : (
                      <VirtualGrid
                        items={titles}
                        selectedId={dialogId}
                        launchDisabled={launchDisabled}
                        className="min-h-0 flex-1"
                        onSelect={(id) => setDialogId(id)}
                        onPlay={(id) => {
                          const t = state.titles.find((x) => x.id === id);
                          if (t) void handleLaunch(t);
                        }}
                      />
                    )}
                  </>
                )
              ) : tab === "accounts" ? (
                <AccountsPage
                  account={account}
                  titles={state.titles}
                  launching={launchActive}
                  launchDisabled={launchDisabled}
                  onNativeLaunch={hasNativeXbox
                    ? (id) => {
                        const title = state.titles.find((t) => t.id === id);
                        if (title) void handleLaunch(title, undefined, true);
                      }
                    : undefined}
                />
              ) : (
                <SettingsPage
                  defaults={state.defaults}
                  hotkeys={state.hotkeys}
                  onSave={handleSaveDefaults}
                  onDirtyChange={setFormDirty}
                  onError={setErrorDialog}
                  dlss={dlss}
                  launching={launchActive || checkingSession || sessionStatusError !== null}
                />
              )}
            </motion.div>
          )}
        </main>
      </div>

      <GameDialog
        title={dialogTitle}
        launchDisabled={launchDisabled}
        onClose={() => setDialogId(null)}
        onPlay={(title) => void handleLaunch(title)}
        onGear={openEditor}
        onManage={(t) => setManageId(t.id)}
      />
      <ManageDialog
        title={manageTitle}
        onClose={() => setManageId(null)}
        onRemove={(t) => {
          setManageId(null);
          setRemoveTarget(t);
        }}
      />
      <AddGameDialog open={showAdd} busy={adding} onClose={() => setShowAdd(false)} onPick={(kind) => void handleAdd(kind)} />

      <Dialog open={errorDialog !== null} onOpenChange={(open) => !open && setErrorDialog(null)}>
        <DialogContent>
          <DialogTitle>Something went wrong</DialogTitle>
          <DialogDescription className="break-words">{errorDialog}</DialogDescription>
          <div className="flex justify-end">
            <DialogClose asChild>
              <Button variant="secondary">Close</Button>
            </DialogClose>
          </div>
        </DialogContent>
      </Dialog>

      <Dialog open={confirmDialog !== null} onOpenChange={(open) => !open && setConfirmDialog(null)}>
        <DialogContent>
          <DialogTitle>{confirmDialog?.title}</DialogTitle>
          <DialogDescription className="break-words">{confirmDialog?.message}</DialogDescription>
          <div className="flex justify-end gap-2">
            <DialogClose asChild>
              <Button variant="secondary">Keep editing</Button>
            </DialogClose>
            <Button
              onClick={() => {
                const action = confirmDialog?.onConfirm;
                setConfirmDialog(null);
                if (action) action();
              }}
            >
              {confirmDialog?.confirmLabel ?? "Confirm"}
            </Button>
          </div>
        </DialogContent>
      </Dialog>

      <Dialog open={removeTarget !== null} onOpenChange={(open) => !open && setRemoveTarget(null)}>
        <DialogContent>
          <DialogTitle>Remove from library?</DialogTitle>
          <DialogDescription>
            {removeTarget ? removeTarget.displayName : ""} will be removed from the launcher
            library. The game files themselves are not touched.
          </DialogDescription>
          <div className="flex justify-end gap-2">
            <DialogClose asChild>
              <Button variant="secondary">Cancel</Button>
            </DialogClose>
            <Button variant="destructive" onClick={() => void handleRemove()}>
              <Trash2 />
              Remove
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
    </MotionConfig>
  );
}
