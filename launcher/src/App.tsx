import { useEffect, useMemo, useRef, useState } from "react";
import {
  CircleUserRound,
  Check,
  ChevronDown,
  FileWarning,
  FolderOpen,
  Library,
  LoaderCircle,
  Plus,
  Search,
  Settings as SettingsIcon,
  Trash2,
  X,
} from "lucide-react";
import { sameGameProfile } from "@/lib/types";
import type { GameProfile, Hotkeys, LauncherState, Profile, TitleEntry } from "@/lib/types";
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
  relinkTitleFromPicker,
  resetProfile,
  setTitleFavorite,
  saveDefaults,
  saveOfflineGamertag,
  saveProfile,
} from "@/lib/api";
import type { RuntimeSession } from "@/lib/api";
import { playMode, saveIdentity } from "@/lib/account";
import { libraryRoute, loadNavigationLayout, navigationIntent, storeNavigationLayout, type NavigationLayout } from "@/lib/navigation";
import type { PageRoute } from "@/lib/navigation";
import { useAppearanceTheme } from "@/lib/use-appearance-theme";
import { libraryTitles, replaceLibraryEntry, type LibraryFilter } from "@/lib/library";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFocusTargets,
  DialogTitle,
} from "@/components/ui/dialog";
import { Titlebar } from "@/components/Titlebar";
import { FeaturedGame } from "@/components/FeaturedGame";
import { AddGameDialog, GameDialog, ManageDialog } from "@/components/GameDialogs";
import { AchievementsDialog } from "@/components/Achievements";
import { CloudSavesDialog } from "@/components/CloudSaves";
import { GameSettingsPage } from "@/components/GameSettingsPage";
import type { ConfirmState } from "@/components/GameSettingsPage";
import { SettingsPage, useDlssSetup } from "@/components/SettingsPage";
import { AccountNotice, AccountsPage, useAccount } from "@/components/AccountsPage";
import { VirtualGrid } from "@/components/VirtualGrid";
import { SessionPanel } from "@/components/SessionPanel";

type Tab = PageRoute["tab"];
type GameView = "details" | "progress" | "saves" | "manage";
interface GameModal { id: string; view: GameView; fromDetails: boolean; savesView?: "cloud"; restoreAction?: GameView }

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export function App() {
  const [state, setState] = useState<LauncherState | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [route, setRoute] = useState<PageRoute>(libraryRoute);
  const appearance = useAppearanceTheme();
  const [navigationLayout, setNavigationLayout] = useState(loadNavigationLayout);
  const changeNavigationLayout = (layout: NavigationLayout) => {
    setNavigationLayout(layout);
    storeNavigationLayout(layout);
  };
  const { tab, editorId } = route;
  const [gameModal, setGameModal] = useState<GameModal | null>(null);
  const gameDialogOrigin = useRef<HTMLElement | null>(null);
  const [resumeSaves, setResumeSaves] = useState<GameModal | null>(null);
  const [addedTitle, setAddedTitle] = useState<string | null>(null);
  const [showAdd, setShowAdd] = useState(false);
  const [search, setSearch] = useState("");
  const [libraryFilter, setLibraryFilter] = useState<LibraryFilter>("all");
  const [libraryWriting, setLibraryWriting] = useState(false);
  const libraryWritePending = useRef(false);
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
  const [removeReturn, setRemoveReturn] = useState<GameModal | null>(null);
  const [formDirty, setFormDirty] = useState(false);
  const [savingDefaults, setSavingDefaults] = useState(false);
  const [savingGamertag, setSavingGamertag] = useState(false);
  const gamertagPending = useRef(false);
  const defaultsWritePending = useRef(false);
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
  const launchDisabled = launchActive || appearance.phase === "saving" || libraryWriting || checkingSession || sessionTerminal || sessionStatusError !== null;

  const titles = useMemo(
    () => libraryTitles(state?.titles ?? [], search, libraryFilter),
    [state, search, libraryFilter],
  );

  const editorTitle = state?.titles.find((t) => t.id === editorId) ?? null;
  const modalTitle = state?.titles.find((t) => t.id === gameModal?.id) ?? null;
  const resumeTitle = state?.titles.find((t) => t.id === resumeSaves?.id) ?? null;
  const offlineGamertag = state?.offlineGamertag ?? null;
  const playingAs = saveIdentity(account.offline, account.profile, account.busy, offlineGamertag);
  const forceOffline = playMode(account.offline, account.profile) === "offline";
  const identityPending = !account.offline && account.busy !== null;
  const identityKey = forceOffline ? "offline" : account.profile?.xuid || account.profile?.name || "profile";
  // Friends and cloud saves follow the connected Xbox account, not the
  // independent choice of which local identity to use when playing.
  const xboxPending = account.busy !== null;
  const xboxXuid = account.profile?.ready ? account.profile.xuid || null : null;
  const featuredTitle =
    !search.trim() && state && state.titles.length === 1 && titles.length === 1 ? titles[0] : null;

  const requestNav = (next: PageRoute) => {
    const intent = navigationIntent(route, next, formDirty);
    if (intent === "stay") return;
    const navigate = () => {
      setRoute(next);
      setGameModal(null);
      setResumeSaves(null);
      if (next.tab === "library" && next.editorId === null) setAddedTitle(null);
      // A discarded draft is actually unmounted. Its cleanup owns formDirty;
      // never clear the guard while the original editor is still mounted.
    };
    if (intent === "confirm") {
      setConfirmDialog({
        title: "Discard unsaved changes?",
        message: "You have unsaved changes. Leaving this page will discard them.",
        confirmLabel: "Discard changes",
        onConfirm: navigate,
      });
    } else {
      navigate();
    }
  };

  const openAdd = () => setShowAdd(true);

  const openGameView = (id: string, view: GameView, fromDetails = false) => {
    if (!fromDetails) {
      const active = document.activeElement;
      gameDialogOrigin.current = active instanceof HTMLElement && active !== document.body ? active : null;
    }
    setGameModal({ id, view, fromDetails });
  };
  const closeGameView = () => {
    setGameModal(current => current?.fromDetails
      ? { id: current.id, view: "details", fromDetails: false, restoreAction: current.view }
      : null);
  };
  const connectForSaves = () => {
    if (gameModal?.view !== "saves") return;
    setResumeSaves({ ...gameModal, savesView: "cloud" });
    setGameModal(null);
    setRoute({ tab: "accounts", editorId: null });
  };
  const returnToSaves = () => {
    if (!resumeTitle || !resumeSaves) return;
    setRoute(libraryRoute);
    setGameModal(resumeSaves);
    setResumeSaves(null);
  };

  const handleAdd = async (kind: "exe" | "folder") => {
    setAdding(true);
    setShowAdd(false);
    try {
      const entry = await addTitleFromPicker(kind);
      if (entry) {
        // Adding a title does not change settings. Merge only the library
        // entry, keeping any mounted editor and its defaults/draft intact.
        setState(current => current ? {
          ...current,
          titles: current.titles.some(t => t.id === entry.id)
            ? current.titles.map(t => t.id === entry.id ? entry : t)
            : [...current.titles, entry],
        } : current);
        setSearch("");
        setLibraryFilter("all");
        setAddedTitle(entry.displayName);
      }
    } catch (e) {
      setErrorDialog(errorText(e));
    } finally {
      setAdding(false);
    }
  };

  const writeLibraryEntry = async (operation: () => Promise<TitleEntry | null>) => {
    if (libraryWritePending.current) return;
    libraryWritePending.current = true;
    setLibraryWriting(true);
    try {
      const updated = await operation();
      if (updated) setState(current => current ? {
        ...current, titles: replaceLibraryEntry(current.titles, updated),
      } : current);
    } catch (e) {
      setErrorDialog(errorText(e));
    } finally {
      libraryWritePending.current = false;
      setLibraryWriting(false);
    }
  };

  const toggleFavorite = (title: TitleEntry) =>
    void writeLibraryEntry(() => setTitleFavorite(title.id, !title.favorite));
  const relinkTitle = (title: TitleEntry) =>
    void writeLibraryEntry(() => relinkTitleFromPicker(title.id));

  const rememberProfile = (id: string, draft: GameProfile) => {
    setState((current) => {
      if (!current) return current;
      const profiles = { ...current.profiles };
      if (Object.keys(draft).length) profiles[id] = draft;
      else delete profiles[id];
      return { ...current, profiles };
    });
  };

  const handleSaveProfile = async (id: string, draft: GameProfile) => {
    try {
      await saveProfile(id, draft);
      rememberProfile(id, draft);
      return true;
    } catch (e) {
      setErrorDialog(errorText(e));
      return false;
    }
  };

  const handleResetProfile = async (id: string) => {
    try {
      await resetProfile(id);
      rememberProfile(id, {});
      return true;
    } catch (e) {
      setErrorDialog(errorText(e));
      return false;
    }
  };

  const handleSaveDefaults = async (draft: Profile, hotkeys: Hotkeys): Promise<{ defaults: Profile; hotkeys: Hotkeys } | null> => {
    if (defaultsWritePending.current) return null;
    defaultsWritePending.current = true;
    setSavingDefaults(true);
    try {
      await saveDefaults(draft, hotkeys);
      // Native settings may normalize a saved preference. Read them back, but
      // don't overwrite a concurrently added game or changed profile.
      const loaded = await getState();
      const saved = { defaults: loaded.defaults, hotkeys: loaded.hotkeys };
      setState(current => current ? { ...current, ...saved } : loaded);
      return saved;
    } catch (e) {
      setErrorDialog(errorText(e));
      return null;
    } finally {
      defaultsWritePending.current = false;
      setSavingDefaults(false);
    }
  };

  const handleSaveGamertag = async (name: string | null) => {
    if (gamertagPending.current) throw new Error("An offline name is already being saved.");
    gamertagPending.current = true;
    setSavingGamertag(true);
    try {
      await saveOfflineGamertag(name);
      setState(current => current ? { ...current, offlineGamertag: name } : current);
    } finally {
      gamertagPending.current = false;
      setSavingGamertag(false);
    }
  };

  const handleLaunch = async (entry: TitleEntry, draft?: GameProfile, xboxSignIn = false) => {
    if (!state || launchDisabled) return;
    if (dlss.state.phase === "installing") {
      setErrorDialog("Wait for DLSS setup to finish in Settings before launching a game.");
      return;
    }
    setGameModal(null);
    setLaunchFailure(null);
    setPendingLaunch(entry);
    try {
      if (draft && !sameGameProfile(draft, state.profiles[entry.id] ?? {})) {
        await saveProfile(entry.id, draft);
        rememberProfile(entry.id, draft);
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

  const openEditor = (title: TitleEntry) => requestNav({ tab: "library", editorId: title.id });

  const handleRemove = async () => {
    if (!removeTarget) return;
    const target = removeTarget;
    setRemoveTarget(null);
    setRemoveReturn(null);
    setGameModal(null);
    try {
      await removeTitle(target.id);
      setState(current => {
        if (!current) return current;
        const profiles = { ...current.profiles };
        delete profiles[target.id];
        return { ...current, titles: current.titles.filter(t => t.id !== target.id), profiles };
      });
      setRoute(current => current.editorId === target.id ? libraryRoute : current);
    } catch (e) {
      setErrorDialog(errorText(e));
    }
  };

  const navButton = (id: Tab, label: string, Icon: typeof Library) => (
    <button
      type="button"
      aria-label={label}
      title={label}
      aria-current={tab === id ? "page" : undefined}
      onClick={() => requestNav({ tab: id, editorId: null })}
      className="launcher-nav-item"
    >
      <Icon aria-hidden="true" size={16} />
      <span>{label}</span>
    </button>
  );

  const gameCount = state?.titles.length ?? 0;
  const hasTitles = gameCount > 0;
  const libraryToolbar = hasTitles ? (
    <header className="launcher-library-toolbar">
      <div className="launcher-collection-title">
        <h1>Games</h1>
        <span aria-label={`${gameCount} ${gameCount === 1 ? "game" : "games"} in library`}>{gameCount}</span>
      </div>
      <div className="launcher-library-tools">
        <div className="launcher-filter">
          <select
            aria-label="Filter library"
            value={libraryFilter}
            onChange={e => setLibraryFilter(e.target.value as LibraryFilter)}
          >
            <option value="all">All games</option>
            <option value="recent">Recently played</option>
            <option value="favorites">Favorites</option>
          </select>
          <ChevronDown aria-hidden="true" size={14} />
        </div>
        <div className="launcher-search">
          <Search aria-hidden="true" size={15} />
          <Input type="search" placeholder="Search games" aria-label="Search titles" value={search}
            onChange={e => setSearch(e.target.value)} />
        </div>
        <Button type="button" className="launcher-add-game" variant="secondary" disabled={adding}
          aria-label="Add game" title="Add game" onClick={openAdd}>
          {adding ? <LoaderCircle aria-hidden="true" className="animate-spin" /> : <Plus aria-hidden="true" />}
          <span>Add game</span>
        </Button>
      </div>
    </header>
  ) : null;

  const navigation = (
    <nav aria-label="Launcher" className="launcher-navigation">
      {navButton("library", "Library", Library)}
      {navButton("accounts", "Accounts", CircleUserRound)}
      {navButton("settings", "Settings", SettingsIcon)}
    </nav>
  );

  return (
    <div className="launcher-shell flex h-screen flex-col overflow-hidden bg-background text-foreground" data-navigation-layout={navigationLayout}>
      <Titlebar navigation={navigationLayout === "top" ? navigation : null} />
      <div className="flex min-h-0 min-w-0 flex-1">
        {navigationLayout === "sidebar" ? (
          <aside className="launcher-sidebar">{navigation}</aside>
        ) : null}
        <main className="flex min-h-0 min-w-0 flex-1 flex-col">
          {addedTitle ? (
            <div className="flex shrink-0 items-center gap-2 border-b border-border bg-card/40 px-6 py-2 text-xs" role="status">
              <Check className="size-4 shrink-0 text-primary" aria-hidden="true" />
              <span className="min-w-0 flex-1 break-words">{addedTitle} is in your library.</span>
              {tab !== "library" || editorId !== null ? <Button size="sm" variant="secondary" onClick={() => requestNav(libraryRoute)}>View library</Button> : null}
              <Button size="icon" variant="ghost" title="Dismiss" aria-label="Dismiss" onClick={() => setAddedTitle(null)}><X /></Button>
            </div>
          ) : null}
          {session || pendingLaunch || launchFailure || sessionStatusError ? (
            <SessionPanel
              phase={session?.phase ?? (pendingLaunch ? "starting" : launchFailure ? "failed" : "unavailable")}
              titleName={sessionTitle?.displayName ?? pendingLaunch?.displayName ?? launchFailure?.titleName}
              detail={session?.detail ?? launchFailure?.detail ?? ""}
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
            <div className="launcher-state-panel" role="alert">
              <FileWarning className="launcher-state-icon" aria-hidden="true" />
              <h1>Couldn’t open the launcher data</h1>
              <p>{loadError}</p>
              <Button variant="secondary" size="sm" onClick={() => openLogFolder().catch(e => setErrorDialog(errorText(e)))}>
                <FolderOpen aria-hidden="true" />
                Open logs folder
              </Button>
            </div>
          ) : !state ? (
            <div className="flex flex-1 items-center justify-center gap-2 text-sm text-muted-foreground">
              <LoaderCircle className="size-4 animate-spin" />
              Loading library…
            </div>
          ) : (
            <div key={tab} className="flex min-h-0 flex-1 flex-col motion-safe:animate-[launcher-enter_180ms_ease-out]">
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
                    onSave={handleSaveProfile}
                    onResetToGlobal={handleResetProfile}
                    onBack={() => requestNav(libraryRoute)}
                    onDirtyChange={setFormDirty}
                    onConfirmRequest={setConfirmDialog}
                  />
                ) : featuredTitle ? (
                  <>
                    {libraryToolbar}
                    <FeaturedGame
                      title={featuredTitle}
                      launchDisabled={launchDisabled}
                      onPlay={(title) => void handleLaunch(title)}
                      onGear={openEditor}
                      onManage={(t) => openGameView(t.id, "manage")}
                      onProgress={(t) => openGameView(t.id, "progress")}
                      onSaves={(t) => openGameView(t.id, "saves")}
                      saveIdentity={playingAs}
                      favoriteBusy={libraryWriting}
                      onFavorite={toggleFavorite}
                    />
                  </>
                ) : (
                  <>
                    {libraryToolbar}
                    {state.titles.length === 0 ? (
                      <div className="launcher-state-panel">
                        <Library className="launcher-state-icon" aria-hidden="true" />
                        <h1>Add your first game</h1>
                        <p>Choose an executable or a package folder. Your game files stay where they are.</p>
                        <Button disabled={adding} onClick={openAdd}>
                          <Plus aria-hidden="true" />
                          Add game
                        </Button>
                      </div>
                    ) : titles.length === 0 ? (
                      <div className="launcher-state-panel" role="status">
                        <Search className="launcher-state-icon" aria-hidden="true" />
                        <h2>{
                          !search.trim() && libraryFilter === "recent" ? "No recently played games" :
                          !search.trim() && libraryFilter === "favorites" ? "No favorites yet" : "No matching games"
                        }</h2>
                        <p>{
                          !search.trim() && libraryFilter === "recent" ? "Play a game from your library to see it here." :
                          !search.trim() && libraryFilter === "favorites" ? "Use the star on a game to add it to Favorites." :
                          "Try a different search or filter."
                        }</p>
                        <Button variant="secondary" size="sm" onClick={() => {
                          setSearch("");
                          setLibraryFilter("all");
                        }}>Show all games</Button>
                      </div>
                    ) : (
                      <VirtualGrid
                        items={titles}
                        selectedId={gameModal?.id ?? null}
                        launchDisabled={launchDisabled}
                        favoriteBusy={libraryWriting}
                        onFavorite={toggleFavorite}
                        className="min-h-0 flex-1"
                        onSelect={(id) => openGameView(id, "details")}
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
                  offlineGamertag={offlineGamertag}
                  savingGamertag={savingGamertag}
                  onSaveGamertag={handleSaveGamertag}
                  titles={state.titles}
                  launching={launchActive}
                  launchDisabled={launchDisabled}
                  returnTitle={resumeTitle?.displayName}
                  onReturn={resumeTitle ? returnToSaves : undefined}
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
                  saving={savingDefaults}
                  onDirtyChange={setFormDirty}
                  onError={setErrorDialog}
                  dlss={dlss}
                  launching={launchActive || checkingSession || sessionStatusError !== null}
                  appearance={appearance}
                  navigationLayout={navigationLayout}
                  onNavigationLayoutChange={changeNavigationLayout}
                />
              )}
            </div>
          )}
        </main>
      </div>

      <DialogFocusTargets.Provider value={{
        origin: gameDialogOrigin,
        initialSelector: gameModal?.restoreAction ? `[data-game-action="${gameModal.restoreAction}"]` : undefined,
      }}>
      {gameModal?.view === "details" ? (
        <GameDialog
          title={modalTitle}
          launchDisabled={launchDisabled}
          onClose={closeGameView}
          onPlay={(title) => void handleLaunch(title)}
          onGear={openEditor}
          onManage={(title) => openGameView(title.id, "manage", true)}
          onProgress={(title) => openGameView(title.id, "progress", true)}
          onSaves={(title) => openGameView(title.id, "saves", true)}
          saveIdentity={playingAs}
          favoriteBusy={libraryWriting}
          onFavorite={toggleFavorite}
        />
      ) : null}
      {gameModal?.view === "manage" ? (
        <ManageDialog title={modalTitle} onClose={closeGameView} relinkBusy={libraryWriting || launchActive} onRelink={relinkTitle} onRemove={(title) => {
          setRemoveReturn(gameModal);
          setGameModal(null);
          setRemoveTarget(title);
        }} />
      ) : null}
      {gameModal?.view === "progress" ? <AchievementsDialog key={JSON.stringify([modalTitle?.id, forceOffline, identityKey, identityPending])} title={modalTitle} onClose={closeGameView}
        {...{ forceOffline, identityPending, identityKey, xboxPending, xboxXuid }} /> : null}
      {gameModal?.view === "saves" && modalTitle ? (
        <CloudSavesDialog title={modalTitle} onClose={closeGameView} onConnect={connectForSaves}
          {...{ forceOffline, identityPending, identityKey, xboxPending, xboxXuid, initialView: gameModal.savesView, profileLabel: playingAs.replace(/^Saves: /, "") }} />
      ) : null}
      </DialogFocusTargets.Provider>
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

      <Dialog open={removeTarget !== null} onOpenChange={(open) => {
        if (open) return;
        setRemoveTarget(null);
        setGameModal(removeReturn);
        setRemoveReturn(null);
      }}>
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
  );
}
