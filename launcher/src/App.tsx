import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { getCurrentWindow } from "@tauri-apps/api/window";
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
import type { Hotkeys, LauncherState, Profile, TitleEntry } from "@/lib/types";
import {
  addTitleFromPicker,
  getState,
  launchTitle,
  nativeXboxAvailable,
  openLogFolder,
  removeTitle,
  resetProfile,
  saveDefaults,
  saveProfile,
} from "@/lib/api";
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
  const [launching, setLaunching] = useState<TitleEntry | null>(null);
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
      setState((current) => (current ? { ...current, defaults: draft, hotkeys } : current));
    } catch (e) {
      setErrorDialog(errorText(e));
    }
  };

  const handleLaunch = async (id: string, draft: Profile, xboxSignIn = false) => {
    const entry = state?.titles.find((t) => t.id === id);
    if (!entry) return;
    if (dlss.state.phase === "installing") {
      setErrorDialog("Wait for DLSS setup to finish in Settings before launching a game.");
      return;
    }
    setLaunching(entry);
    try {
      const saved = state?.profiles[id] ?? state?.defaults;
      if (saved && !sameProfile(draft, saved)) await saveProfile(id, draft);
      let profile = account.profile;
      if (!xboxSignIn && !account.offline) {
        // A sign-in the user started is theirs to finish; a restore is only waited for. Without a verified
        // profile afterwards (no session, helper missing or failed) Play uses offline saves: the Accounts
        // page and the library notice say why.
        if (account.busy && account.busy !== "restore")
          throw new Error("Finish the account request in Accounts first.");
        profile = (await account.settled()).profile;
      }
      const mode = xboxSignIn ? (profile?.xuid ? "linked" : "native") : playMode(account.offline, profile);
      await launchTitle(id, mode);
      await getCurrentWindow().close();
    } catch (e) {
      setLaunching(null);
      setErrorDialog(errorText(e));
    }
  };

  const playTitle = (title: TitleEntry) => {
    const effective = state?.profiles[title.id] ?? state?.defaults;
    if (effective) void handleLaunch(title.id, effective);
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
                    launching={launching !== null}
                    onLaunch={(id, draft) => void handleLaunch(id, draft)}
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
                      launching={launching !== null}
                      onPlay={playTitle}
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
                        className="min-h-0 flex-1"
                        onSelect={(id) => setDialogId(id)}
                        onPlay={(id) => {
                          const t = state.titles.find((x) => x.id === id);
                          if (t) playTitle(t);
                        }}
                      />
                    )}
                  </>
                )
              ) : tab === "accounts" ? (
                <AccountsPage
                  account={account}
                  titles={state.titles}
                  launching={launching !== null}
                  onNativeLaunch={hasNativeXbox
                    ? (id) => void handleLaunch(id, state.profiles[id] ?? state.defaults, true)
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
                  launching={launching !== null}
                />
              )}
            </motion.div>
          )}
        </main>
      </div>

      <GameDialog
        title={dialogTitle}
        launching={launching !== null}
        onClose={() => setDialogId(null)}
        onPlay={playTitle}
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

      <AnimatePresence>
        {launching ? (
          <motion.div
            key="launching"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 8 }}
            transition={{ duration: 0.15 }}
            className="fixed bottom-4 right-4 z-50 flex items-center gap-2.5 rounded-md border border-border bg-popover px-3 py-2.5 shadow-xl"
          >
            <LoaderCircle className="size-4 animate-spin text-primary" />
            <div>
              <div className="text-[13px] font-medium text-foreground">Launching {launching.displayName}</div>
              <div className="text-[11px] text-muted-foreground">The launcher closes once sludgemu is running.</div>
            </div>
          </motion.div>
        ) : null}
      </AnimatePresence>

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
