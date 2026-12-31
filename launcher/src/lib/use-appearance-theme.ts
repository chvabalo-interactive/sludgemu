import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { getAppearanceTheme, saveAppearanceTheme } from "./api";
import { DEFAULT_APPEARANCE_THEME, type AppearanceTheme } from "./appearance";

export function useAppearanceTheme() {
  const [theme, setTheme] = useState<AppearanceTheme>(DEFAULT_APPEARANCE_THEME);
  const [phase, setPhase] = useState<"loading" | "ready" | "saving">("loading");
  const [error, setError] = useState<string | null>(null);
  const initialRead = useRef<Promise<AppearanceTheme> | null>(null);
  const writing = useRef(false);

  useEffect(() => {
    let current = true;
    // StrictMode remounts this effect; share its pending read. Writes aren't
    // enabled until it settles, so a late startup read can't revert a new choice.
    (initialRead.current ??= getAppearanceTheme()).then(
      (stored) => { if (current) setTheme(stored); },
      () => { if (current) setError("Could not read the saved theme. Showing Midnight."); },
    ).finally(() => { if (current) setPhase("ready"); });
    return () => { current = false; };
  }, []);

  useLayoutEffect(() => {
    // Radix menus and dialogs portal to body, outside the launcher shell.
    document.documentElement.dataset.appearanceTheme = theme;
  }, [theme]);

  const choose = async (value: AppearanceTheme) => {
    if (phase !== "ready" || writing.current || (value === theme && !error)) return;
    writing.current = true;
    setPhase("saving");
    setError(null);
    try {
      await saveAppearanceTheme(value);
      setTheme(value);
    } catch (e) {
      // Don't show the new theme if the native overlay couldn't read it next launch.
      setError(`Could not save the theme: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      writing.current = false;
      setPhase("ready");
    }
  };

  return { theme, phase, error, choose };
}
