import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { getAppearanceTheme, saveAppearanceTheme } from "./api";
import { DEFAULT_APPEARANCE_THEME, appearancePreference, splitAppearance, type AppearancePreference, type AppearanceTheme, type SurfaceStyle } from "./appearance";

export function useAppearanceTheme() {
  const [preference, setPreference] = useState<AppearancePreference>(DEFAULT_APPEARANCE_THEME);
  const [phase, setPhase] = useState<"loading" | "ready" | "saving">("loading");
  const [error, setError] = useState<string | null>(null);
  const initialRead = useRef<Promise<AppearancePreference> | null>(null);
  const writing = useRef(false);

  useEffect(() => {
    let current = true;
    // StrictMode remounts this effect; share its pending read. Writes aren't
    // enabled until it settles, so a late startup read can't revert a new choice.
    (initialRead.current ??= getAppearanceTheme()).then(
      (stored) => { if (current) setPreference(stored); },
      () => { if (current) setError("Could not read the saved theme. Showing Midnight."); },
    ).finally(() => { if (current) setPhase("ready"); });
    return () => { current = false; };
  }, []);

  useLayoutEffect(() => {
    // Radix menus and dialogs portal to body, outside the launcher shell.
    document.documentElement.dataset.appearanceTheme = preference;
  }, [preference]);

  const choosePreference = async (value: AppearancePreference) => {
    if (phase !== "ready" || writing.current || (value === preference && !error)) return;
    writing.current = true;
    setPhase("saving");
    setError(null);
    try {
      await saveAppearanceTheme(value);
      setPreference(value);
    } catch (e) {
      // Don't show the new theme if the native overlay couldn't read it next launch.
      setError(`Could not save the theme: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      writing.current = false;
      setPhase("ready");
    }
  };

  const { theme, style } = splitAppearance(preference);
  const choose = (value: AppearanceTheme) => choosePreference(appearancePreference(value, style));
  const chooseStyle = (value: SurfaceStyle) => choosePreference(appearancePreference(theme, value));
  return { theme, style, phase, error, choose, chooseStyle };
}
