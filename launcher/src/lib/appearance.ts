export const APPEARANCE_THEMES = [
  ["midnight", "Midnight"],
  ["xbox-carbon", "Xbox Carbon"],
  ["molten", "Molten"],
  ["arctic", "Arctic"],
  ["crimson", "Crimson"],
] as const;

export type AppearanceTheme = (typeof APPEARANCE_THEMES)[number][0];
export const DEFAULT_APPEARANCE_THEME: AppearanceTheme = "midnight";

export function isAppearanceTheme(value: unknown): value is AppearanceTheme {
  return APPEARANCE_THEMES.some(([id]) => id === value);
}

export type SurfaceStyle = "classic" | "tinted";
export type AppearancePreference = AppearanceTheme | `${AppearanceTheme}-tinted`;

export function appearancePreference(theme: AppearanceTheme, style: SurfaceStyle): AppearancePreference {
  return style === "tinted" ? `${theme}-tinted` : theme;
}

export function isAppearancePreference(value: unknown): value is AppearancePreference {
  return APPEARANCE_THEMES.some(([id]) => id === value || `${id}-tinted` === value);
}

export function splitAppearance(preference: AppearancePreference): { theme: AppearanceTheme; style: SurfaceStyle } {
  if (isAppearanceTheme(preference)) return { theme: preference, style: "classic" };
  const theme = preference.slice(0, -"-tinted".length);
  return { theme: isAppearanceTheme(theme) ? theme : DEFAULT_APPEARANCE_THEME, style: "tinted" };
}
