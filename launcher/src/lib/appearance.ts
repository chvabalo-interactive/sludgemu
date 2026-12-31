export const APPEARANCE_THEMES = [
  ["midnight", "Midnight"],
  ["xbox-carbon", "Xbox Carbon"],
  ["molten", "Molten"],
  ["arctic", "Arctic"],
] as const;

export type AppearanceTheme = (typeof APPEARANCE_THEMES)[number][0];
export const DEFAULT_APPEARANCE_THEME: AppearanceTheme = "midnight";

export function isAppearanceTheme(value: unknown): value is AppearanceTheme {
  return APPEARANCE_THEMES.some(([id]) => id === value);
}
