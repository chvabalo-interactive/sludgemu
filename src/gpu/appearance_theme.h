#pragma once

// A global appearance preference, independent of title/profile or graphics settings.
enum class AppearanceTheme { Midnight, XboxCarbon, Molten, Arctic, Crimson,
                             MidnightTinted, XboxCarbonTinted, MoltenTinted, ArcticTinted, CrimsonTinted };

// Reads the launcher's preference once when a native UI is initialized. Missing,
// malformed and unreadable values use Midnight. Never call from the frame loop.
AppearanceTheme appearance_theme_load();
