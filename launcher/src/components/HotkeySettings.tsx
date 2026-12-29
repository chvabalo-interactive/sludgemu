import { HOTKEY_KEYS, type Hotkeys } from "@/lib/types";
import { UserRow } from "@/components/ProfileEditor";
import { SettingsGroup } from "@/components/SettingsLayout";
import { validateHotkeys } from "@/lib/args";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

interface HotkeySettingsProps {
  hotkeys: Hotkeys;
  onChange: (hotkeys: Hotkeys) => void;
}

const shortcuts = [
  ["overlay", "Performance overlay", "Show or hide the performance HUD without opening settings."],
  ["settings", "In-game settings", "Open or close settings without changing the HUD."],
] as const;

export function HotkeySettings({ hotkeys, onChange }: HotkeySettingsProps) {
  return (
    <SettingsGroup title="Shortcuts" description="Global hotkeys for the overlay and in-game settings.">
      {shortcuts.map(([id, label, description]) => (
        <UserRow key={id} label={label} description={description} error={validateHotkeys(hotkeys)}>
          <Select value={hotkeys[id]} onValueChange={(key) => onChange({ ...hotkeys, [id]: key })}>
            <SelectTrigger aria-label={`${label} shortcut`} aria-invalid={Boolean(validateHotkeys(hotkeys))}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {HOTKEY_KEYS.map((key) => <SelectItem key={key} value={key}>{key}</SelectItem>)}
            </SelectContent>
          </Select>
        </UserRow>
      ))}
    </SettingsGroup>
  );
}
