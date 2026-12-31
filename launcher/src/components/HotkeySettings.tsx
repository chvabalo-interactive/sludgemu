import { HOTKEY_KEYS, type Hotkeys } from "@/lib/types";
import { UserRow } from "@/components/ProfileEditor";
import { SettingsGroup } from "@/components/SettingsLayout";
import { validateHotkeys } from "@/lib/args";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

interface HotkeySettingsProps {
  hotkeys: Hotkeys;
  onChange: (hotkeys: Hotkeys) => void;
}

const shortcuts = [["overlay", "Performance overlay"], ["settings", "In-game settings"]] as const;

export function HotkeySettings({ hotkeys, onChange }: HotkeySettingsProps) {
  const error = validateHotkeys(hotkeys);
  return (
    <SettingsGroup title="Keyboard shortcuts">
      {shortcuts.map(([id, label]) => {
        const conflict = hotkeys.overlay === hotkeys.settings;
        const invalid = conflict || !HOTKEY_KEYS.includes(hotkeys[id]);
        // A collision concerns both controls; explain it only once in the form.
        const message = invalid && (!conflict || id === "settings") ? error : null;
        return <UserRow key={id} label={label} error={message}>{(control) => (
          <Select value={hotkeys[id]} onValueChange={(key) => onChange({ ...hotkeys, [id]: key })}>
            <SelectTrigger {...control} aria-invalid={invalid || undefined} aria-label={`${label} shortcut`}><SelectValue /></SelectTrigger>
            <SelectContent>
              {HOTKEY_KEYS.map((key) => <SelectItem key={key} value={key}>{key}</SelectItem>)}
            </SelectContent>
          </Select>
        )}</UserRow>;
      })}
    </SettingsGroup>
  );
}
