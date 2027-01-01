import { useId, type ReactNode } from "react";
import { OUTPUT_HEIGHTS, UPSCALE_MODES, type AchievementToastPosition, type GameProfile, type Profile } from "@/lib/types";
import { LIMITS, validateProfile } from "@/lib/args";
import { SettingsGroup } from "@/components/SettingsLayout";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

interface RowControl {
  id: string;
  "aria-describedby"?: string;
  "aria-invalid"?: true;
}

interface RowFields {
  label: string;
  description?: string;
  error?: string | null;
  onReset?: () => void;
}

export function UserRow({ label, description, error, children, onReset }: RowFields & {
  children: ReactNode | ((control: RowControl) => ReactNode);
}) {
  const id = useId();
  const linked = typeof children === "function";
  const describedBy = [description && `${id}-hint`, error && `${id}-error`].filter(Boolean).join(" ") || undefined;
  return (
    <div className="settings-row">
      <div className="settings-field">
        <div className="settings-field-heading">
          {linked ? <label htmlFor={id}>{label}</label> : <span>{label}</span>}
          {onReset && (
            <button type="button" className="settings-reset" aria-label={`Use global setting for ${label}`} onClick={onReset}>
              Reset to global
            </button>
          )}
        </div>
        {description && <p id={`${id}-hint`} className="settings-field-hint">{description}</p>}
        {error && <p id={`${id}-error`} className="settings-field-error" role="alert">{error}</p>}
      </div>
      <div className="settings-control">
        {linked ? children({ id, "aria-describedby": describedBy, "aria-invalid": error ? true : undefined }) : children}
      </div>
    </div>
  );
}

type Choices = readonly (readonly [string, string])[];

function ChoiceRow({ options, value, onChange, ...row }: RowFields & {
  options: Choices;
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <UserRow {...row}>{(control) => (
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger {...control} aria-label={row.label}><SelectValue /></SelectTrigger>
        <SelectContent>
          {options.map(([key, name]) => <SelectItem key={key} value={key}>{name}</SelectItem>)}
        </SelectContent>
      </Select>
    )}</UserRow>
  );
}

function ToggleRow({ checked, onCheckedChange, ...row }: RowFields & {
  checked: boolean; onCheckedChange: (checked: boolean) => void;
}) {
  return (
    <UserRow {...row}>{(control) => (
      <Switch {...control} checked={checked} onCheckedChange={onCheckedChange} aria-label={row.label} />
    )}</UserRow>
  );
}

type OptionValue = boolean | number;
function PreferenceRow<T extends OptionValue>({ inheritLabel, value, options, onChange, ...row }: RowFields & {
  inheritLabel: string; value: T | null; options: readonly (readonly [T, string])[]; onChange: (value: T | null) => void;
}) {
  return <ChoiceRow {...row} value={value === null ? "inherit" : String(value)}
    options={[["inherit", inheritLabel], ...options.map(([option, name]) => [String(option), name] as const)]}
    onChange={(key) => onChange(options.find(([option]) => String(option) === key)?.[0] ?? null)} />;
}

const FULLSCREEN_CHOICES = [[false, "Windowed"], [true, "Borderless fullscreen"]] as const;
const VSYNC_CHOICES = [[true, "On"], [false, "Off"]] as const;
const OUTPUT_CHOICES = OUTPUT_HEIGHTS.map((height) => [height, height === 0 ? "Match window" : `${height}p`] as const);
const MODE_CHOICES = UPSCALE_MODES.map((name, mode) => [mode, name] as const);
const TRISTATE = [["inherit", "Runtime default"], ["on", "On"], ["off", "Off"]] as const;
const NOTIFICATION_POSITIONS = [
  ["4", "Top left"], ["3", "Top center"], ["5", "Top right"],
  ["1", "Bottom left"], ["0", "Bottom center"], ["2", "Bottom right"],
] as const;
const TOAST_POSITIONS = [["default", "Game default"], ...NOTIFICATION_POSITIONS] as const;

export type EditorVariant = "user" | "developer" | "full";

interface EditorProps {
  value: Profile;
  onChange: (next: Profile) => void;
  variant?: EditorVariant;
  global?: boolean;
  section?: "display" | "system";
  upscalerSetup?: ReactNode;
  onPatch?: (patch: GameProfile) => void;
  overrides?: GameProfile;
  defaults?: Profile;
  onInherit?: (key: keyof Profile) => void;
}

export function ProfileEditor({ value, onChange, variant = "full", global = false, section, upscalerSetup, onPatch, overrides, defaults, onInherit }: EditorProps) {
  const inheritLabel = global ? "Built-in default" : "Use global setting";
  function globalChoice<T,>(current: T | null | undefined, options: readonly (readonly [T, string])[]) {
    const name = options.find(([option]) => option === current)?.[1];
    return !global && name ? `Global · ${name}` : inheritLabel;
  }
  const reset = (key: keyof Profile) => onInherit && overrides && Object.hasOwn(overrides, key) ? () => onInherit(key) : undefined;
  const set = (patch: GameProfile) => onPatch ? onPatch(patch) : onChange({ ...value, ...patch });
  const num = (raw: string) => {
    const n = Number.parseInt(raw, 10);
    return Number.isNaN(n) ? 0 : n;
  };
  const showUser = variant === "user" || variant === "full";
  const showDeveloper = variant === "developer" || variant === "full";
  const validationError = validateProfile(value);
  const fieldError = (pattern: RegExp) => validationError && pattern.test(validationError) ? validationError : null;

  return (
    <>
      {showUser && section !== "system" && <>
        <SettingsGroup title="Display">
          <PreferenceRow label="Output resolution" description="Changes the output size, not the game's internal resolution."
            error={fieldError(/output resolution/i)} inheritLabel={globalChoice(defaults?.outputHeight, OUTPUT_CHOICES)}
            value={value.outputHeight} options={OUTPUT_CHOICES} onChange={(outputHeight) => set({ outputHeight })} />
          <PreferenceRow label="Window mode" error={fieldError(/fullscreen/i)}
            inheritLabel={globalChoice(defaults?.fullscreen, FULLSCREEN_CHOICES)}
            value={value.fullscreen} options={FULLSCREEN_CHOICES} onChange={(fullscreen) => set({ fullscreen })} />
          <PreferenceRow label="VSync" description="Match presentation to the display's refresh cycle to prevent tearing."
            error={fieldError(/vsync/i)} inheritLabel={globalChoice(defaults?.vsync, VSYNC_CHOICES)}
            value={value.vsync} options={VSYNC_CHOICES} onChange={(vsync) => set({ vsync })} />
        </SettingsGroup>
        <SettingsGroup title="Upscaling" description="Quality modes apply when the game supports the selected render size.">
          <ChoiceRow label="Upscaling method" description={global
            ? "With no saved preference, the runtime tries DLSS Quality, then FSR."
            : "DLSS support is installed from global settings."}
            value={value.upscaler} error={fieldError(/Unknown upscaler/)}
            options={[["auto", global ? "Use saved preference" : globalChoice(defaults?.upscaler, [["dlss", "DLSS"], ["fsr", "FSR"]])],
              ["dlss", "DLSS"], ["fsr", "FidelityFX (FSR)"]]} onChange={(upscaler) => set({ upscaler: upscaler as Profile["upscaler"] })} />
          <PreferenceRow label="DLSS mode" inheritLabel={globalChoice(defaults?.dlssMode, MODE_CHOICES)}
            error={value.dlssMode !== null && !MODE_CHOICES.some(([n]) => n === value.dlssMode) ? fieldError(/upscaling mode/i) : null}
            value={value.dlssMode} options={MODE_CHOICES} onChange={(dlssMode) => set({ dlssMode })} />
          <PreferenceRow label="FSR mode" inheritLabel={globalChoice(defaults?.fsrMode, MODE_CHOICES)}
            error={value.fsrMode !== null && !MODE_CHOICES.some(([n]) => n === value.fsrMode) ? fieldError(/upscaling mode/i) : null}
            value={value.fsrMode} options={MODE_CHOICES} onChange={(fsrMode) => set({ fsrMode })} />
          {upscalerSetup}
        </SettingsGroup>
        <SettingsGroup title="Shaders">
          <ToggleRow label="Prepare shaders before launching" description="Compile previously seen pipelines before the game opens."
            onReset={reset("noWarmPipelines")} checked={!value.noWarmPipelines} onCheckedChange={(checked) => set({ noWarmPipelines: !checked })} />
          <ChoiceRow label="Shader cache" description="Keep compiled shaders between launches."
            onReset={reset("shaderCache")} value={value.shaderCache} error={fieldError(/Shader cache/i)}
            options={TRISTATE} onChange={(shaderCache) => set({ shaderCache: shaderCache as Profile["shaderCache"] })} />
        </SettingsGroup>
      </>}
      {showUser && section !== "display" && <>
        <SettingsGroup title="Console & network">
          <ChoiceRow label="Console model" description="Auto-detect chooses a profile for this PC."
            onReset={reset("model")} value={value.model} error={fieldError(/console model/i)}
            options={[["auto", "Auto-detect"], ["series-x", "Series X"], ["series-s", "Series S"]]}
            onChange={(model) => set({ model: model as Profile["model"] })} />
          <UserRow label="Preferred LAN port" description="Leave blank for automatic selection. Use separate ports for multiple instances if the game supports it."
            error={fieldError(/automatic UDP port/)} onReset={reset("lanPort")}>{(control) => (
            <Input {...control} type="number" min={1024} max={65535} step={1} placeholder="Automatic"
              aria-label="Preferred LAN port" value={value.lanPort || ""} onChange={(e) => set({ lanPort: Number(e.target.value) })} />
          )}</UserRow>
        </SettingsGroup>
        <SettingsGroup title="Local play">
          <ToggleRow label="Keyboard and mouse" description="Uses native input when available; otherwise the keyboard acts as a controller. Alt+Tab releases the mouse."
            onReset={reset("kbm")} checked={value.kbm} onCheckedChange={(kbm) => set({ kbm })} />
          <ChoiceRow label="Local players" description="Connect controllers in player order. With guests, player 1 uses the keyboard. Xbox sign-in manages its own users."
            onReset={reset("localPlayers")} value={String(value.localPlayers)} error={fieldError(/local players/i)}
            options={[["1", "1 · Shared input"], ["2", "2 local players"], ["3", "3 local players"], ["4", "4 local players"]]}
            onChange={(n) => set({ localPlayers: Number(n) })} />
        </SettingsGroup>
        <SettingsGroup title={global ? "Overlay & notifications" : "Overlay"}>
          <ChoiceRow label="In-game overlay" description="Controls whether the performance overlay is visible at startup."
            onReset={reset("overlay")} value={value.overlay} error={fieldError(/overlay setting/i)}
            options={[["inherit", "Runtime default"], ["on", "Show at startup"], ["off", "Hide at startup"]]}
            onChange={(overlay) => set({ overlay: overlay as Profile["overlay"] })} />
          {global && <ChoiceRow label="Achievement toast position" description="Game default lets the title choose, usually bottom center."
            value={value.achievementToastPosition == null ? "default" : String(value.achievementToastPosition)}
            error={fieldError(/achievement toast position/i)} options={TOAST_POSITIONS}
            onChange={(v) => onChange({ ...value, achievementToastPosition: v === "default" ? null : Number(v) as AchievementToastPosition })} />}
          {global && <ChoiceRow label="Shader compilation position" description="Where the in-game “Compiling shaders” notice appears."
            value={String(value.shaderNoticePosition ?? 3)}
            error={fieldError(/shader compilation position/i)} options={NOTIFICATION_POSITIONS}
            onChange={(v) => onChange({ ...value, shaderNoticePosition: Number(v) as AchievementToastPosition })} />}
        </SettingsGroup>
      </>}
      {showDeveloper && <>
        <SettingsGroup title="Logs & startup">
          <ChoiceRow label="Log level" value={value.logLevel} onReset={reset("logLevel")} error={fieldError(/log level/i)}
            options={[["trace", "Trace"], ["debug", "Debug"], ["info", "Info"], ["warn", "Warnings"], ["error", "Errors"]]}
            onChange={(logLevel) => set({ logLevel: logLevel as Profile["logLevel"] })} />
          <ChoiceRow label="Shader backend" value={value.shaderBackend} onReset={reset("shaderBackend")} error={fieldError(/shader backend/i)}
            options={[["inherit", "Runtime default"], ["dxil", "DXIL"], ["hlsl", "HLSL"]]}
            onChange={(shaderBackend) => set({ shaderBackend: shaderBackend as Profile["shaderBackend"] })} />
          <ToggleRow label="Log console window" description="Open runtime logs in a separate console."
            onReset={reset("console")} checked={value.console} onCheckedChange={(checked) => set({ console: checked })} />
          <ToggleRow label="Frame statistics log" description="Record FPS and the longest frame interval each second."
            onReset={reset("frameStats")} checked={value.frameStats} onCheckedChange={(checked) => set({ frameStats: checked })} />
          <UserRow label="Title arguments" description="Passed directly to the game, not to the launcher."
            onReset={reset("titleArgs")} error={fieldError(/^Title arguments/)}>{(control) => (
            <Input {...control} className="font-mono text-xs placeholder:font-sans" placeholder="Optional arguments"
              maxLength={LIMITS.titleArgs} value={value.titleArgs} onChange={(e) => set({ titleArgs: e.target.value })} />
          )}</UserRow>
        </SettingsGroup>
        <SettingsGroup title="GPU diagnostics" description="These checks can reduce performance or affect compatibility.">
          <ToggleRow label="D3D12 debug layer" description="Validate graphics calls and collect diagnostic reports."
            onReset={reset("gpuDebug")} checked={value.gpuDebug} onCheckedChange={(checked) => set({ gpuDebug: checked })} />
          <ToggleRow label="Device removal reports" description="Collect GPU crash details without enabling the debug layer."
            onReset={reset("gpuDred")} checked={value.gpuDred} onCheckedChange={(checked) => set({ gpuDred: checked })} />
          <ToggleRow label="Serialize GPU submissions" description="Wait for each submission to finish. Significantly slower."
            onReset={reset("gpuSerialize")} checked={value.gpuSerialize} onCheckedChange={(checked) => set({ gpuSerialize: checked })} />
          <ToggleRow label="WARP software renderer" description="Use the CPU in place of the GPU. Very slow."
            onReset={reset("gpuWarp")} checked={value.gpuWarp} onCheckedChange={(checked) => set({ gpuWarp: checked })} />
          <ToggleRow label="Validate DXIL output" description="Check translated shaders for invalid DXIL."
            onReset={reset("dxilValidate")} checked={value.dxilValidate} onCheckedChange={(checked) => set({ dxilValidate: checked })} />
        </SettingsGroup>
        <SettingsGroup title="Capture & tracing">
          <ToggleRow label="Capture a frame with F9" description="Capture rendering passes from the next frame."
            onReset={reset("frameDump")} checked={value.frameDump} onCheckedChange={(checked) => set({ frameDump: checked })} />
          <UserRow label="Timed frame capture" description="Seconds after launch. Set to 0 to disable the timed capture."
            onReset={reset("frameDumpAt")} error={fieldError(/^Frame dump-at/)}>{(control) => (
            <Input {...control} type="number" min={0} max={LIMITS.frameDumpAtMax}
              value={value.frameDumpAt} onChange={(e) => set({ frameDumpAt: num(e.target.value) })} />
          )}</UserRow>
          <ToggleRow label="Break on unimplemented imports" description="Pause in the debugger when the game calls an unimplemented import."
            onReset={reset("breakOnStub")} checked={value.breakOnStub} onCheckedChange={(checked) => set({ breakOnStub: checked })} />
          <ToggleRow label="CPU profiling report" description="Write a report of CPU activity."
            onReset={reset("profile")} checked={value.profile} onCheckedChange={(checked) => set({ profile: checked })} />
          <UserRow label="Thread dump interval" description="Seconds between thread dumps. Set to 0 to disable."
            onReset={reset("dumpThreadsAfter")} error={fieldError(/^Dump-threads/)}>{(control) => (
            <Input {...control} type="number" min={0} max={LIMITS.dumpThreadsAfterMax}
              value={value.dumpThreadsAfter} onChange={(e) => set({ dumpThreadsAfter: num(e.target.value) })} />
          )}</UserRow>
          <UserRow label="Watch writes" description="Address to monitor for writes. Set to 0 to disable."
            onReset={reset("watchWrite")} error={fieldError(/^Watch-write/)}>{(control) => (
            <Input {...control} className="font-mono text-xs" placeholder="module.dll+0xRVA" maxLength={LIMITS.watchWrite}
              value={value.watchWrite} onChange={(e) => set({ watchWrite: e.target.value })} />
          )}</UserRow>
          <UserRow label="Trace execution" description="Address to trace. Set to 0 to disable."
            onReset={reset("traceExec")} error={fieldError(/^Trace-exec/)}>{(control) => (
            <Input {...control} className="font-mono text-xs" placeholder="0xADDR" maxLength={LIMITS.traceExec}
              value={value.traceExec} onChange={(e) => set({ traceExec: e.target.value })} />
          )}</UserRow>
        </SettingsGroup>
      </>}
    </>
  );
}
