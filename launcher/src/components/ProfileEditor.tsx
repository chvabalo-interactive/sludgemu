import { useId, type ReactNode } from "react";
import { OUTPUT_HEIGHTS, UPSCALE_MODES, type AchievementToastPosition, type GameProfile, type Profile } from "@/lib/types";
import { LIMITS, validateProfile } from "@/lib/args";
import { SettingsGroup } from "@/components/SettingsLayout";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

interface SectionProps {
  title: string;
  children: ReactNode;
}

function Section({ title, children }: SectionProps) {
  return (
    <SettingsGroup title={title}>
      <div className="space-y-4 p-5">{children}</div>
    </SettingsGroup>
  );
}

interface ToggleRowProps {
  label: string;
  description: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  source?: ReactNode;
}

function ToggleRow({ label, description, checked, onCheckedChange, source }: ToggleRowProps) {
  const descriptionId = useId();
  return (
    <div className="flex min-h-[56px] items-center justify-between gap-3 rounded-lg bg-background/25 px-3 py-2">
      <div className="min-w-0">
        <div className="flex flex-wrap items-baseline gap-x-2 break-words text-[13px] font-medium text-foreground">{label}{source}</div>
        <p id={descriptionId} className="break-words text-xs leading-[1.4] text-muted-foreground">{description}</p>
      </div>
      <Switch checked={checked} onCheckedChange={onCheckedChange} aria-label={label} aria-describedby={descriptionId} />
    </div>
  );
}

interface FieldProps {
  label: string;
  error?: string | null;
  children: ReactNode;
  source?: ReactNode;
}

function Field({ label, error, children, source }: FieldProps) {
  return (
    <div className="min-w-0 rounded-lg bg-background/25 px-3 py-2">
      <div className="mb-2 flex flex-wrap items-baseline gap-x-2 text-[13px] font-medium text-foreground">{label}{source}</div>
      {children}
      {error ? <p role="alert" className="mt-1 text-xs text-destructive">{error}</p> : null}
    </div>
  );
}

interface UserRowProps {
  label: string;
  description: string;
  error?: string | null;
  children: ReactNode;
  source?: ReactNode;
}

export function UserRow({ label, description, error, children, source }: UserRowProps) {
  return (
    <div className="settings-row grid min-h-[56px] grid-cols-[minmax(0,1fr)_208px] items-center gap-x-5 px-5 py-2">
      <div className="min-w-0">
        <div className="flex flex-wrap items-baseline gap-x-2 text-[13px] font-medium leading-5 text-foreground">{label}{source}</div>
        <p className="mt-0.5 text-xs leading-[1.4] text-muted-foreground">{description}</p>
        {error ? <p role="alert" className="mt-1 text-xs text-destructive">{error}</p> : null}
      </div>
      <div className="min-w-0">{children}</div>
    </div>
  );
}

interface PreferenceRowProps<T> {
  label: string;
  description: string;
  inheritLabel: string;
  value: T | null;
  options: readonly (readonly [T, string])[];
  onChange: (value: T | null) => void;
}

function PreferenceRow<T extends boolean | number>({
  label, description, inheritLabel, value, options, onChange,
}: PreferenceRowProps<T>) {
  return (
    <UserRow label={label} description={description}>
      <Select
        value={value === null ? "inherit" : String(value)}
        onValueChange={(key) => onChange(options.find(([option]) => String(option) === key)?.[0] ?? null)}
      >
        <SelectTrigger aria-label={label}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="inherit">{inheritLabel}</SelectItem>
          {options.map(([option, name]) => (
            <SelectItem key={String(option)} value={String(option)}>{name}</SelectItem>
          ))}
        </SelectContent>
      </Select>
    </UserRow>
  );
}

const FULLSCREEN_CHOICES = [[false, "Windowed"], [true, "Borderless fullscreen"]] as const;
const VSYNC_CHOICES = [[true, "On"], [false, "Off"]] as const;
const OUTPUT_CHOICES = OUTPUT_HEIGHTS.map((height) => [height, height === 0 ? "Match window" : `${height}p`] as const);
const MODE_CHOICES = UPSCALE_MODES.map((name, mode) => [mode, name] as const);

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

/**
 * User variant: only everyday choices, described in plain language with
 * positive wording (no flags, environment names, or internals).
 * Developer variant: logging, graphics diagnostics and probes with concise
 * explanations and performance warnings, shown only in Advanced.
 * Both variants edit the same Profile; the parent owns saving.
 */
export function ProfileEditor({ value, onChange, variant = "full", global = false, section, upscalerSetup, onPatch, overrides, defaults, onInherit }: EditorProps) {
  const inheritLabel = global ? "Built-in default" : "Use global setting";
  const globalChoice = <T,>(v: T | null | undefined, options: readonly (readonly [T, string])[]) => {
    const name = options.find(([option]) => option === v)?.[1];
    return !global && name ? `Global · ${name}` : inheritLabel;
  };
  const source = (key: keyof Profile) => overrides && onInherit && (
    <span className="text-[11px] font-normal text-muted-foreground">
      {Object.hasOwn(overrides, key) ? (
        <button type="button" aria-label={`Use global setting for ${key}`} className="rounded-sm text-primary underline underline-offset-2 focus-visible:outline-2 focus-visible:outline-ring" onClick={() => onInherit(key)}>
          Game · Reset
        </button>
      ) : "Global"}
    </span>
  );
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
    <div>
      {showUser && section !== "system" ? (
        <div className="space-y-3">
            <SettingsGroup title="Display">
            <PreferenceRow
              label="Output resolution"
              description="Final display size. Does not change the game's internal resolution."
              inheritLabel={globalChoice(defaults?.outputHeight, OUTPUT_CHOICES)}
              value={value.outputHeight}
              options={OUTPUT_CHOICES}
              onChange={(outputHeight) => set({ outputHeight })}
            />
            <PreferenceRow
              label="Window mode"
              description="Borderless fullscreen fills your current monitor."
              inheritLabel={globalChoice(defaults?.fullscreen, FULLSCREEN_CHOICES)}
              value={value.fullscreen}
              options={FULLSCREEN_CHOICES}
              onChange={(fullscreen) => set({ fullscreen })}
            />
            <PreferenceRow
              label="VSync"
              description="Synchronize presentation with the display to reduce tearing."
              inheritLabel={globalChoice(defaults?.vsync, VSYNC_CHOICES)}
              value={value.vsync}
              options={VSYNC_CHOICES}
              onChange={(vsync) => set({ vsync })}
            />
            </SettingsGroup>
            <SettingsGroup title="Upscaling">
            <UserRow
              label="Upscaling"
              description={global
                ? "Uses the saved in-game preference, otherwise DLSS Quality with FSR fallback when needed."
                : "Use the global preference or select a backend. Install DLSS from global Settings."}
            >
              <Select value={value.upscaler} onValueChange={(v) => set({ upscaler: v as Profile["upscaler"] })}>
                <SelectTrigger aria-label="Upscaling">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">{global ? "Keep saved preference" : globalChoice(defaults?.upscaler, [["dlss", "DLSS"], ["fsr", "FSR"]])}</SelectItem>
                  <SelectItem value="dlss">DLSS</SelectItem>
                  <SelectItem value="fsr">FidelityFX (FSR)</SelectItem>
                </SelectContent>
              </Select>
            </UserRow>
              {upscalerSetup}
            <PreferenceRow
              label="DLSS mode"
              description="Quality preference when the game's render size is compatible."
              inheritLabel={globalChoice(defaults?.dlssMode, MODE_CHOICES)}
              value={value.dlssMode}
              options={MODE_CHOICES}
              onChange={(dlssMode) => set({ dlssMode })}
            />
            <PreferenceRow
              label="FSR mode"
              description="Also used when DLSS is unavailable and the game lets FSR choose its render size."
              inheritLabel={globalChoice(defaults?.fsrMode, MODE_CHOICES)}
              value={value.fsrMode}
              options={MODE_CHOICES}
              onChange={(fsrMode) => set({ fsrMode })}
            />
            </SettingsGroup>
            <SettingsGroup title="Shader preparation">
            <UserRow
              label="Prepare shaders before launching" source={source("noWarmPipelines")}
              description="Compile recorded pipelines ahead of time to reduce first-run stutter."
            >
              <div className="flex justify-end">
                <Switch
                  checked={!value.noWarmPipelines}
                  onCheckedChange={(checked) => set({ noWarmPipelines: !checked })}
                  aria-label="Prepare shaders before launching"
                />
              </div>
            </UserRow>
            <UserRow
              label="Shader cache" source={source("shaderCache")}
              description="Reuse compiled shaders between sessions to reduce hitches."
            >
              <Select value={value.shaderCache} onValueChange={(v) => set({ shaderCache: v as Profile["shaderCache"] })}>
                <SelectTrigger aria-label="Shader cache">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="inherit">Runtime default</SelectItem>
                  <SelectItem value="on">On</SelectItem>
                  <SelectItem value="off">Off</SelectItem>
                </SelectContent>
              </Select>
            </UserRow>
            </SettingsGroup>
        </div>
      ) : null}
      {showUser && section !== "display" ? (
        <div className="space-y-3">
            <SettingsGroup title="Console & networking" description="Choose the console profile and local network behavior.">
            <UserRow
              label="Console model" source={source("model")}
              description="Which console profile games use. Auto chooses the best match for your PC."
            >
              <Select value={value.model} onValueChange={(v) => set({ model: v as Profile["model"] })}>
                <SelectTrigger aria-label="Console model">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">Auto-detect</SelectItem>
                  <SelectItem value="series-x">Series X</SelectItem>
                  <SelectItem value="series-s">Series S</SelectItem>
                </SelectContent>
              </Select>
            </UserRow>
            <UserRow
              label="Preferred LAN port" source={source("lanPort")}
              error={fieldError(/automatic UDP port/)}
              description="Leave blank for automatic UDP selection. Use distinct ports for separate instances if the game supports it."
            >
              <Input type="number" min={1024} max={65535} step={1} placeholder="Automatic"
                aria-label="Preferred LAN port" aria-invalid={Boolean(fieldError(/automatic UDP port/))} value={value.lanPort || ""}
                onChange={(e) => set({ lanPort: Number(e.target.value) })} />
            </UserRow>
            </SettingsGroup>
            <SettingsGroup title="Input & local play" description="Configure keyboard, controller and local guests.">
            <UserRow
              label="Keyboard and mouse" source={source("kbm")}
              description="Use native input when supported; otherwise keyboard emulates a controller. Alt+Tab releases the mouse."
            >
              <div className="flex justify-end">
                <Switch
                  checked={value.kbm}
                  onCheckedChange={(kbm) => set({ kbm })}
                  aria-label="Keyboard and mouse"
                />
              </div>
            </UserRow>
            <UserRow
              label="Local players" source={source("localPlayers")}
              description="Connect pads in player order; player 1 uses the keyboard with local guests. Native Xbox sign-in manages its own users."
            >
              <Select value={String(value.localPlayers)} onValueChange={(v) => set({ localPlayers: Number(v) })}>
                <SelectTrigger aria-label="Local players"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="1">1 · Shared input</SelectItem>
                  {[2, 3, 4].map((n) => <SelectItem key={n} value={String(n)}>{n} local players</SelectItem>)}
                </SelectContent>
              </Select>
            </UserRow>
            </SettingsGroup>
            <SettingsGroup title={global ? "Overlay & notifications" : "Performance overlay"} description={global ? "Startup HUD and achievement popup preferences." : "Startup behavior for the in-game HUD."}>
            <UserRow
              label="In-game overlay" source={source("overlay")}
              description="Choose whether the performance HUD appears at startup."
            >
              <Select value={value.overlay} onValueChange={(v) => set({ overlay: v as Profile["overlay"] })}>
                <SelectTrigger aria-label="In-game overlay">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="inherit">Runtime default</SelectItem>
                  <SelectItem value="on">Show at startup</SelectItem>
                  <SelectItem value="off">Hide at startup</SelectItem>
                </SelectContent>
              </Select>
            </UserRow>
            {global ? (
              <UserRow
                label="Achievement toast position"
                description="Choose where achievement banners appear on screen. Game default lets the title choose, normally bottom center."
                error={fieldError(/achievement toast position/i)}
              >
                <Select
                  value={value.achievementToastPosition == null ? "default" : String(value.achievementToastPosition)}
                  onValueChange={(v) => onChange({ ...value, achievementToastPosition: v === "default" ? null : Number(v) as AchievementToastPosition })}
                >
                  <SelectTrigger aria-label="Achievement toast position" aria-invalid={Boolean(fieldError(/achievement toast position/i))}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="default">Game default</SelectItem>
                    <SelectItem value="4">Top left</SelectItem>
                    <SelectItem value="3">Top center</SelectItem>
                    <SelectItem value="5">Top right</SelectItem>
                    <SelectItem value="1">Bottom left</SelectItem>
                    <SelectItem value="0">Bottom center</SelectItem>
                    <SelectItem value="2">Bottom right</SelectItem>
                  </SelectContent>
                </Select>
              </UserRow>
            ) : null}
            </SettingsGroup>
        </div>
      ) : null}

      {showDeveloper ? (
        <div className="space-y-3">
          <Section title="Logging & launch">
            <div className="grid grid-cols-2 gap-3">
              <Field label="Log level" source={source("logLevel")}>
                <Select value={value.logLevel} onValueChange={(v) => set({ logLevel: v as Profile["logLevel"] })}>
                  <SelectTrigger aria-label="Log level">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="trace">Trace</SelectItem>
                    <SelectItem value="debug">Debug</SelectItem>
                    <SelectItem value="info">Info</SelectItem>
                    <SelectItem value="warn">Warn</SelectItem>
                    <SelectItem value="error">Error</SelectItem>
                  </SelectContent>
                </Select>
              </Field>
              <Field label="Shader backend" source={source("shaderBackend")}>
                <Select value={value.shaderBackend} onValueChange={(v) => set({ shaderBackend: v as Profile["shaderBackend"] })}>
                  <SelectTrigger aria-label="Shader backend">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="inherit">Inherit</SelectItem>
                    <SelectItem value="dxil">DXIL</SelectItem>
                    <SelectItem value="hlsl">HLSL</SelectItem>
                  </SelectContent>
                </Select>
              </Field>
              <ToggleRow
                label="Log console window" source={source("console")}
                description="Open a console window for runtime logs."
                checked={value.console}
                onCheckedChange={(checked) => set({ console: checked })}
              />
              <ToggleRow
                label="Frame statistics log" source={source("frameStats")}
                description="Log FPS and the longest frame interval each second."
                checked={value.frameStats}
                onCheckedChange={(checked) => set({ frameStats: checked })}
              />
            </div>
            <div className="rounded-lg bg-background/25 px-3 py-2">
              <label className="mb-2 block text-[13px] font-medium text-foreground" htmlFor="title-args">
                Title arguments
              </label>
                {source("titleArgs")}
              <Input
                id="title-args"
                  aria-invalid={Boolean(fieldError(/^Title arguments/))}
                className="font-mono text-xs placeholder:font-sans"
                placeholder="Optional arguments for the game"
                maxLength={LIMITS.titleArgs}
                value={value.titleArgs}
                onChange={(e) => set({ titleArgs: e.target.value })}
              />
                {fieldError(/^Title arguments/) ? <p role="alert" className="mt-1 text-xs text-destructive">{fieldError(/^Title arguments/)}</p> : null}
            </div>
          </Section>

          <Section title="Graphics diagnostics">
            <div className="grid grid-cols-2 gap-3">
              <ToggleRow
                label="D3D12 debug layer" source={source("gpuDebug")}
                description="Check D3D12 calls and collect reports. Adds overhead."
                checked={value.gpuDebug}
                onCheckedChange={(checked) => set({ gpuDebug: checked })}
              />
              <ToggleRow
                label="Device removal reports" source={source("gpuDred")}
                description="Collect GPU crash details without the debug layer."
                checked={value.gpuDred}
                onCheckedChange={(checked) => set({ gpuDred: checked })}
              />
              <ToggleRow
                label="Serialize GPU submissions" source={source("gpuSerialize")}
                description="Wait after each GPU submission. Much slower."
                checked={value.gpuSerialize}
                onCheckedChange={(checked) => set({ gpuSerialize: checked })}
              />
              <ToggleRow
                label="WARP software rasterizer" source={source("gpuWarp")}
                description="Render on the CPU instead of the GPU. Very slow."
                checked={value.gpuWarp}
                onCheckedChange={(checked) => set({ gpuWarp: checked })}
              />
              <ToggleRow
                label="Validate DXIL output" source={source("dxilValidate")}
                description="Check translated shaders for invalid DXIL."
                checked={value.dxilValidate}
                onCheckedChange={(checked) => set({ dxilValidate: checked })}
              />
            </div>
          </Section>

          <Section title="Diagnostics">
            <div className="grid grid-cols-2 gap-3">
              <ToggleRow
                label="Dump a frame on F9" source={source("frameDump")}
                description="Capture rendering passes from the next frame."
                checked={value.frameDump}
                onCheckedChange={(checked) => set({ frameDump: checked })}
              />
              <Field label="Frame dump at (seconds)" source={source("frameDumpAt")} error={fieldError(/^Frame dump-at/)}>
                <Input
                  className="w-full text-right"
                  type="number"
                  min={0}
                  max={LIMITS.frameDumpAtMax}
                  aria-label="Frame dump at seconds, 0 means unset" aria-invalid={Boolean(fieldError(/^Frame dump-at/))}
                  value={value.frameDumpAt}
                  onChange={(e) => set({ frameDumpAt: num(e.target.value) })}
                />
              </Field>
              <ToggleRow
                label="Break on unimplemented import" source={source("breakOnStub")}
                description="Break into the debugger on an unimplemented import."
                checked={value.breakOnStub}
                onCheckedChange={(checked) => set({ breakOnStub: checked })}
              />
              <ToggleRow
                label="CPU profile output" source={source("profile")}
                description="Write a CPU profiling report."
                checked={value.profile}
                onCheckedChange={(checked) => set({ profile: checked })}
              />
              <Field label="Dump threads every (seconds)" source={source("dumpThreadsAfter")} error={fieldError(/^Dump-threads/)}>
                <Input
                  className="w-full text-right"
                  type="number"
                  min={0}
                  max={LIMITS.dumpThreadsAfterMax}
                  aria-label="Dump threads interval seconds, 0 means off" aria-invalid={Boolean(fieldError(/^Dump-threads/))}
                  value={value.dumpThreadsAfter}
                  onChange={(e) => set({ dumpThreadsAfter: num(e.target.value) })}
                />
              </Field>
            </div>
            <div className="mt-1.5 grid grid-cols-2 gap-4">
              <div>
                <label className="mb-2 block text-[13px] font-medium text-foreground" htmlFor="watch-write">
                  Watch write (0 disables)
                </label>
                {source("watchWrite")}
                <Input
                  id="watch-write"
                  aria-invalid={Boolean(fieldError(/^Watch-write/))}
                  className="font-mono text-xs"
                  placeholder="module.dll+0xRVA"
                  maxLength={LIMITS.watchWrite}
                  value={value.watchWrite}
                  onChange={(e) => set({ watchWrite: e.target.value })}
                />
                {fieldError(/^Watch-write/) ? <p role="alert" className="mt-1 text-xs text-destructive">{fieldError(/^Watch-write/)}</p> : null}
              </div>
              <div>
                <label className="mb-2 block text-[13px] font-medium text-foreground" htmlFor="trace-exec">
                  Trace execution (0 disables)
                </label>
                {source("traceExec")}
                <Input
                  id="trace-exec"
                  aria-invalid={Boolean(fieldError(/^Trace-exec/))}
                  className="font-mono text-xs"
                  placeholder="0xADDR"
                  maxLength={LIMITS.traceExec}
                  value={value.traceExec}
                  onChange={(e) => set({ traceExec: e.target.value })}
                />
                {fieldError(/^Trace-exec/) ? <p role="alert" className="mt-1 text-xs text-destructive">{fieldError(/^Trace-exec/)}</p> : null}
              </div>
            </div>
          </Section>
        </div>
      ) : null}
    </div>
  );
}
