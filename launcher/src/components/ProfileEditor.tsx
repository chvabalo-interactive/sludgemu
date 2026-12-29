import type { ReactNode } from "react";
import { OUTPUT_HEIGHTS, UPSCALE_MODES, type GameProfile, type Profile } from "@/lib/types";
import { LIMITS } from "@/lib/args";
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
    <section className="border-b border-border px-4 py-3 last:border-b-0">
      <h3 className="mb-2.5 text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
        {title}
      </h3>
      {children}
    </section>
  );
}

interface ToggleRowProps {
  label: string;
  hint: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  source?: ReactNode;
}

function ToggleRow({ label, hint, checked, onCheckedChange, source }: ToggleRowProps) {
  return (
    <div className="flex items-center justify-between gap-3 py-1">
      <div className="min-w-0">
        <div className="truncate text-[13px] text-foreground">{label}</div>
        <div className="text-[11px] text-muted-foreground">{hint} {source}</div>
      </div>
      <Switch checked={checked} onCheckedChange={onCheckedChange} aria-label={label} />
    </div>
  );
}

interface FieldProps {
  label: string;
  children: ReactNode;
  source?: ReactNode;
}

function Field({ label, children, source }: FieldProps) {
  return (
    <div className="min-w-0 py-1">
      <span className="mb-1 block text-[13px] text-foreground">{label} {source}</span>
      {children}
    </div>
  );
}

interface UserRowProps {
  label: string;
  description: string;
  children: ReactNode;
  source?: ReactNode;
}

export function UserRow({ label, description, children, source }: UserRowProps) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-border px-4 py-3 last:border-b-0">
      <div className="min-w-0 max-w-md">
        <div className="text-[13px] font-medium text-foreground">{label}</div>
        <div className="mt-0.5 text-[11px] leading-relaxed text-muted-foreground">{description}</div>
        {source}
      </div>
      <div className="w-[208px] shrink-0">{children}</div>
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
  onPatch?: (patch: GameProfile) => void;
  overrides?: GameProfile;
  defaults?: Profile;
  onInherit?: (key: keyof Profile) => void;
}

/**
 * User variant: only everyday choices, described in plain language with
 * positive wording (no flags, environment names, or internals).
 * Developer variant: logging, graphics diagnostics, probes, and exact
 * flag/environment spellings, shown only inside explicit disclosures.
 * Both variants edit the same Profile; the parent owns saving.
 */
export function ProfileEditor({ value, onChange, variant = "full", global = false, onPatch, overrides, defaults, onInherit }: EditorProps) {
  const inheritLabel = global ? "Built-in default" : "Use global setting";
  const globalChoice = <T,>(v: T | null | undefined, options: readonly (readonly [T, string])[]) => {
    const name = options.find(([option]) => option === v)?.[1];
    return !global && name ? `Global · ${name}` : inheritLabel;
  };
  const source = (key: keyof Profile) => overrides && onInherit && (
    <span className="text-[11px] font-normal text-muted-foreground">
      {Object.hasOwn(overrides, key) ? (
        <button type="button" className="underline underline-offset-2" onClick={() => onInherit(key)}>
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

  return (
    <div>
      {showUser ? (
        <div>
          <UserRow
            label="Console model" source={source("model")}
            description="Which console profile games use. Auto picks the best match for your PC."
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
            label="Keyboard and mouse" source={source("kbm")}
            description="For games that support them on the console. When off, the keyboard plays the controller. Alt+Tab releases the mouse."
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
            description="One player shares keyboard and controller. For local guests, player 1 uses the keyboard. Connect GameInput pads in player order. Native Xbox sign-in manages its own users."
          >
            <Select value={String(value.localPlayers)} onValueChange={(v) => set({ localPlayers: Number(v) })}>
              <SelectTrigger aria-label="Local players"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="1">1 · Shared input</SelectItem>
                {[2, 3, 4].map((n) => <SelectItem key={n} value={String(n)}>{n} local players</SelectItem>)}
              </SelectContent>
            </Select>
          </UserRow>
          <UserRow
            label="Preferred LAN port" source={source("lanPort")}
            description="Host or join in the game's LAN menu. Leave blank for automatic UDP selection. Use distinct ports for instances on one PC if the game uses this preference."
          >
            <Input type="number" min={1024} max={65535} step={1} placeholder="Automatic"
              aria-label="Preferred LAN port" value={value.lanPort || ""}
              onChange={(e) => set({ lanPort: Number(e.target.value) })} />
          </UserRow>
          <UserRow
            label="Upscaling"
            description={global
              ? "Shared with the in-game settings. With no saved choice, sludgemu prefers DLSS Quality when installed and supported, and falls back to FidelityFX (FSR)."
              : "Follow the global preference or choose an upscaler for this game. DLSS requires a supported NVIDIA GPU and can be installed in Settings."}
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
          <PreferenceRow
            label="Window mode"
            description="Borderless fullscreen fills the current monitor."
            inheritLabel={globalChoice(defaults?.fullscreen, FULLSCREEN_CHOICES)}
            value={value.fullscreen}
            options={FULLSCREEN_CHOICES}
            onChange={(fullscreen) => set({ fullscreen })}
          />
          <PreferenceRow
            label="VSync"
            description="Syncs presentation to your display. Turning it off can allow tearing."
            inheritLabel={globalChoice(defaults?.vsync, VSYNC_CHOICES)}
            value={value.vsync}
            options={VSYNC_CHOICES}
            onChange={(vsync) => set({ vsync })}
          />
          <PreferenceRow
            label="Output resolution"
            description="Caps the final presentation size without changing the game's internal resolution."
            inheritLabel={globalChoice(defaults?.outputHeight, OUTPUT_CHOICES)}
            value={value.outputHeight}
            options={OUTPUT_CHOICES}
            onChange={(outputHeight) => set({ outputHeight })}
          />
          <PreferenceRow
            label="DLSS mode"
            description="Prefers this quality mode when the game's render size is compatible."
            inheritLabel={globalChoice(defaults?.dlssMode, MODE_CHOICES)}
            value={value.dlssMode}
            options={MODE_CHOICES}
            onChange={(dlssMode) => set({ dlssMode })}
          />
          <PreferenceRow
            label="FSR mode"
            description="Uses this quality mode when the game lets FSR choose its render size."
            inheritLabel={globalChoice(defaults?.fsrMode, MODE_CHOICES)}
            value={value.fsrMode}
            options={MODE_CHOICES}
            onChange={(fsrMode) => set({ fsrMode })}
          />
          <UserRow
            label="Prepare shaders before launching" source={source("noWarmPipelines")}
            description="Compiles recorded pipelines ahead of time, so the first frames run smoothly."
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
            description="Reuses compiled shaders between sessions. Off can cause hitches the first time effects appear."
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
          <UserRow
            label="In-game overlay" source={source("overlay")}
            description="Show the sludgemu overlay when a game starts."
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
        </div>
      ) : null}

      {showDeveloper ? (
        <>
          <Section title="Logging & launch">
            <div className="grid grid-cols-2 gap-x-4">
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
                hint="--console"
                checked={value.console}
                onCheckedChange={(checked) => set({ console: checked })}
              />
              <ToggleRow
                label="Frame statistics log" source={source("frameStats")}
                hint="--frame-stats"
                checked={value.frameStats}
                onCheckedChange={(checked) => set({ frameStats: checked })}
              />
              <ToggleRow
                label="Skip pipeline warm-up" source={source("noWarmPipelines")}
                hint="--no-warm-pipelines"
                checked={value.noWarmPipelines}
                onCheckedChange={(checked) => set({ noWarmPipelines: checked })}
              />
            </div>
            <div className="mt-1.5">
              <label className="mb-1 block text-[13px] text-foreground" htmlFor="title-args">
                Title arguments
              </label>
              {source("titleArgs")}
              <Input
                id="title-args"
                className="font-mono text-xs"
                placeholder="Passed after --"
                maxLength={LIMITS.titleArgs}
                value={value.titleArgs}
                onChange={(e) => set({ titleArgs: e.target.value })}
              />
            </div>
          </Section>

          <Section title="Graphics diagnostics">
            <div className="grid grid-cols-2 gap-x-4">
              <ToggleRow
                label="D3D12 debug layer" source={source("gpuDebug")}
                hint="--gpu-debug"
                checked={value.gpuDebug}
                onCheckedChange={(checked) => set({ gpuDebug: checked })}
              />
              <ToggleRow
                label="Device removal reports" source={source("gpuDred")}
                hint="--gpu-dred"
                checked={value.gpuDred}
                onCheckedChange={(checked) => set({ gpuDred: checked })}
              />
              <ToggleRow
                label="Serialize GPU submissions" source={source("gpuSerialize")}
                hint="--gpu-serialize"
                checked={value.gpuSerialize}
                onCheckedChange={(checked) => set({ gpuSerialize: checked })}
              />
              <ToggleRow
                label="WARP software rasterizer" source={source("gpuWarp")}
                hint="--gpu-warp"
                checked={value.gpuWarp}
                onCheckedChange={(checked) => set({ gpuWarp: checked })}
              />
              <ToggleRow
                label="Validate DXIL output" source={source("dxilValidate")}
                hint="SLUDGE_DXIL_VALIDATE=1"
                checked={value.dxilValidate}
                onCheckedChange={(checked) => set({ dxilValidate: checked })}
              />
            </div>
          </Section>

          <Section title="Diagnostics">
            <div className="grid grid-cols-2 gap-x-4">
              <ToggleRow
                label="Dump a frame on F9" source={source("frameDump")}
                hint="--frame-dump"
                checked={value.frameDump}
                onCheckedChange={(checked) => set({ frameDump: checked })}
              />
              <Field label="Frame dump at (seconds)" source={source("frameDumpAt")}>
                <Input
                  className="w-full text-right"
                  type="number"
                  min={0}
                  max={LIMITS.frameDumpAtMax}
                  aria-label="Frame dump at seconds, 0 means unset"
                  value={value.frameDumpAt}
                  onChange={(e) => set({ frameDumpAt: num(e.target.value) })}
                />
              </Field>
              <ToggleRow
                label="Break on unimplemented import" source={source("breakOnStub")}
                hint="--break-on-stub"
                checked={value.breakOnStub}
                onCheckedChange={(checked) => set({ breakOnStub: checked })}
              />
              <ToggleRow
                label="CPU profile output" source={source("profile")}
                hint="--profile"
                checked={value.profile}
                onCheckedChange={(checked) => set({ profile: checked })}
              />
              <Field label="Dump threads every (seconds)" source={source("dumpThreadsAfter")}>
                <Input
                  className="w-full text-right"
                  type="number"
                  min={0}
                  max={LIMITS.dumpThreadsAfterMax}
                  aria-label="Dump threads interval seconds, 0 means off"
                  value={value.dumpThreadsAfter}
                  onChange={(e) => set({ dumpThreadsAfter: num(e.target.value) })}
                />
              </Field>
            </div>
            <div className="mt-1.5 grid grid-cols-2 gap-4">
              <div>
                <label className="mb-1 block text-[13px] text-foreground" htmlFor="watch-write">
                  Watch write (0 disables)
                </label>
                {source("watchWrite")}
                <Input
                  id="watch-write"
                  className="font-mono text-xs"
                  placeholder="module.dll+0xRVA"
                  maxLength={LIMITS.watchWrite}
                  value={value.watchWrite}
                  onChange={(e) => set({ watchWrite: e.target.value })}
                />
              </div>
              <div>
                <label className="mb-1 block text-[13px] text-foreground" htmlFor="trace-exec">
                  Trace execution (0 disables)
                </label>
                {source("traceExec")}
                <Input
                  id="trace-exec"
                  className="font-mono text-xs"
                  placeholder="0xADDR"
                  maxLength={LIMITS.traceExec}
                  value={value.traceExec}
                  onChange={(e) => set({ traceExec: e.target.value })}
                />
              </div>
            </div>
          </Section>
        </>
      ) : null}
    </div>
  );
}
