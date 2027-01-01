use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

#[path = "native_settings.rs"]
mod native_settings;

const CONFIG_VERSION: u32 = 3;
const OUTPUT_HEIGHTS: &[u32] = &[0, 720, 900, 1080, 1440, 2160];
const UPSCALE_MODES: &[u32] = &[0, 1, 2, 3, 4];
const NOTIFICATION_POSITIONS: &[u32] = &[0, 1, 2, 3, 4, 5];

/// Native UTF-8 buffer sizes in src/runtime.h (watch_write[128], trace_exec[256]).
pub const WATCH_WRITE_MAX: usize = 127;
pub const TRACE_EXEC_MAX: usize = 255;
pub const TITLE_ARGS_MAX: usize = 1024;
pub const SECONDS_MAX: u32 = 86_400;

/// The bindings the native window accepts (k_hotkeys in
/// src/platform/window.cpp). F1 is GameInput's menu button, F9 captures
/// frame dumps and F10 opens the system menu, so they are not offered.
pub const HOTKEY_KEYS: [&str; 9] = ["Insert", "Home", "F2", "F3", "F4", "F5", "F6", "F7", "F8"];
pub const DEFAULT_OVERLAY_KEY: &str = "Insert";
pub const DEFAULT_SETTINGS_KEY: &str = "Home";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Hotkeys {
    pub overlay: String,
    pub settings: String,
}

impl Default for Hotkeys {
    fn default() -> Self {
        Hotkeys {
            overlay: DEFAULT_OVERLAY_KEY.to_string(),
            settings: DEFAULT_SETTINGS_KEY.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Profile {
    pub local_players: u8,
    pub lan_port: u16,
    pub model: String,
    pub upscaler: String,
    pub fullscreen: Option<bool>,
    pub vsync: Option<bool>,
    pub output_height: Option<u32>,
    pub dlss_mode: Option<u32>,
    pub fsr_mode: Option<u32>,
    /// A global native preference only: None permits the title notification hint.
    pub achievement_toast_position: Option<u32>,
    /// Global only: None uses the runtime default of top center.
    pub shader_notice_position: Option<u32>,
    pub log_level: String,
    pub kbm: bool,
    pub console: bool,
    pub gpu_debug: bool,
    pub gpu_dred: bool,
    pub gpu_serialize: bool,
    pub gpu_warp: bool,
    pub frame_stats: bool,
    pub no_warm_pipelines: bool,
    pub overlay: String,
    pub shader_cache: String,
    pub shader_backend: String,
    pub dxil_validate: bool,
    pub frame_dump: bool,
    pub frame_dump_at: u32,
    pub break_on_stub: bool,
    pub profile: bool,
    pub dump_threads_after: u32,
    pub watch_write: String,
    pub trace_exec: String,
    pub title_args: String,
}

impl Default for Profile {
    fn default() -> Self {
        Profile {
            local_players: 1,
            lan_port: 0,
            model: "auto".to_string(),
            // Auto leaves the saved native provider preference alone.
            upscaler: "auto".to_string(),
            fullscreen: None,
            vsync: None,
            output_height: None,
            dlss_mode: None,
            fsr_mode: None,
            achievement_toast_position: None,
            shader_notice_position: None,
            log_level: "info".to_string(),
            kbm: false,
            console: false,
            gpu_debug: false,
            gpu_dred: false,
            gpu_serialize: false,
            gpu_warp: false,
            frame_stats: false,
            no_warm_pipelines: false,
            overlay: "inherit".to_string(),
            shader_cache: "inherit".to_string(),
            shader_backend: "inherit".to_string(),
            dxil_validate: false,
            frame_dump: false,
            frame_dump_at: 0,
            break_on_stub: false,
            profile: false,
            dump_threads_after: 0,
            watch_write: String::new(),
            trace_exec: String::new(),
            title_args: String::new(),
        }
    }
}

/// Only explicitly selected settings are stored for a game. The six native preferences
/// remain unset when inherited, so the runtime can use its saved preferences and overlay.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GameProfile(pub BTreeMap<String, serde_json::Value>);

impl GameProfile {
    fn legacy(profile: Profile) -> Self {
        // v1/v2 deserialized into a full Profile, filling missing fields from its own
        // defaults. Preserve that exact behavior rather than inferring what the user meant.
        let mut fields: BTreeMap<String, serde_json::Value> =
            serde_json::from_value(serde_json::to_value(profile).expect("Profile serializes"))
                .expect("Profile is an object");
        // Global-only preferences did not exist in v1/v2. Never create game overrides.
        fields.remove("achievementToastPosition");
        fields.remove("shaderNoticePosition");
        Self(fields)
    }

    pub fn effective(&self, defaults: &Profile) -> Result<Profile, String> {
        let mut inherited = defaults.clone();
        inherited.upscaler = "auto".into();
        inherited.fullscreen = None;
        inherited.vsync = None;
        inherited.output_height = None;
        inherited.dlss_mode = None;
        inherited.fsr_mode = None;
        let mut fields = serde_json::to_value(inherited).map_err(|e| e.to_string())?;
        let object = fields.as_object_mut().expect("Profile is an object");
        for (name, value) in &self.0 {
            if name == "achievementToastPosition" {
                return Err("Achievement toast position is a global setting.".into());
            }
            if name == "shaderNoticePosition" {
                return Err("Shader compilation position is a global setting.".into());
            }
            if !object.contains_key(name) {
                return Err(format!("Unknown game setting: {name}"));
            }
            object.insert(name.clone(), value.clone());
        }
        let profile: Profile = serde_json::from_value(fields).map_err(|e| format!("Invalid game settings: {e}"))?;
        validate_profile(&profile)?;
        Ok(profile)
    }
}

fn one_of(value: &str, allowed: &[&str], what: &str) -> Result<(), String> {
    if allowed.contains(&value) {
        Ok(())
    } else {
        Err(format!("Unknown {} setting: {}", what, value))
    }
}

fn has_control_except_tab(s: &str) -> bool {
    s.chars().any(|c| c.is_control() && c != '\t')
}

/// Mirrors validateProfile in src/lib/args.ts; enforced again at launch so a
/// hand-edited config cannot smuggle values past the frontend checks.
pub fn validate_profile(p: &Profile) -> Result<(), String> {
    if !(1..=4).contains(&p.local_players) {
        return Err("Choose one to four local players.".to_string());
    }
    if p.lan_port != 0 && p.lan_port < 1024 {
        return Err("Preferred UDP port must be automatic or 1024–65535.".to_string());
    }
    one_of(&p.model, &["auto", "series-x", "series-s"], "console model")?;
    one_of(&p.upscaler, &["auto", "fsr", "dlss"], "upscaler")?;
    if p.output_height
        .is_some_and(|height| !OUTPUT_HEIGHTS.contains(&height))
    {
        return Err("Unsupported output resolution.".to_string());
    }
    if [p.dlss_mode, p.fsr_mode]
        .into_iter()
        .flatten()
        .any(|mode| !UPSCALE_MODES.contains(&mode))
    {
        return Err("Unknown upscaling mode.".to_string());
    }
    if p.achievement_toast_position.is_some_and(|position| !NOTIFICATION_POSITIONS.contains(&position)) {
        return Err("Unknown achievement toast position.".into());
    }
    if p.shader_notice_position.is_some_and(|position| !NOTIFICATION_POSITIONS.contains(&position)) {
        return Err("Unknown shader compilation position.".into());
    }
    one_of(
        &p.log_level,
        &["trace", "debug", "info", "warn", "error"],
        "log level",
    )?;
    one_of(&p.overlay, &["inherit", "on", "off"], "overlay")?;
    one_of(&p.shader_cache, &["inherit", "on", "off"], "shader cache")?;
    one_of(
        &p.shader_backend,
        &["inherit", "dxil", "hlsl"],
        "shader backend",
    )?;
    if p.frame_dump_at > SECONDS_MAX {
        return Err("Frame dump-at is out of range.".to_string());
    }
    if p.dump_threads_after > SECONDS_MAX {
        return Err("Dump-threads interval is out of range.".to_string());
    }
    if p.watch_write.len() > WATCH_WRITE_MAX {
        return Err("Watch-write exceeds the native 127-byte UTF-8 limit.".to_string());
    }
    if p.trace_exec.len() > TRACE_EXEC_MAX {
        return Err("Trace-exec exceeds the native 255-byte UTF-8 limit.".to_string());
    }
    if p.title_args.encode_utf16().count() > TITLE_ARGS_MAX {
        return Err("Title arguments exceed the 1024-character limit.".to_string());
    }
    if has_control_except_tab(&p.watch_write) {
        return Err("Watch-write contains control characters.".to_string());
    }
    if has_control_except_tab(&p.trace_exec) {
        return Err("Trace-exec contains control characters.".to_string());
    }
    if has_control_except_tab(&p.title_args) {
        return Err("Title arguments contain control characters.".to_string());
    }
    Ok(())
}

/// None keeps the original Windows username fallback. The runtime validates these same
/// limits before accepting the optional versioned launch field.
pub fn validate_offline_gamertag(name: Option<&str>) -> Result<(), String> {
    let Some(name) = name else { return Ok(()) };
    if name.is_empty() || name.chars().all(|c| c == ' ') || name.chars().count() > 12 ||
        name.len() > 15 || name.chars().any(char::is_control) {
        return Err("Gamertag needs 1–12 characters, at most 15 UTF-8 bytes, and no control characters.".into());
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TitleEntry {
    pub id: String,
    pub path_label: String,
    pub kind: String,
    pub display_name: String,
    pub title_id: String,
    pub store_id: String,
    pub publisher: String,
    pub description: String,
    pub version: String,
    pub exe_name: String,
    pub added_at: u64,
    #[serde(default)]
    pub favorite: bool,
    #[serde(default)]
    pub last_played_at: Option<u64>,
    /// Exact executable identity when the package has no title/store ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executable_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LauncherState {
    pub titles: Vec<TitleEntry>,
    pub defaults: Profile,
    pub profiles: BTreeMap<String, GameProfile>,
    pub hotkeys: Hotkeys,
    pub offline_saves: bool,
    pub offline_gamertag: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfigFile {
    pub version: u32,
    #[serde(serialize_with = "serialize_launcher_defaults")]
    pub defaults: Profile,
    pub titles: Vec<TitleEntry>,
    pub profiles: BTreeMap<String, GameProfile>,
    #[serde(default)]
    pub hotkeys: Hotkeys,
    /// Play with the original offline player even when a launcher profile is signed in.
    #[serde(default)]
    pub offline_saves: bool,
    #[serde(default)]
    pub offline_gamertag: Option<String>,
}

// Only launcher-specific defaults belong in launcher.json. Deserialize the
// full profile so v1 can still supply values for the one-time INI migration.
fn serialize_launcher_defaults<S: serde::Serializer>(
    profile: &Profile,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct LauncherDefaults<'a> {
        local_players: u8,
        lan_port: u16,
        model: &'a str,
        log_level: &'a str,
        kbm: bool,
        console: bool,
        gpu_warp: bool,
        overlay: &'a str,
        shader_cache: &'a str,
        shader_backend: &'a str,
        dxil_validate: bool,
        frame_dump: bool,
        frame_dump_at: u32,
        break_on_stub: bool,
        profile: bool,
        dump_threads_after: u32,
        watch_write: &'a str,
        trace_exec: &'a str,
        title_args: &'a str,
    }
    LauncherDefaults {
        local_players: profile.local_players,
        lan_port: profile.lan_port,
        model: &profile.model,
        log_level: &profile.log_level,
        kbm: profile.kbm,
        console: profile.console,
        gpu_warp: profile.gpu_warp,
        overlay: &profile.overlay,
        shader_cache: &profile.shader_cache,
        shader_backend: &profile.shader_backend,
        dxil_validate: profile.dxil_validate,
        frame_dump: profile.frame_dump,
        frame_dump_at: profile.frame_dump_at,
        break_on_stub: profile.break_on_stub,
        profile: profile.profile,
        dump_threads_after: profile.dump_threads_after,
        watch_write: &profile.watch_write,
        trace_exec: &profile.trace_exec,
        title_args: &profile.title_args,
    }
    .serialize(serializer)
}

impl Default for ConfigFile {
    fn default() -> Self {
        ConfigFile {
            version: CONFIG_VERSION,
            defaults: Profile::default(),
            titles: Vec::new(),
            profiles: BTreeMap::new(),
            hotkeys: Hotkeys::default(),
            offline_saves: false,
            offline_gamertag: None,
        }
    }
}

/// Both shortcuts open independent windows, so they must be distinct; the
/// native side falls back to the default pair for anything else.
pub fn validate_hotkeys(hotkeys: &Hotkeys) -> Result<(), String> {
    one_of(&hotkeys.overlay, &HOTKEY_KEYS, "overlay shortcut")?;
    one_of(&hotkeys.settings, &HOTKEY_KEYS, "settings shortcut")?;
    if hotkeys.overlay == hotkeys.settings {
        return Err(format!(
            "{} is used for both shortcuts. Choose a different key.",
            hotkeys.overlay
        ));
    }
    Ok(())
}

static CONFIG_LOCK: Mutex<()> = Mutex::new(());
static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn config_path(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    use tauri::Manager;
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Cannot locate the app data directory: {}", e))?;
    Ok(dir.join("launcher.json"))
}

fn load_config(path: &Path) -> Result<ConfigFile, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(ConfigFile::default()),
        Err(e) => return Err(format!("Cannot read launcher config {}: {}", path.display(), e)),
    };
    let mut cfg: ConfigFile = serde_json::from_str(&text)
        .map_err(|e| format!("Launcher config {} is corrupt: {}", path.display(), e))?;
    if !matches!(cfg.version, 1 | 2 | CONFIG_VERSION) {
        return Err(format!(
            "Unsupported launcher config version {}.",
            cfg.version
        ));
    }
    if cfg.version < CONFIG_VERSION {
        let legacy = std::mem::take(&mut cfg.profiles);
        for (id, fields) in legacy {
            let profile: Profile = serde_json::from_value(serde_json::to_value(fields).map_err(|e| e.to_string())?)
                .map_err(|e| format!("Legacy game profile {id} is corrupt: {e}"))?;
            cfg.profiles.insert(id, GameProfile::legacy(profile));
        }
    }
    validate_offline_gamertag(cfg.offline_gamertag.as_deref())?;
    Ok(cfg)
}

fn backup_config(path: &Path, version: u32) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read pre-migration launcher config: {e}"))?;
    for serial in 0..1024 {
        let backup = path.with_extension(format!("v{version}.{serial}.bak"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&backup) {
            Ok(mut file) => {
                if let Err(e) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
                    drop(file);
                    let _ = std::fs::remove_file(&backup);
                    return Err(format!("Cannot back up launcher config: {e}"));
                }
                return Ok(());
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if std::fs::read(&backup).is_ok_and(|saved| saved == bytes) {
                    return Ok(()); // A previous migration attempt kept the same original.
                }
            }
            Err(e) => return Err(format!("Cannot back up launcher config: {e}")),
        }
    }
    Err("Too many launcher config backups. Keep the existing config and move old backups manually.".into())
}

fn save_config(path: &Path, cfg: &ConfigFile) -> Result<(), String> {
    let text = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Cannot serialize launcher config: {}", e))?;
    atomic_write(path, text.as_bytes())
}

pub(super) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("{} has no parent directory.", path.display()))?;
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
    tmp_name.push(format!(".{}.tmp", std::process::id()));
    let tmp = parent.join(tmp_name);
    let result = std::fs::write(&tmp, bytes)
        .map_err(|e| format!("Cannot write {}: {}", tmp.display(), e))
        .and_then(|()| {
            std::fs::rename(&tmp, path)
                .map_err(|e| format!("Cannot replace {}: {}", path.display(), e))
        });
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Loads shared native defaults afresh, then runs f against the combined
/// config. Each changed file is replaced atomically.
pub fn with_config<R>(
    app: &tauri::AppHandle,
    persist: bool,
    f: impl FnOnce(&mut ConfigFile) -> Result<R, String>,
) -> Result<R, String> {
    let path = config_path(app)?;
    let settings = std::env::var_os("LOCALAPPDATA")
        .filter(|dir| !dir.is_empty())
        .map(|dir| PathBuf::from(dir).join("sludgemu").join("settings.ini"))
        .ok_or_else(|| "Cannot locate native settings: LOCALAPPDATA is not set.".to_string())?;
    let _guard = CONFIG_LOCK
        .lock()
        .map_err(|_| "Launcher config lock is poisoned.".to_string())?;
    with_config_paths(&path, &settings, persist, f)
}

/// Library metadata updates must not touch the runtime's live settings.ini.
pub fn with_library_config<R>(
    app: &tauri::AppHandle,
    f: impl FnOnce(&mut ConfigFile) -> Result<R, String>,
) -> Result<R, String> {
    let path = config_path(app)?;
    let _guard = CONFIG_LOCK
        .lock()
        .map_err(|_| "Launcher config lock is poisoned.".to_string())?;
    let settings = std::env::var_os("LOCALAPPDATA")
        .filter(|dir| !dir.is_empty())
        .map(|dir| PathBuf::from(dir).join("sludgemu").join("settings.ini"))
        .ok_or_else(|| "Cannot locate native settings: LOCALAPPDATA is not set.".to_string())?;
    with_library_paths(&path, &settings, f)
}

fn with_library_paths<R>(
    path: &Path,
    settings_path: &Path,
    f: impl FnOnce(&mut ConfigFile) -> Result<R, String>,
) -> Result<R, String> {
    let mut cfg = load_config(path)?;
    if cfg.version < CONFIG_VERSION {
        // Preserve the existing one-time profile and native settings migration.
        return with_config_paths(path, settings_path, true, f);
    }
    let result = f(&mut cfg)?;
    save_config(path, &cfg)?;
    Ok(result)
}

pub fn record_title_entry(app: &tauri::AppHandle, id: &str) -> Result<(), String> {
    with_library_config(app, |cfg| {
        find_title(cfg, id)?;
        if let Some(title) = cfg.titles.iter_mut().find(|t| t.id == id) {
            title.last_played_at = Some(now_unix());
        }
        Ok(())
    })
}

fn with_config_paths<R>(
    path: &Path,
    settings_path: &Path,
    persist: bool,
    f: impl FnOnce(&mut ConfigFile) -> Result<R, String>,
) -> Result<R, String> {
    let mut cfg = load_config(path)?;
    let mut settings = native_settings::SettingsIni::load(settings_path)?;
    let migrate_native = cfg.version == 1;
    let migrate_config = cfg.version < CONFIG_VERSION;
    if migrate_config {
        backup_config(path, cfg.version)?;
    }
    if migrate_native {
        settings.migrate(&cfg.defaults);
    }
    cfg.version = CONFIG_VERSION;
    settings.apply(&mut cfg.defaults);
    let result = f(&mut cfg)?;
    if persist {
        settings.update(&cfg.defaults);
    }
    if persist || migrate_native {
        settings.save(settings_path)?;
    }
    if persist || migrate_config {
        save_config(path, &cfg)?;
    }
    Ok(result)
}

pub fn load_state(app: &tauri::AppHandle) -> Result<LauncherState, String> {
    with_config(app, false, |cfg| {
        Ok(LauncherState {
            titles: cfg.titles.clone(),
            defaults: cfg.defaults.clone(),
            profiles: cfg.profiles.clone(),
            hotkeys: cfg.hotkeys.clone(),
            offline_saves: cfg.offline_saves,
            offline_gamertag: cfg.offline_gamertag.clone(),
        })
    })
}

/// Ids are the only handle the frontend ever holds: 32 lowercase hex
/// characters, no separators, so traversal input cannot form a valid id.
pub fn validate_id(id: &str) -> Result<(), String> {
    if id.len() == 32
        && id
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        Ok(())
    } else {
        Err("Invalid title id.".to_string())
    }
}

pub fn find_title<'a>(cfg: &'a ConfigFile, id: &str) -> Result<&'a TitleEntry, String> {
    validate_id(id)?;
    cfg.titles
        .iter()
        .find(|t| t.id == id)
        .ok_or_else(|| "Unknown title id.".to_string())
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x
}

pub fn generate_id(seed_path: &Path, existing: &BTreeSet<String>) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    seed_path.hash(&mut hasher);
    let path_hash = hasher.finish();
    loop {
        let count = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let a = mix64(path_hash ^ mix64(nanos ^ ((std::process::id() as u64) << 32) ^ count));
        let b = mix64(a ^ count.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let id = format!("{:016x}{:016x}", a, b);
        if !existing.contains(&id) {
            return id;
        }
    }
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod offline_gamertag_tests {
    use super::*;

    #[test]
    fn validates_scalar_and_byte_limits_and_legacy_default() {
        assert!(validate_offline_gamertag(None).is_ok());
        for name in ["Chrona", "123456789012", "éééééééa", "😀😀😀abc"] {
            assert!(validate_offline_gamertag(Some(name)).is_ok(), "{name}");
        }
        for name in ["", "   ", "1234567890123", "éééééééé", "😀😀😀😀", "bad\0tag", "bad\n", "bad\u{0085}"] {
            assert!(validate_offline_gamertag(Some(name)).is_err(), "{name}");
        }
        let mut persisted = serde_json::to_value(ConfigFile::default()).unwrap();
        persisted.as_object_mut().unwrap().remove("offlineGamertag");
        let legacy: ConfigFile = serde_json::from_value(persisted).unwrap();
        assert!(legacy.offline_gamertag.is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_profile_validates() {
        validate_profile(&Profile::default()).unwrap();
    }

    #[test]
    fn optional_profile_settings_keep_false_and_zero_but_default_to_inherit() {
        let p: Profile = serde_json::from_str(
            r#"{"fullscreen":false,"vsync":false,"outputHeight":0,"dlssMode":0}"#,
        ).unwrap();
        assert_eq!(p.fullscreen, Some(false));
        assert_eq!(p.vsync, Some(false));
        assert_eq!(p.output_height, Some(0));
        assert_eq!(p.dlss_mode, Some(0));
        assert_eq!(p.fsr_mode, None);
        validate_profile(&p).unwrap();
        for invalid in [
            Profile { output_height: Some(768), ..p.clone() },
            Profile { dlss_mode: Some(5), ..p.clone() },
            Profile { fsr_mode: Some(5), ..p.clone() },
        ] {
            assert!(validate_profile(&invalid).is_err());
        }
    }

    #[test]
    fn sparse_override_preserves_false_zero_and_follows_new_globals() {
        let game: GameProfile = serde_json::from_str(r#"{"vsync":false,"outputHeight":0}"#).unwrap();
        let mut global = Profile { kbm: true, model: "series-x".into(), upscaler: "dlss".into(), gpu_debug: true, ..Profile::default() };
        let p = game.effective(&global).unwrap();
        assert_eq!(p.vsync, Some(false));
        assert_eq!(p.output_height, Some(0));
        assert!(p.kbm && p.gpu_debug);
        assert_eq!(p.upscaler, "auto");
        global.model = "series-s".into();
        global.kbm = false;
        global.gpu_debug = false;
        let p = game.effective(&global).unwrap();
        assert_eq!(p.model, "series-s");
        assert!(!p.kbm && !p.gpu_debug);
        assert_eq!(p.vsync, Some(false));
        assert_eq!(serde_json::to_value(&game).unwrap(), serde_json::json!({"vsync":false,"outputHeight":0}));
        for bad in [r#"{"bogus":true}"#, r#"{"localPlayers":0}"#, r#"{"kbm":null}"#] {
            assert!(serde_json::from_str::<GameProfile>(bad).unwrap().effective(&global).is_err());
        }
    }

    #[test]
    fn achievement_toast_position_is_global_only_and_preserves_explicit_zero() {
        let old: Profile = serde_json::from_str(r#"{"kbm":true}"#).unwrap();
        assert_eq!(old.achievement_toast_position, None);
        let migrated = GameProfile::legacy(old);
        assert!(!migrated.0.contains_key("achievementToastPosition"));
        let game: GameProfile = serde_json::from_str(r#"{"vsync":false}"#).unwrap();
        for position in 0..=5 {
            let global = Profile { achievement_toast_position: Some(position), ..Profile::default() };
            validate_profile(&global).unwrap();
            assert_eq!(game.effective(&global).unwrap().achievement_toast_position, Some(position));
            assert_eq!(migrated.effective(&global).unwrap().achievement_toast_position, Some(position));
        }
        assert!(validate_profile(&Profile { achievement_toast_position: Some(6), ..Profile::default() }).is_err());
        let bad: GameProfile = serde_json::from_str(r#"{"achievementToastPosition":0}"#).unwrap();
        assert!(bad.effective(&Profile::default()).is_err());
        let config = ConfigFile { defaults: Profile { achievement_toast_position: Some(2), ..Profile::default() }, ..ConfigFile::default() };
        let persisted = serde_json::to_value(config).unwrap();
        assert!(persisted["defaults"].get("achievementToastPosition").is_none());
    }

    #[test]
    fn shader_notice_position_is_global_only() {
        let old: Profile = serde_json::from_str(r#"{"kbm":true}"#).unwrap();
        assert_eq!(old.shader_notice_position, None);
        let migrated = GameProfile::legacy(old);
        assert!(!migrated.0.contains_key("shaderNoticePosition"));
        let game: GameProfile = serde_json::from_str(r#"{"vsync":false}"#).unwrap();
        for position in 0..=5 {
            let global = Profile { shader_notice_position: Some(position), ..Profile::default() };
            validate_profile(&global).unwrap();
            assert_eq!(game.effective(&global).unwrap().shader_notice_position, Some(position));
            assert_eq!(migrated.effective(&global).unwrap().shader_notice_position, Some(position));
        }
        let invalid = Profile { shader_notice_position: Some(6), ..Profile::default() };
        assert_eq!(validate_profile(&invalid).unwrap_err(), "Unknown shader compilation position.");
        let bad: GameProfile = serde_json::from_str(r#"{"shaderNoticePosition":0}"#).unwrap();
        assert_eq!(bad.effective(&Profile::default()).unwrap_err(), "Shader compilation position is a global setting.");
    }

    #[test]
    fn legacy_profiles_remain_full_and_keep_old_launch_values() {
        let old: Profile = serde_json::from_str(r#"{"vsync":false,"model":"series-x"}"#).unwrap();
        let game = GameProfile::legacy(old.clone());
        let global = Profile { kbm: true, model: "series-s".into(), gpu_debug: true, fullscreen: Some(true), ..Profile::default() };
        assert_eq!(game.effective(&global).unwrap(), old);
    }

    #[test]
    fn reload_picks_up_native_edits_after_one_time_migration() {
        let folder = std::env::temp_dir().join(format!(
            "sludgemu-settings-test-{}-{}",
            std::process::id(),
            ID_COUNTER.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir(&folder).unwrap();
        struct RemoveFolder(PathBuf);
        impl Drop for RemoveFolder {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = RemoveFolder(folder.clone());
        let config = folder.join("launcher.json");
        let settings = folder.join("settings.ini");
        std::fs::write(
            &config,
            r#"{"version":1,"defaults":{"upscaler":"fsr","gpuDebug":true,"console":true,"localPlayers":4,"lanPort":1024,"kbm":true},"titles":[],"profiles":{"game":{"vsync":false,"gpuDebug":false}},"hotkeys":{"overlay":"F2","settings":"F3"}}"#,
        ).unwrap();
        let before = std::fs::read(&config).unwrap();
        let initial = with_config_paths(&config, &settings, false, |cfg| Ok(cfg.defaults.clone())).unwrap();
        assert_eq!(std::fs::read(config.with_extension("v1.0.bak")).unwrap(), before);
        assert_eq!(initial.upscaler, "fsr");
        assert!(initial.gpu_debug);
        std::fs::write(&settings, "dlss=1\ngpu_debug=0\nvsync=1\nhud_x=500\n").unwrap();

        with_config_paths(&config, &settings, false, |cfg| {
            assert_eq!(cfg.version, CONFIG_VERSION);
            assert_eq!(cfg.defaults.upscaler, "dlss");
            assert!(!cfg.defaults.gpu_debug);
            assert_eq!(cfg.defaults.vsync, Some(true));
            assert!(cfg.defaults.console);
            assert_eq!(cfg.defaults.local_players, 4);
            assert_eq!(cfg.defaults.lan_port, 1024);
            assert!(cfg.defaults.kbm);
            assert!(!cfg.offline_saves);
            assert_eq!(cfg.profiles["game"].effective(&cfg.defaults).unwrap().vsync, Some(false));
            assert_eq!(cfg.hotkeys.overlay, "F2");
            Ok(())
        }).unwrap();
        with_config_paths(&config, &settings, true, |cfg| {
            cfg.defaults.vsync = Some(false);
            cfg.defaults.upscaler = "auto".into();
            cfg.offline_saves = true;
            Ok(())
        }).unwrap();
        assert!(load_config(&config).unwrap().offline_saves);
        assert_eq!(
            std::fs::read_to_string(&settings).unwrap(),
            "dlss=1\ngpu_debug=0\nvsync=0\nhud_x=500\n",
        );
        // Same config path used by save_defaults, get_state and launch_title.
        with_config_paths(&config, &settings, true, |cfg| {
            assert_eq!(cfg.defaults.achievement_toast_position, None);
            assert_eq!(cfg.defaults.shader_notice_position, None);
            cfg.defaults.achievement_toast_position = Some(0);
            cfg.defaults.shader_notice_position = Some(5);
            Ok(())
        }).unwrap();
        assert_eq!(std::fs::read_to_string(&settings).unwrap(), "dlss=1\ngpu_debug=0\nvsync=0\nhud_x=500\nachievement_toast_position=0\nshader_notice_position=5\n");
        let saved = std::fs::read_to_string(&config).unwrap();
        assert!(serde_json::from_str::<serde_json::Value>(&saved).unwrap()["defaults"].get("shaderNoticePosition").is_none());
        with_config_paths(&config, &settings, false, |cfg| {
            assert_eq!(cfg.defaults.achievement_toast_position, Some(0));
            assert_eq!(cfg.profiles["game"].effective(&cfg.defaults).unwrap().achievement_toast_position, Some(0));
            assert_eq!(cfg.defaults.shader_notice_position, Some(5));
            assert_eq!(cfg.profiles["game"].effective(&cfg.defaults).unwrap().shader_notice_position, Some(5));
            Ok(())
        }).unwrap();
        with_config_paths(&config, &settings, true, |cfg| {
            cfg.defaults.achievement_toast_position = None;
            cfg.defaults.shader_notice_position = None;
            Ok(())
        }).unwrap();
        assert_eq!(std::fs::read_to_string(&settings).unwrap(), "dlss=1\ngpu_debug=0\nvsync=0\nhud_x=500\n");
    }

    #[test]
    fn library_metadata_preserves_legacy_profiles_and_native_settings() {
        let folder = std::env::temp_dir().join(format!(
            "sludgemu-library-test-{}-{}",
            std::process::id(), ID_COUNTER.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir(&folder).unwrap();
        struct RemoveFolder(PathBuf);
        impl Drop for RemoveFolder {
            fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
        }
        let _cleanup = RemoveFolder(folder.clone());
        let config = folder.join("launcher.json");
        let settings = folder.join("settings.ini");
        std::fs::write(&config, r#"{"version":2,"defaults":{},"titles":[{
            "id":"0123456789abcdef0123456789abcdef","pathLabel":"old/game.exe",
            "kind":"exe","displayName":"Test game","titleId":"ABCD1234",
            "storeId":"","publisher":"","description":"","version":"","exeName":"game.exe","addedAt":42
        }],"profiles":{"0123456789abcdef0123456789abcdef":{"vsync":false,"model":"series-x"}}}"#).unwrap();
        std::fs::write(&settings, "dlss=1\nvsync=1\nhud_x=500\n").unwrap();
        let original_settings = std::fs::read(&settings).unwrap();
        with_library_paths(&config, &settings, |cfg| {
            assert!(!cfg.titles[0].favorite);
            assert_eq!(cfg.titles[0].last_played_at, None);
            cfg.titles[0].favorite = true;
            cfg.titles[0].last_played_at = Some(1700000000);
            Ok(())
        }).unwrap();
        assert_eq!(std::fs::read(&settings).unwrap(), original_settings);
        let saved = load_config(&config).unwrap();
        assert_eq!(saved.version, CONFIG_VERSION);
        assert!(saved.titles[0].favorite);
        assert_eq!(saved.titles[0].last_played_at, Some(1700000000));
        assert_eq!(saved.titles[0].added_at, 42);
        assert_eq!(saved.profiles[&saved.titles[0].id].effective(&saved.defaults).unwrap().vsync, Some(false));
        // Current library writes leave even externally changed settings untouched.
        std::fs::write(&settings, "dlss=1\nvsync=0\nhud_x=42\n").unwrap();
        with_library_paths(&config, &settings, |cfg| {
            cfg.titles[0].favorite = false;
            cfg.titles[0].path_label = "moved/game.exe".into();
            Ok(())
        }).unwrap();
        assert_eq!(std::fs::read_to_string(&settings).unwrap(), "dlss=1\nvsync=0\nhud_x=42\n");
        let saved = load_config(&config).unwrap();
        assert_eq!(saved.titles[0].id, "0123456789abcdef0123456789abcdef");
        assert_eq!(saved.titles[0].path_label, "moved/game.exe");
        assert!(!saved.titles[0].favorite);
        assert_eq!(saved.titles[0].last_played_at, Some(1700000000));
        assert!(saved.profiles.contains_key(&saved.titles[0].id));
    }

    #[test]
    fn hotkeys_must_be_known_and_distinct() {
        validate_hotkeys(&Hotkeys::default()).unwrap();
        let mut h = Hotkeys::default();
        h.settings = "F2".to_string();
        validate_hotkeys(&h).unwrap();
        h.settings = "Insert".to_string();
        assert!(validate_hotkeys(&h).is_err());
        h.settings = "F1".to_string();
        assert!(validate_hotkeys(&h).is_err());
        h.settings = "F9".to_string();
        assert!(validate_hotkeys(&h).is_err());
        h.settings = "F10".to_string();
        assert!(validate_hotkeys(&h).is_err());
    }

    #[test]
    fn validates_utf8_buffer_boundaries() {
        let mut p = Profile {
            watch_write: "é".repeat(63) + "x",
            trace_exec: "😀".repeat(63) + "xyz",
            ..Profile::default()
        };
        validate_profile(&p).unwrap();
        p.watch_write.push('x');
        assert!(validate_profile(&p).is_err());
        p.watch_write.pop();
        p.trace_exec.push('x');
        assert!(validate_profile(&p).is_err());
    }

    #[test]
    fn rejects_unknown_enums_and_control_chars() {
        let mut p = Profile::default();
        p.model = "series-z".to_string();
        assert!(validate_profile(&p).is_err());
        let mut p = Profile::default();
        p.overlay = "yes".to_string();
        assert!(validate_profile(&p).is_err());
        let mut p = Profile::default();
        p.watch_write = "bad\u{0007}".to_string();
        assert!(validate_profile(&p).is_err());
        let mut p = Profile::default();
        p.title_args = "a\tb".to_string();
        assert!(validate_profile(&p).is_ok());
    }

    #[test]
    fn id_validation_blocks_traversal() {
        assert!(validate_id(&"a".repeat(32)).is_ok());
        assert!(validate_id("../..").is_err());
        assert!(validate_id(&"A".repeat(32)).is_err());
        assert!(validate_id(&"g".repeat(32)).is_err());
        assert!(validate_id("").is_err());
    }

    #[test]
    fn generated_ids_are_unique_hex() {
        let mut seen = BTreeSet::new();
        for _ in 0..16 {
            let id = generate_id(Path::new(r"C:\games\x.exe"), &seen);
            assert_eq!(id.len(), 32);
            assert!(seen.insert(id));
        }
    }
}
