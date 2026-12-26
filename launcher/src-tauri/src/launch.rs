use crate::config::{validate_hotkeys, validate_profile, Hotkeys, Profile, TitleEntry};
use crate::paths::{canonical_stripped, check_max_path};
use std::path::{Path, PathBuf};
use std::io::Write;
use std::process::{Command, Stdio};

#[derive(serde::Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum AccountMode {
    Offline,
    Profile,
    Native,
    Linked,
}

fn spawn_runtime(command: &mut Command, snapshot: Option<&[u8]>) -> Result<std::process::Child, String> {
    if snapshot.is_some() {
        command.stdin(Stdio::piped());
    }
    let mut child = command.spawn().map_err(|e| format!("Cannot start sludgemu.exe: {}", e))?;
    if let Some(bytes) = snapshot {
        let mut pipe = child.stdin.take().ok_or("Missing launcher profile pipe.")?;
        pipe.write_all(&(bytes.len() as u32).to_le_bytes())
            .and_then(|_| pipe.write_all(bytes))
            .map_err(|_| "The runtime did not accept the selected profile.")?;
    }
    Ok(child)
}

/// Option order matters to the native parser in src/main.cpp: all
/// sludgemu options first, the title path as first positional, then
/// "--" and the title's own arguments. Defaults the native side already
/// applies (auto model, automatic upscaler, info log level) are omitted, so
/// a default profile invokes sludgemu with only the title path.
pub fn build_args(p: &Profile, title_path: &str) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    if p.model != "auto" {
        args.push(format!("--model={}", p.model));
    }
    // "auto" emits nothing: the native side prefers DLSS Quality where the
    // GPU supports it and falls back to FidelityFX. An explicit choice is
    // passed through, so it also overrides a saved in-game preference.
    if p.upscaler != "auto" {
        args.push(format!("--upscaler={}", p.upscaler));
    }
    if p.log_level != "info" {
        args.push(format!("--log-level={}", p.log_level));
    }
    if p.kbm {
        args.push("--kbm".to_string());
    }
    if p.console {
        args.push("--console".to_string());
    }
    if p.gpu_debug {
        args.push("--gpu-debug".to_string());
    }
    if p.gpu_dred {
        args.push("--gpu-dred".to_string());
    }
    if p.gpu_serialize {
        args.push("--gpu-serialize".to_string());
    }
    if p.gpu_warp {
        args.push("--gpu-warp".to_string());
    }
    if p.frame_stats {
        args.push("--frame-stats".to_string());
    }
    if p.no_warm_pipelines {
        args.push("--no-warm-pipelines".to_string());
    }
    if p.frame_dump_at > 0 {
        args.push(format!("--frame-dump-at={}", p.frame_dump_at));
    } else if p.frame_dump {
        args.push("--frame-dump".to_string());
    }
    if p.break_on_stub {
        args.push("--break-on-stub".to_string());
    }
    if p.profile {
        args.push("--profile".to_string());
    }
    if p.dump_threads_after > 0 {
        args.push(format!("--dump-threads-after={}", p.dump_threads_after));
    }
    let watch = p.watch_write.trim();
    if !watch.is_empty() {
        args.push(format!("--watch-write={}", watch));
    }
    let trace = p.trace_exec.trim();
    if !trace.is_empty() {
        args.push(format!("--trace-exec={}", trace));
    }
    args.push(title_path.to_string());
    let extra: Vec<String> = p
        .title_args
        .split_whitespace()
        .map(|s| s.to_string())
        .collect();
    if !extra.is_empty() {
        args.push("--".to_string());
        args.extend(extra);
    }
    args
}

/// Only environment variables the native runtime already reads, verified
/// against src/gpu/shader_programs.cpp and src/gpu/overlay.cpp:
/// SLUDGE_OVERLAY (any value not starting with '0' enables the overlay),
/// SLUDGE_SHADER_CACHE ('0' disables the persistent cache),
/// SLUDGE_SHADER_BACKEND (dxil|hlsl), SLUDGE_DXIL_VALIDATE ('1' loads
/// dxil.dll from beside sludgemu.exe and validates every container).
/// "inherit" sets nothing, so the launcher's inherited environment
/// (including a preset SLUDGE_OVERLAY=1 from the invoking shell) passes
/// through unchanged. There is deliberately no CLI flag for overlay.
pub fn build_env(p: &Profile) -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = Vec::new();
    if p.local_players != 1 {
        env.push(("SLUDGE_LOCAL_PLAYERS".to_string(), p.local_players.to_string()));
    }
    if p.lan_port != 0 {
        env.push(("SLUDGE_LAN_PORT".to_string(), p.lan_port.to_string()));
    }
    match p.overlay.as_str() {
        "on" => env.push(("SLUDGE_OVERLAY".to_string(), "1".to_string())),
        "off" => env.push(("SLUDGE_OVERLAY".to_string(), "0".to_string())),
        _ => {}
    }
    match p.shader_cache.as_str() {
        "on" => env.push(("SLUDGE_SHADER_CACHE".to_string(), "1".to_string())),
        "off" => env.push(("SLUDGE_SHADER_CACHE".to_string(), "0".to_string())),
        _ => {}
    }
    if p.shader_backend != "inherit" {
        env.push((
            "SLUDGE_SHADER_BACKEND".to_string(),
            p.shader_backend.clone(),
        ));
    }
    if p.dxil_validate {
        env.push(("SLUDGE_DXIL_VALIDATE".to_string(), "1".to_string()));
    }
    env
}

/// The overlay/settings shortcut pair the native window reads at startup
/// (SLUDGE_OVERLAY_KEY, SLUDGE_SETTINGS_KEY). Always emitted, so the pair
/// shown in Settings is what the next launch uses even when the invoking
/// shell presets different values.
pub fn build_hotkey_env(hotkeys: &Hotkeys) -> Vec<(String, String)> {
    vec![
        ("SLUDGE_OVERLAY_KEY".to_string(), hotkeys.overlay.clone()),
        ("SLUDGE_SETTINGS_KEY".to_string(), hotkeys.settings.clone()),
    ]
}

fn exe_candidate() -> Result<PathBuf, String> {
    let exe = std::env::current_exe()
        .map_err(|e| format!("Cannot locate the launcher executable: {}", e))?;
    let dir = exe
        .parent()
        .ok_or_else(|| "Launcher executable has no parent folder.".to_string())?;
    Ok(dir.join("sludgemu.exe"))
}

pub fn sludgemu_exe() -> Result<PathBuf, String> {
    let candidate = exe_candidate()?;
    let canonical = canonical_stripped(&candidate).map_err(|_| {
        format!(
            "sludgemu.exe not found beside the launcher (expected: {})",
            candidate.display()
        )
    })?;
    if !canonical.is_file() {
        return Err(format!(
            "sludgemu.exe not found beside the launcher (expected: {})",
            candidate.display()
        ));
    }
    Ok(canonical)
}

/// Re-validates the title at launch time: the package configuration may
/// have changed since the title was added, so the canonical package and
/// executable are resolved fresh (executable path inside the package,
/// MAX_PATH). A package is launched by its folder: the native side reads
/// MicrosoftGame.Config beside the path it is given, and the executable may
/// sit in a subfolder of the package. First-generation Xbox One packages have
/// no such file and are launched by their executable.
fn resolve_launch_target(entry: &TitleEntry) -> Result<PathBuf, String> {
    let resolved = crate::title::resolve_for_add(Path::new(&entry.path_label))?;
    check_max_path(&resolved.dir, "Title")?;
    check_max_path(&resolved.exe_path, "Title executable")?;
    Ok(if resolved.kind == "package" && crate::title::has_config(&resolved.dir) {
        resolved.dir
    } else {
        resolved.exe_path
    })
}

/// Spawns the native runtime beside the launcher and returns its pid as
/// soon as the process exists; the caller closes the launcher on that
/// success. No grace-period sleep: an immediate native exit is the
/// title's own error path (it shows its own dialog and logs), exactly as
/// with a direct invocation. The child inherits this process's
/// environment; only the allowlisted overrides above are added. The
/// working directory is the runtime folder, never the title folder, so
/// relative paths the native side resolves at startup behave as they do
/// for a direct launch from the runtime folder (the native side moves
/// into the title directory itself once the title is resolved).
pub fn launch_blocking(
    entry: &TitleEntry,
    profile: &Profile,
    hotkeys: &Hotkeys,
    mode: AccountMode,
) -> Result<u32, String> {
    validate_profile(profile)?;
    validate_hotkeys(hotkeys)?;
    let exe = sludgemu_exe()?;
    let title_exe = resolve_launch_target(entry)?;
    let args = build_args(profile, &title_exe.display().to_string());
    let mut command = Command::new(&exe);
    let snapshot = match mode {
        AccountMode::Profile => {
            command.arg("--launcher-profile");
            Some(crate::account::selection()?)
        }
        AccountMode::Offline => None,
        AccountMode::Native | AccountMode::Linked => {
            if !exe.with_file_name("sludgemu_account.dll").is_file() {
                return Err("Native Xbox sign-in requires the optional Windows GDK account DLL.".into());
            }
            if matches!(mode, AccountMode::Linked) {
                command.arg("--xbox-sign-in-selected");
                Some(crate::account::selection()?)
            } else {
                command.arg("--xbox-sign-in");
                None
            }
        }
    };
    command.args(&args);
    // Automatic means the GDK preference, not the invoking shell's port or seat overrides.
    command.env_remove("SLUDGE_LAN_PORT").env_remove("SLUDGE_LOCAL_PLAYERS");
    // Credentials never belong to a saved profile.
    crate::achievements::configure(&mut command);
    for (key, value) in build_env(profile).into_iter().chain(build_hotkey_env(hotkeys)) {
        command.env(key, value);
    }
    if let Some(dir) = exe.parent() {
        if dir.is_dir() {
            command.current_dir(dir);
        }
    }
    let payload = match (mode, snapshot.as_ref()) {
        (AccountMode::Linked, Some(bytes)) => Some(crate::account::xbox_selector(bytes)?),
        (_, snapshot) => snapshot.map(|bytes| bytes.as_slice()),
    };
    let child = spawn_runtime(&mut command, payload)?;
    Ok(child.id())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotkey_env_carries_the_selected_pair() {
        let hotkeys = Hotkeys {
            overlay: "F5".to_string(),
            settings: "Home".to_string(),
        };
        assert_eq!(
            build_hotkey_env(&hotkeys),
            vec![
                ("SLUDGE_OVERLAY_KEY".to_string(), "F5".to_string()),
                ("SLUDGE_SETTINGS_KEY".to_string(), "Home".to_string()),
            ]
        );
    }

    #[test]
    fn default_profile_passes_only_the_title() {
        let args = build_args(&Profile::default(), r"C:\games\title.exe");
        assert_eq!(args, vec![r"C:\games\title.exe".to_string()]);
    }

    #[test]
    fn automatic_upscaler_emits_no_flag_but_explicit_choices_do() {
        let mut p = Profile::default();
        assert_eq!(p.upscaler, "auto");
        p.upscaler = "fsr".to_string();
        assert_eq!(
            build_args(&p, r"C:\games\pkg"),
            vec!["--upscaler=fsr".to_string(), r"C:\games\pkg".to_string()]
        );
        p.upscaler = "dlss".to_string();
        assert_eq!(
            build_args(&p, r"C:\games\pkg"),
            vec!["--upscaler=dlss".to_string(), r"C:\games\pkg".to_string()]
        );
    }

    #[test]
    fn local_play_profile_round_trip() {
        let mut p: Profile = serde_json::from_str(r#"{"model":"auto"}"#).unwrap();
        assert_eq!((p.local_players, p.lan_port), (1, 0));
        p.local_players = 4;
        p.lan_port = 65535;
        let restored: Profile = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert!(validate_profile(&restored).is_ok());
        assert_eq!(build_env(&restored), vec![("SLUDGE_LOCAL_PLAYERS".into(), "4".into()),
                                             ("SLUDGE_LAN_PORT".into(), "65535".into())]);
        p.lan_port = 1023;
        assert!(validate_profile(&p).is_err());
        p.lan_port = 0;
        p.local_players = 5;
        assert!(validate_profile(&p).is_err());
    }

    #[test]
    fn full_profile_order_matches_native_parser() {
        let mut p = Profile::default();
        p.model = "series-s".to_string();
        p.upscaler = "dlss".to_string();
        p.log_level = "debug".to_string();
        p.kbm = true;
        p.console = true;
        p.gpu_debug = true;
        p.frame_dump_at = 30;
        p.dump_threads_after = 10;
        p.watch_write = "game.exe+0x1000".to_string();
        p.title_args = "-windowed  extra".to_string();
        let args = build_args(&p, r"C:\games\pkg");
        assert_eq!(
            args,
            vec![
                "--model=series-s",
                "--upscaler=dlss",
                "--log-level=debug",
                "--kbm",
                "--console",
                "--gpu-debug",
                "--frame-dump-at=30",
                "--dump-threads-after=10",
                "--watch-write=game.exe+0x1000",
                r"C:\games\pkg",
                "--",
                "-windowed",
                "extra",
            ]
        );
    }

    #[test]
    fn env_inherit_sets_nothing_and_overlay_maps_to_env_only() {
        assert!(build_env(&Profile::default()).is_empty());
        let mut p = Profile::default();
        p.overlay = "on".to_string();
        assert_eq!(
            build_env(&p),
            vec![("SLUDGE_OVERLAY".to_string(), "1".to_string())]
        );
        p.overlay = "off".to_string();
        assert_eq!(
            build_env(&p),
            vec![("SLUDGE_OVERLAY".to_string(), "0".to_string())]
        );
    }
}
