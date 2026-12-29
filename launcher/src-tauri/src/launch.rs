use crate::config::{validate_hotkeys, validate_profile, Hotkeys, Profile, TitleEntry};
use crate::paths::{canonical_stripped, check_max_path};
use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

#[derive(serde::Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
#[repr(u32)]
pub enum AccountMode {
    Offline = 0,
    Profile = 1,
    Native = 2,
    Linked = 3,
}

pub fn sludgemu_exe() -> Result<PathBuf, String> {
    let candidate = std::env::current_exe()
        .map(|path| path.with_file_name("sludgemu-runtime.exe"))
        .map_err(|e| format!("Cannot locate sludgemu: {e}"))?;
    if !candidate.is_file() {
        return Err(format!("Runtime not found: {}", candidate.display()));
    }
    canonical_stripped(&candidate)
}

/// Resolve again at launch: the package's manifest, executable or links may have changed.
fn resolve_launch_target(entry: &TitleEntry) -> Result<PathBuf, String> {
    let resolved = crate::title::resolve_for_add(Path::new(&entry.path_label))?;
    check_max_path(&resolved.dir, "Title")?;
    check_max_path(&resolved.exe_path, "Title executable")?;
    // The native runtime reads MicrosoftGame.Config at the package root even
    // when the executable is in a subfolder. Xbox One packages without a
    // config launch by executable instead.
    Ok(if resolved.kind == "package" && crate::title::has_config(&resolved.dir) {
        resolved.dir
    } else {
        resolved.exe_path
    })
}

// v2 wire format, decoded in src/session.cpp: little-endian u32 header,
// twelve NUL-terminated UTF-16 fields (v3 appends an offline gamertag), then an optional length-prefixed account
// payload. The pipe EOF commits a complete packet; no settings go on argv.
const TEXT_UNITS_OFFSET: usize = 19 * 4;
const HEADER_BYTES: usize = 26 * 4;

fn encode(title: &Path, p: &Profile, keys: &Hotkeys, mode: AccountMode, offline_gamertag: Option<&str>) -> Vec<u8> {
    let gamertag = matches!(mode, AccountMode::Offline).then_some(offline_gamertag).flatten();
    let fields = [
        p.model.as_str(),
        &p.upscaler,
        &p.log_level,
        p.watch_write.trim(),
        p.trace_exec.trim(),
        &p.title_args,
        &p.overlay,
        &p.shader_cache,
        &p.shader_backend,
        &keys.overlay,
        &keys.settings,
    ];
    let text_capacity = title.as_os_str().len() + 1 + fields.iter().map(|s| s.len() + 1).sum::<usize>();
    let mut bytes = Vec::with_capacity(HEADER_BYTES + text_capacity * 2);
    for value in [
        if gamertag.is_some() { 3 } else { 2 },
        p.console as u32,
        p.break_on_stub as u32,
        p.gpu_warp as u32,
        p.profile as u32,
        p.frame_dump as u32,
        p.frame_dump_at,
        p.dump_threads_after,
        p.gpu_debug as u32,
        p.gpu_dred as u32,
        p.gpu_serialize as u32,
        p.frame_stats as u32,
        p.no_warm_pipelines as u32,
        p.dxil_validate as u32,
        p.fullscreen.map(u32::from).unwrap_or(u32::MAX),
        p.vsync.map(u32::from).unwrap_or(u32::MAX),
        p.output_height.unwrap_or(u32::MAX),
        p.dlss_mode.unwrap_or(u32::MAX),
        p.fsr_mode.unwrap_or(u32::MAX),
        0, // UTF-16 unit count, filled in below.
        mode as u32,
        0, // no_store_patches (CLI only)
        0, // warm_all_pipelines (CLI only)
        p.kbm as u32,
        u32::from(p.local_players),
        u32::from(p.lan_port),
    ] {
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend(title.as_os_str().encode_wide().chain([0]).flat_map(u16::to_le_bytes));
    for field in fields {
        bytes.extend(field.encode_utf16().chain([0]).flat_map(u16::to_le_bytes));
    }
    if let Some(name) = gamertag {
        bytes.extend(name.encode_utf16().chain([0]).flat_map(u16::to_le_bytes));
    }
    let text_units = ((bytes.len() - HEADER_BYTES) / 2) as u32;
    bytes[TEXT_UNITS_OFFSET..TEXT_UNITS_OFFSET + 4].copy_from_slice(&text_units.to_le_bytes());
    bytes
}

pub fn start(entry: &TitleEntry, profile: &Profile, hotkeys: &Hotkeys, mode: AccountMode, offline_gamertag: Option<&str>) -> Result<Child, String> {
    crate::config::validate_offline_gamertag(offline_gamertag)?;
    validate_profile(profile)?;
    validate_hotkeys(hotkeys)?;
    let exe = sludgemu_exe()?;
    let target = resolve_launch_target(entry)?;
    if matches!(mode, AccountMode::Native | AccountMode::Linked)
        && !exe.with_file_name("sludgemu_account.dll").is_file()
    {
        return Err("Native Xbox sign-in requires the optional Windows GDK account DLL.".into());
    }
    let snapshot = match mode {
        AccountMode::Profile | AccountMode::Linked => Some(crate::account::selection()?),
        AccountMode::Offline | AccountMode::Native => None,
    };
    let payload = match (mode, snapshot.as_deref()) {
        (AccountMode::Linked, Some(bytes)) => Some(crate::account::xbox_selector(bytes)?),
        (_, snapshot) => snapshot.map(Vec::as_slice),
    };
    let request = encode(&target, profile, hotkeys, mode, offline_gamertag);
    let mut command = Command::new(&exe);
    // Credentials never belong to a saved profile or a launch preview.
    crate::achievements::configure(&mut command);
    let mut child = command
        .current_dir(exe.parent().unwrap())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Cannot start sludgemu-runtime.exe: {e}"))?;
    let mut input = child.stdin.take().unwrap();
    let sent = input.write_all(&request).and_then(|()| {
        if let Some(bytes) = payload {
            input.write_all(&(bytes.len() as u32).to_le_bytes())?;
            input.write_all(bytes)?;
        }
        Ok(())
    });
    drop(input);
    if let Err(e) = sent {
        let _ = child.wait();
        return Err(format!("Cannot send launch settings: {e}"));
    }
    Ok(child)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_tag_is_v3_only_for_offline_and_uses_utf16_fields() {
        let title = Path::new(r"C:\games\title.exe");
        let profile = Profile::default();
        let keys = Hotkeys::default();
        let name = "A😀é";
        let old = encode(title, &profile, &keys, AccountMode::Offline, None);
        let custom = encode(title, &profile, &keys, AccountMode::Offline, Some(name));
        assert_eq!(&old[..4], &2u32.to_le_bytes());
        assert_eq!(&custom[..4], &3u32.to_le_bytes());
        let tail = name.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        assert!(custom.ends_with(&tail));
        let count = u32::from_le_bytes(custom[TEXT_UNITS_OFFSET..TEXT_UNITS_OFFSET + 4].try_into().unwrap());
        assert_eq!(count as usize * 2, custom.len() - HEADER_BYTES);
        for mode in [AccountMode::Profile, AccountMode::Native, AccountMode::Linked] {
            assert_eq!(encode(title, &profile, &keys, mode, Some(name)), encode(title, &profile, &keys, mode, None));
        }
    }

    #[test]
    fn request_preserves_inherit_zero_account_mode_and_utf16_boundaries() {
        let title = r"C:\games\遊🎮\title.exe";
        let profile = Profile {
            kbm: true,
            local_players: 3,
            lan_port: 1024,
            title_args: "--literal 🎮".into(),
            fullscreen: Some(false),
            dlss_mode: Some(0),
            ..Profile::default()
        };
        let stream = encode(Path::new(title), &profile, &Hotkeys::default(), AccountMode::Linked, Some("Ignored"));
        let read_u32 = |index: usize| {
            u32::from_le_bytes(stream[4 * index..4 * index + 4].try_into().unwrap())
        };
        assert_eq!(read_u32(0), 2);
        assert_eq!(read_u32(14), 0);
        assert_eq!(read_u32(15), u32::MAX);
        assert_eq!(read_u32(17), 0);
        assert_eq!(read_u32(19) as usize * 2, stream.len() - HEADER_BYTES);
        assert_eq!(read_u32(20), 3);
        assert_eq!(read_u32(23), 1);
        assert_eq!(read_u32(24), 3);
        assert_eq!(read_u32(25), 1024);
        let text = stream[HEADER_BYTES..]
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect::<Vec<_>>();
        let fields = String::from_utf16(&text).unwrap();
        let fields = fields.split_terminator('\0').collect::<Vec<_>>();
        assert_eq!(fields, [title, "auto", "auto", "info", "", "", "--literal 🎮", "inherit", "inherit", "inherit", "Insert", "Home"]);
    }
}
