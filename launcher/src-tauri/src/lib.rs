mod account;
mod appearance_theme;
mod achievements;
mod cloud_saves;
mod friends;
mod artwork;
mod config;
mod diag;
mod dlss;
mod launch;
mod local_saves;
mod paths;
mod session;
mod title;
mod xbox;

use config::{find_title, generate_id, validate_hotkeys, validate_id, validate_profile, Hotkeys, Profile};
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::PathBuf;

/// All filesystem and config work runs in spawn_blocking: sync Tauri
/// commands execute on the main thread, and parsing the whole config or
/// scanning a package directory must never block the UI.
#[tauri::command]
async fn get_state(app: tauri::AppHandle) -> Result<config::LauncherState, String> {
    tauri::async_runtime::spawn_blocking(move || config::load_state(&app))
        .await
        .map_err(|e| format!("Load failed: {}", e))?
}

/// Independent from game defaults: changing appearance never saves a pending
/// settings draft or rewrites game configuration while a title is running.
#[tauri::command]
async fn get_appearance_theme() -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(|| appearance_theme::load().to_owned())
        .await
        .map_err(|e| format!("Cannot load appearance: {e}"))
}

#[tauri::command]
async fn save_appearance_theme(theme: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || appearance_theme::save(&theme))
        .await
        .map_err(|e| format!("Cannot save appearance: {e}"))?
}

fn add_title_with_path(
    app: &tauri::AppHandle,
    input: &std::path::Path,
) -> Result<Option<config::TitleEntry>, String> {
    let resolved = title::resolve_for_add(input)?;
    let stored_for_entry = title::stored_path(&resolved);
    let executable_sha256 = title::identity_fingerprint(&resolved)?;
    let stored_label = stored_for_entry.display().to_string();
    let entry = config::with_config(app, true, |cfg| {
        if let Some(existing) = cfg.titles.iter().find(|t| t.path_label == stored_label) {
            return Ok(Some(existing.clone()));
        }
        let existing_ids: BTreeSet<String> = cfg.titles.iter().map(|t| t.id.clone()).collect();
        let id = generate_id(stored_for_entry, &existing_ids);
        let entry = config::TitleEntry {
            id: id.clone(),
            path_label: stored_label.clone(),
            kind: resolved.kind.clone(),
            display_name: resolved.meta.display_name.clone(),
            title_id: resolved.meta.title_id.clone(),
            store_id: resolved.meta.store_id.clone(),
            publisher: resolved.meta.publisher.clone(),
            description: resolved.meta.description.clone(),
            version: resolved.meta.version.clone(),
            exe_name: resolved.exe_name.clone(),
            added_at: config::now_unix(),
            favorite: false,
            last_played_at: None,
            executable_sha256,
        };
        // No profile entry: the title follows the global defaults until the
        // user saves a per-game override (existing entries are preserved).
        cfg.titles.push(entry.clone());
        Ok(Some(entry))
    })?;
    Ok(entry)
}

#[tauri::command]
async fn add_title_from_picker(
    app: tauri::AppHandle,
    kind: String,
) -> Result<Option<config::TitleEntry>, String> {
    if kind != "exe" && kind != "folder" {
        return Err("Unknown picker kind.".to_string());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let picked: Option<PathBuf> = if kind == "exe" {
            rfd::FileDialog::new()
                .set_title("Choose title executable")
                .add_filter("Executable", &["exe"])
                .pick_file()
        } else {
            rfd::FileDialog::new()
                .set_title("Choose title package folder")
                .pick_folder()
        };
        match picked {
            Some(path) => add_title_with_path(&app, &path),
            None => Ok(None),
        }
    })
    .await
    .map_err(|e| format!("Title picker failed: {}", e))?
}

#[tauri::command]
async fn set_title_favorite(app: tauri::AppHandle, id: String, favorite: bool) -> Result<config::TitleEntry, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        config::with_library_config(&app, |cfg| {
            let entry = cfg.titles.iter_mut().find(|t| t.id == id)
                .ok_or_else(|| "Unknown title id.".to_string())?;
            entry.favorite = favorite;
            Ok(entry.clone())
        })
    })
    .await
    .map_err(|e| format!("Favorite update failed: {e}"))?
}

#[tauri::command]
async fn relink_title_from_picker(app: tauri::AppHandle, id: String) -> Result<Option<config::TitleEntry>, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let old = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.clone()))?;
        let picked = if old.kind == "exe" {
            rfd::FileDialog::new().set_title("Locate game executable")
                .add_filter("Executable", &["exe"]).pick_file()
        } else {
            rfd::FileDialog::new().set_title("Locate game package folder").pick_folder()
        };
        let Some(path) = picked else { return Ok(None); };
        let resolved = title::resolve_for_add(&path)?;
        let canonical_exe = paths::canonical_stripped(&resolved.exe_path)?;
        let stored_path = title::stored_path(&resolved).display().to_string();
        let _idle = session::idle()?;
        config::with_library_config(&app, |cfg| {
            let current = find_title(cfg, &id)?;
            if cfg.titles.iter().any(|other| other.id != id &&
                (other.path_label.eq_ignore_ascii_case(&stored_path) ||
                 paths::canonical_stripped(&title::exe_path_for(other)).is_ok_and(|exe| exe == canonical_exe))) {
                return Err("That installation is already in your library.".into());
            }
            let updated = title::relink_entry(current, &resolved)?;
            *cfg.titles.iter_mut().find(|t| t.id == id).unwrap() = updated.clone();
            Ok(Some(updated))
        })
    })
    .await
    .map_err(|e| format!("Relink failed: {e}"))?
}

#[tauri::command]
async fn remove_title(app: tauri::AppHandle, id: String) -> Result<(), String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        config::with_config(&app, true, |cfg| {
            find_title(cfg, &id)?;
            cfg.titles.retain(|t| t.id != id);
            cfg.profiles.remove(&id);
            Ok(())
        })
    })
    .await
    .map_err(|e| format!("Remove failed: {}", e))?
}

#[tauri::command]
async fn save_profile(app: tauri::AppHandle, id: String, profile: config::GameProfile) -> Result<(), String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        config::with_config(&app, true, |cfg| {
            find_title(cfg, &id)?;
            profile.effective(&cfg.defaults)?;
            if profile.0.is_empty() {
                cfg.profiles.remove(&id);
            } else {
                cfg.profiles.insert(id, profile);
            }
            Ok(())
        })
    })
    .await
    .map_err(|e| format!("Save failed: {}", e))?
}

#[tauri::command]
async fn reset_profile(app: tauri::AppHandle, id: String) -> Result<(), String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        config::with_config(&app, true, |cfg| {
            find_title(cfg, &id)?;
            cfg.profiles.remove(&id);
            Ok(())
        })
    })
    .await
    .map_err(|e| format!("Reset failed: {}", e))?
}

#[tauri::command]
async fn clear_artwork_cache(app: tauri::AppHandle) -> Result<u32, String> {
    tauri::async_runtime::spawn_blocking(move || artwork::clear_cache(&app))
        .await
        .map_err(|e| format!("Clear cache failed: {}", e))?
}

#[tauri::command]
async fn open_app_data_folder(app: tauri::AppHandle) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || diag::open_app_data_folder(&app))
        .await
        .map_err(|e| format!("Open folder failed: {}", e))?
}

#[tauri::command]
async fn save_defaults(app: tauri::AppHandle, profile: Profile, hotkeys: Hotkeys) -> Result<(), String> {
    validate_profile(&profile)?;
    validate_hotkeys(&hotkeys)?;
    tauri::async_runtime::spawn_blocking(move || {
        config::with_config(&app, true, |cfg| {
            cfg.defaults = profile;
            cfg.hotkeys = hotkeys;
            Ok(())
        })
    })
    .await
    .map_err(|e| format!("Save failed: {}", e))?
}

#[tauri::command]
async fn save_offline_saves(app: tauri::AppHandle, offline: bool) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        config::with_config(&app, true, |cfg| {
            cfg.offline_saves = offline;
            Ok(())
        })
    })
    .await
    .map_err(|e| format!("Save failed: {}", e))?
}

// Only these two fixed documents may be opened; the webview cannot supply a URL.
/// Only the local player's display metadata changes; all save identity keys stay fixed.
#[tauri::command]
async fn save_offline_gamertag(app: tauri::AppHandle, name: Option<String>) -> Result<(), String> {
    config::validate_offline_gamertag(name.as_deref())?;
    tauri::async_runtime::spawn_blocking(move || {
        config::with_config(&app, true, |cfg| {
            cfg.offline_gamertag = name;
            Ok(())
        })
    })
    .await
    .map_err(|e| format!("Save failed: {}", e))?
}

#[tauri::command(async)]
fn open_dlss_terms(nvidia: bool) -> Result<(), String> {
    let url = if nvidia {
        "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt"
    } else {
        "https://github.com/NVIDIA-RTX/Streamline/blob/v2.14.16/license.txt"
    };
    std::process::Command::new("explorer.exe").arg(url).spawn()
        .map(|_| ())
        .map_err(|e| format!("Open {url} in your browser to read the license: {e}"))
}

#[tauri::command]
async fn launch_title(app: tauri::AppHandle, id: String, mode: launch::AccountMode) -> Result<LaunchOut, String> {
    validate_id(&id)?;
    let pid = tauri::async_runtime::spawn_blocking(move || {
        let (entry, profile, hotkeys, gamertag) = config::with_config(&app, false, |cfg| {
            let entry = find_title(cfg, &id)?.clone();
            let profile = cfg.profiles.get(&id).cloned().unwrap_or_default().effective(&cfg.defaults)?;
            Ok((entry, profile, cfg.hotkeys.clone(), cfg.offline_gamertag.clone()))
        })?;
        session::launch(app, id, || launch::start(&entry, &profile, &hotkeys, mode, gamertag.as_deref()))
    })
    .await
    .map_err(|e| format!("Launch failed: {}", e))??;
    Ok(LaunchOut { pid })
}

#[tauri::command]
async fn get_achievements(app: tauri::AppHandle, id: String, force_offline: bool) -> Result<serde_json::Value, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let (title_id, gamertag) = config::with_config(&app, false, |cfg|
            Ok((find_title(cfg, &id)?.title_id.clone(), cfg.offline_gamertag.clone())))?;
        let identity = account::effective_local_identity(force_offline)?;
        achievements::list(&title_id, &identity, gamertag.as_deref())
    })
    .await
    .map_err(|_| "Achievement lookup failed.")?
}

#[tauri::command]
async fn get_friends(app: tauri::AppHandle, id: String) -> Result<serde_json::Value, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let title_id = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.title_id.clone()))?;
        friends::list(&title_id)
    })
    .await
    .map_err(|_| "Friends lookup failed.")?
}

/// Local save operations use the same Play identity and title lookup as the library, and
/// cannot start while a launched game is running. The store additionally excludes CLI writes.
#[tauri::command]
async fn get_local_saves(app: tauri::AppHandle, id: String, force_offline: bool) -> Result<local_saves::LocalSaves, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let title_id = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.title_id.clone()))?;
        let _idle = session::idle()?;
        local_saves::list(&title_id, force_offline)
    }).await.map_err(|_| "Local save lookup failed.")?
}

#[tauri::command]
async fn open_local_save_folder(app: tauri::AppHandle, id: String, force_offline: bool, owner: String, backups: bool) -> Result<(), String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let title_id = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.title_id.clone()))?;
        let _idle = session::idle()?;
        local_saves::open_folder(&title_id, force_offline, &owner, backups)
    }).await.map_err(|_| "Could not open local saves.")?
}

#[tauri::command]
async fn backup_local_saves(app: tauri::AppHandle, id: String, force_offline: bool, owner: String, revision: String) -> Result<local_saves::Backup, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let title_id = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.title_id.clone()))?;
        let _idle = session::idle()?;
        local_saves::backup(&title_id, force_offline, &owner, &revision)
    }).await.map_err(|_| "Local save backup failed.")?
}

#[tauri::command]
async fn get_cloud_saves(app: tauri::AppHandle, id: String) -> Result<cloud_saves::CloudSaves, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let title_id = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.title_id.clone()))?;
        cloud_saves::list(&title_id)
    })
    .await
    .map_err(|_| "Cloud save lookup failed.")?
}

/// Returns the folder the replaced local saves were copied to, if any were.
#[tauri::command]
async fn download_cloud_saves(app: tauri::AppHandle, id: String, account: String, names: Vec<String>, replace: Vec<(String, String)>) -> Result<Option<String>, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let title_id = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.title_id.clone()))?;
        let _idle = session::idle()?;
        cloud_saves::download(&title_id, &account, &names, &replace)
    })
    .await
    .map_err(|_| "Cloud save download failed.")?
}

#[tauri::command]
async fn get_artwork(
    app: tauri::AppHandle,
    id: String,
) -> Result<Option<artwork::ArtworkOut>, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let entry = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.clone()))?;
        artwork::load_artwork(&app, &entry)
    })
    .await
    .map_err(|e| format!("Artwork load failed: {}", e))?
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TitleStatusOut {
    pub exists: bool,
    pub exe_exists: bool,
}

#[tauri::command]
async fn check_title(app: tauri::AppHandle, id: String) -> Result<TitleStatusOut, String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let entry = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.clone()))?;
        let (exists, exe_exists) = title::recheck(&entry);
        Ok::<TitleStatusOut, String>(TitleStatusOut { exists, exe_exists })
    })
    .await
    .map_err(|e| format!("Check failed: {}", e))?
}

#[tauri::command]
fn native_xbox_available() -> bool {
    launch::sludgemu_exe().is_ok_and(|exe| exe.with_file_name("sludgemu_account.dll").is_file())
}

#[tauri::command]
async fn open_log_folder() -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(diag::open_log_folder)
        .await
        .map_err(|e| format!("Open folder failed: {}", e))?
}

#[tauri::command]
async fn reveal_title(app: tauri::AppHandle, id: String) -> Result<(), String> {
    validate_id(&id)?;
    tauri::async_runtime::spawn_blocking(move || {
        let entry = config::with_config(&app, false, |cfg| Ok(find_title(cfg, &id)?.clone()))?;
        let target = title::exe_path_for(&entry);
        diag::reveal_exe(&target)
    })
    .await
    .map_err(|e| format!("Reveal failed: {}", e))?
}

#[derive(Debug, Clone, Serialize)]
pub struct LaunchOut {
    pub pid: u32,
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            account::account_action,
            account::cancel_account,
            get_state,
            get_appearance_theme,
            save_appearance_theme,
            add_title_from_picker,
            set_title_favorite,
            relink_title_from_picker,
            remove_title,
            save_profile,
            reset_profile,
            clear_artwork_cache,
            open_app_data_folder,
            save_defaults,
            save_offline_saves,
            save_offline_gamertag,
            open_dlss_terms,
            launch_title,
            get_achievements,
            get_friends,
            get_local_saves,
            open_local_save_folder,
            backup_local_saves,
            get_cloud_saves,
            download_cloud_saves,
            session::get_session,
            session::dismiss_session,
            get_artwork,
            check_title,
            native_xbox_available,
            dlss::dlss_installed,
            dlss::install_dlss,
            open_log_folder,
            reveal_title
        ])
        .build(tauri::generate_context!())
        .expect("cannot initialize sludgemu")
        .run(session::run_event);
}
