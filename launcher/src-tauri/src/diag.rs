use std::process::Command;

/// Opens the folder the native runtime writes sludgemu.log into. The path
/// is derived server-side from the launcher location; Explorer receives
/// exactly that directory and nothing from the frontend.
pub fn open_log_folder() -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("Cannot locate the launcher: {e}"))?;
    let dir = exe.parent().ok_or("Launcher folder does not exist.")?;
    Command::new("explorer.exe")
        .arg(&dir)
        .spawn()
        .map_err(|e| format!("Cannot open the log folder: {}", e))?;
    Ok(())
}

/// Opens the app data folder holding launcher.json. Path is derived
/// server-side from the app handle; nothing comes from the frontend.
pub fn open_app_data_folder(app: &tauri::AppHandle) -> Result<(), String> {
    use tauri::Manager;
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Cannot locate the app data directory: {}", e))?;
    if !dir.is_dir() {
        return Err("App data folder does not exist yet.".to_string());
    }
    Command::new("explorer.exe")
        .arg(&dir)
        .spawn()
        .map_err(|e| format!("Cannot open the app data folder: {}", e))?;
    Ok(())
}

/// explorer /select,<exe path>: the path comes from the stored title
/// entry looked up by id, never from the frontend.
pub fn reveal_exe(target: &std::path::Path) -> Result<(), String> {
    if !target.exists() {
        return Err("Title media is missing.".to_string());
    }
    // Explorer wants the quotes around the path alone. arg() would put them
    // around the switch too when the path has spaces, and Explorer then opens
    // the Documents folder.
    use std::os::windows::process::CommandExt;
    Command::new("explorer.exe")
        .raw_arg(format!("/select,\"{}\"", target.display()))
        .spawn()
        .map_err(|e| format!("Cannot reveal the title in Explorer: {}", e))?;
    Ok(())
}
