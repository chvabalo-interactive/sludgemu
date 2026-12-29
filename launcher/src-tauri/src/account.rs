use base64::{engine::general_purpose::STANDARD, Engine};
use serde::{Deserialize, Serialize};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};

// The webview can request a fixed action, never an executable, authority, scope or URL.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Restore,
    Signin,
    Signout,
    Xbox,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    name: String,
    tag: String,
    // XUIDs do not in general fit in a JS number.
    xuid: String,
    picture: String,
    error: String,
    #[serde(skip_serializing)]
    snapshot: String,
    // An Xbox Live user token, for achievement lookups by the runtime, and friends and cloud saves here.
    #[serde(skip_serializing)]
    authorization: String,
    #[serde(skip_deserializing)]
    ready: bool,
}

static ACTIVE: Mutex<Option<ChildStdin>> = Mutex::new(None);
static SELECTED: Mutex<Option<Arc<Vec<u8>>>> = Mutex::new(None);
static AUTHORIZATION: Mutex<Option<(String, String)>> = Mutex::new(None);

/// The selected Xbox profile's Live authorization header and XUID, if one is linked.
pub fn xbox_authorization() -> Option<(String, String)> {
    AUTHORIZATION.lock().ok()?.clone()
}

pub fn selection() -> Result<Arc<Vec<u8>>, String> {
    let active = ACTIVE.lock().map_err(|_| "Account manager unavailable")?;
    if active.is_some() {
        return Err("Wait for the account request to finish.".into());
    }
    SELECTED.lock().map_err(|_| "Account manager unavailable")?.clone()
        .ok_or_else(|| "No verified profile. Check Accounts before playing.".into())
}

// SMU1 has a four-byte format tag and 32-byte session generation before the XUID.
// A Microsoft-only save key is never a selector for the native account picker.
pub fn xbox_selector(bytes: &[u8]) -> Result<&[u8], String> {
    bytes.get(36..44).filter(|id| id.iter().any(|b| *b != 0))
        .ok_or_else(|| "Connect the Xbox profile before using native sign-in.".into())
}

fn snapshot(profile: &Profile) -> Result<Option<Arc<Vec<u8>>>, String> {
    let invalid = "Invalid launcher profile. Refresh the account.";
    if profile.snapshot.is_empty() {
        return if profile.xuid.is_empty() && (profile.name.is_empty() || !profile.error.is_empty()) {
            Ok(None)
        } else {
            Err(invalid.into())
        };
    }
    let bytes = STANDARD.decode(&profile.snapshot).map_err(|_| invalid)?;
    if profile.name.is_empty() || !(76..=8 * 1024 * 1024).contains(&bytes.len()) || !bytes.starts_with(b"SMU1") {
        return Err(invalid.into());
    }
    let id = u64::from_le_bytes(bytes[36..44].try_into().unwrap());
    if id != profile.xuid.parse::<u64>().unwrap_or(0) || (id == 0 && bytes.len() != 76) {
        return Err(invalid.into());
    }
    Ok(Some(Arc::new(bytes)))
}

#[tauri::command]
pub fn cancel_account() -> Result<(), String> {
    use std::io::Write;
    if let Some(stdin) = ACTIVE.lock().map_err(|_| "Account manager unavailable")?.as_mut() {
        stdin.write_all(b"\n").map_err(|_| "The account request has ended.")?;
    }
    Ok(())
}

fn decode(bytes: &[u8], exit: Option<i32>) -> Result<Profile, String> {
    let invalid = "Account helper failed. Extract the complete sludgemu release again.";
    let profile: Profile = serde_json::from_slice(bytes).map_err(|_| invalid)?;
    if exit != Some(if profile.error.is_empty() { 0 } else { 1 })
        || (profile.name.is_empty() && !profile.xuid.is_empty())
        || profile.tag.is_empty() != profile.xuid.is_empty()
        || profile.authorization.is_empty() != profile.xuid.is_empty()
        || !profile.authorization.bytes().all(|c| c.is_ascii_graphic() || c == b' ')
        || (!profile.xuid.is_empty() && profile.xuid.parse::<u64>().unwrap_or(0) == 0)
        || (!profile.picture.is_empty() && (profile.tag.is_empty()
            || !(profile.picture.starts_with("data:image/png;base64,")
                || profile.picture.starts_with("data:image/jpeg;base64,"))))
    {
        return Err(invalid.into());
    }
    Ok(profile)
}

fn run(action: Action) -> Result<Profile, String> {
    let arg = match action {
        Action::Restore => "restore",
        Action::Signin => "signin",
        Action::Signout => "signout",
        Action::Xbox => "xbox",
    };
    let helper = std::env::current_exe()
        .map_err(|_| "Cannot locate the launcher.")?
        .with_file_name("account")
        .join("sludgemu.account.exe");
    let mut command = Command::new(&helper);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut active = ACTIVE.lock().map_err(|_| "Account manager unavailable")?;
    if active.is_some() {
        return Err("Another account request is in progress.".into());
    }
    let mut child = command
        .arg(arg)
        .current_dir(helper.parent().unwrap())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "Account helper unavailable. Install the launcher with its account folder.")?;
    *active = child.stdin.take();
    drop(active);
    let result = child.wait_with_output();
    let mut active = ACTIVE.lock().map_err(|_| "Account manager unavailable")?;
    active.take();
    let mut selected = SELECTED.lock().map_err(|_| "Account manager unavailable")?;
    let mut authorization = AUTHORIZATION.lock().map_err(|_| "Account manager unavailable")?;
    if matches!(action, Action::Restore) {
        *selected = None;
        *authorization = None;
    }
    let output = result.map_err(|_| "Cannot read account status.")?;
    let mut profile = decode(&output.stdout, output.status.code())?;
    // A canceled switch retains the previous selection. A failed restore must never
    // accidentally select another user's save folder.
    if profile.error.is_empty() || !profile.name.is_empty() {
        *selected = snapshot(&profile)?;
        *authorization = (!profile.authorization.is_empty())
            .then(|| (std::mem::take(&mut profile.authorization), profile.xuid.clone()));
    }
    profile.ready = selected.is_some();
    Ok(profile)
}

#[tauri::command]
pub async fn account_action(action: Action) -> Result<Profile, String> {
    tauri::async_runtime::spawn_blocking(move || run(action))
        .await
        .map_err(|_| "Account manager unavailable.")?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_snapshot_never_reaches_webview() {
        let mut bytes = vec![0; 76];
        bytes[..4].copy_from_slice(b"SMU1");
        let mut profile = Profile {
            name: "test".into(), xuid: String::new(), tag: String::new(), picture: String::new(),
            error: String::new(), ready: false, snapshot: STANDARD.encode(&bytes), authorization: String::new(),
        };
        assert_eq!(snapshot(&profile).unwrap().unwrap().as_slice(), &bytes);
        profile.authorization = "XBL3.0 x=1;token".into();
        let view = serde_json::to_value(&profile).unwrap();
        assert!(view.get("snapshot").is_none() && view.get("authorization").is_none());
        assert!(xbox_selector(&bytes).is_err());
        bytes[36..44].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(xbox_selector(&bytes).unwrap(), &u64::MAX.to_le_bytes());
        profile.xuid = "42".into();
        assert!(snapshot(&profile).is_err());
    }

    #[test]
    fn reject_invalid_or_unexpected_helper_output() {
        for bytes in [
            r#"{"name":"a","tag":"","xuid":"","picture":"","snapshot":"","authorization":"","error":"","token":"unexpected"}"#,
            r#"{"name":"","tag":"a","xuid":"2","picture":"","snapshot":"","authorization":"x","error":""}"#,
            r#"{"name":"a","tag":"b","xuid":"0","picture":"","snapshot":"","authorization":"x","error":""}"#,
            r#"{"name":"a","tag":"b","xuid":"1","picture":"https://invalid.example","snapshot":"","authorization":"x","error":""}"#,
            r#"{"name":"a","tag":"b","xuid":"1","picture":"","snapshot":"","authorization":"","error":""}"#,
            r#"{"name":"a","tag":"b","xuid":"1","picture":"","snapshot":"","authorization":"x\r\nInjected: y","error":""}"#,
        ] {
            assert!(decode(bytes.as_bytes(), Some(0)).is_err());
        }
        let denied = br#"{"name":"a","tag":"","xuid":"","picture":"","snapshot":"","authorization":"","error":"Xbox denied"}"#;
        assert!(decode(denied, Some(0)).is_err());
        assert_eq!(decode(denied, Some(1)).unwrap().name, "a");
    }
}
