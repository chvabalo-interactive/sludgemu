use std::io::Write;
use std::process::{Command, Stdio};
use crate::account::LocalIdentity;

pub fn configure(command: &mut Command) {
    if let Some((authorization, xuid)) = crate::account::xbox_authorization() {
        command.env("SLUDGE_XBL_AUTHORIZATION", authorization);
        command.env("SLUDGE_XBL_XUID", xuid);
    }
}

pub fn list(title_id: &str, identity: &LocalIdentity, offline_gamertag: Option<&str>) -> Result<serde_json::Value, String> {
    if title_id.is_empty() || title_id.len() > 8 || !title_id.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err("This game has no valid Xbox title ID.".into());
    }
    let exe = crate::launch::sludgemu_exe()?;
    let mut command = Command::new(&exe);
    if let Some(dir) = exe.parent() {
        command.current_dir(dir);
    }
    configure(&mut command);
    // Catalog authorization is independent from local progress ownership. Send
    // only the pinned local namespace on the private metadata request pipe.
    let mut child = command.args(["--launcher-achievements", title_id])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null())
        .spawn().map_err(|e| format!("Cannot start achievement lookup: {e}"))?;
    let sent = child.stdin.take().unwrap().write_all(&identity.progress_selector());
    let result = child.wait_with_output().map_err(|e| format!("Cannot read achievement lookup: {e}"))?;
    sent.map_err(|e| format!("Cannot select local achievement progress: {e}"))?;
    if !result.status.success() {
        return Err(
            "Cannot read this game's achievement data. Check its local catalog and progress files."
                .into(),
        );
    }
    let mut response: serde_json::Value = serde_json::from_slice(&result.stdout)
        .map_err(|_| "Invalid achievement response. Update the launcher and emulator together.")?;
    // The metadata helper v1 acknowledgement distinguishes this from an older runtime
    // that might ignore the selector and return another user's progress.
    let object = response.as_object_mut().filter(|o| o.get("identityProtocol").and_then(|v| v.as_u64()) == Some(1))
        .ok_or("The runtime does not support local achievement identities. Update the launcher and emulator together.")?;
    object.remove("identityProtocol");
    let label = if *identity == LocalIdentity::Offline {
        offline_gamertag.map(|name| format!("Offline · {name}")).unwrap_or_else(|| identity.label().into())
    } else { identity.label().into() };
    object.insert("progressOwner".into(), serde_json::Value::String(label));
    Ok(response)
}
