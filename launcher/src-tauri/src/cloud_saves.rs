//! Copies a game's saves from the Xbox cloud into the runtime's save store. The cloud is only read.
//! The store's layout is that of src/hle/xgameruntime/game_save_store.h.
use crate::xbox::{fetch, request, UNEXPECTED};
use serde::Serialize;
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const HOST: &str = "titlestorage.xboxlive.com";
const VERSION: u32 = 107;

#[derive(Serialize)]
pub struct CloudSave {
    name: String,
    label: String,
    size: u64,
    time: String,
    /// When the local save it would replace was written, in milliseconds.
    local: Option<u64>,
}

#[derive(Serialize)]
pub struct CloudSaves {
    connected: bool,
    saves: Vec<CloudSave>,
}

/// One title's cloud storage and the local folder its saves belong in.
struct Storage {
    authorization: String,
    root: String,
    data: PathBuf,
    provider: PathBuf, // below `data`
}

fn escape(text: &str, keep: &[u8]) -> String {
    text.bytes().map(|b| {
        if b.is_ascii_alphanumeric() || keep.contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }
    }).collect()
}

/// `None` without a connected Xbox profile.
fn open(title_id: &str) -> Result<Option<Storage>, String> {
    let title = u32::from_str_radix(title_id, 16).ok().filter(|id| *id != 0).ok_or("This game has no valid Xbox title ID.")?;
    let Some((authorization, xuid)) = crate::account::xbox_authorization() else { return Ok(None) };
    let history = request("titlehub.xboxlive.com",
        &format!("/users/xuid({xuid})/titles/titlehistory/decoration/scid,detail?maxItems=1000"), 2, &authorization, None)?;
    let title_text = title.to_string();
    let entry = history["titles"].as_array().ok_or(UNEXPECTED)?.iter().find(|t| t["titleId"] == title_text.as_str())
        .ok_or("Your Xbox profile has not played this game, so it has no cloud saves.")?;
    let scid = entry["serviceConfigId"].as_str().filter(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_hexdigit() || c == b'-'))
        .ok_or("This game has no Xbox cloud saves.")?;
    let family = entry["pfn"].as_str().unwrap_or_default();
    if !family.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c)) {
        return Err(UNEXPECTED.into());
    }
    let data = PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or("LOCALAPPDATA is not set.")?).join("sludgemu").join(title_id.to_uppercase());
    let user: u64 = xuid.parse().map_err(|_| UNEXPECTED)?;
    let provider = PathBuf::from("saves").join(format!("{user:016X}")).join(provider_folder(&data.join("saves"), scid)?);
    Ok(Some(Storage {
        authorization: if family.is_empty() { authorization } else { format!("{authorization}\r\nx-xbl-pfn: {family}") },
        root: format!("/connectedstorage/users/xuid({xuid})/scids/{scid}"),
        data,
        provider,
    }))
}

/// Which folder a title keeps its containers in depends on the save API it uses, so it is the one it made.
fn provider_folder(saves: &Path, scid: &str) -> Result<String, String> {
    let made: Vec<String> = fs::read_dir(saves).into_iter().flatten().flatten()
        .flat_map(|user| fs::read_dir(user.path()).into_iter().flatten().flatten())
        .filter_map(|folder| folder.file_name().into_string().ok()).collect();
    [scid, "default"].iter().find_map(|name| made.iter().find(|m| m.eq_ignore_ascii_case(name)).cloned())
        .ok_or_else(|| "Start this game once first, so that sludgemu knows where it keeps its saves.".into())
}

fn containers(storage: &Storage) -> Result<Vec<CloudSave>, String> {
    let mut saves: Vec<CloudSave> = Vec::new();
    let mut page = String::new();
    loop {
        let list = request(HOST, &format!("{}{page}", storage.root), VERSION, &storage.authorization, None)?;
        for blob in list["blobs"].as_array().ok_or(UNEXPECTED)? {
            let Some((name, "savedgame")) = blob["fileName"].as_str().and_then(|f| f.rsplit_once(','))
                .map(|(name, kind)| (name, if kind.eq_ignore_ascii_case("savedgame") { "savedgame" } else { "" })) else { continue };
            if name.is_empty() || name.contains('\0') || saves.iter().any(|s| s.name == name) {
                return Err(UNEXPECTED.into());
            }
            saves.push(CloudSave {
                name: name.into(),
                label: blob["displayName"].as_str().unwrap_or_default().into(),
                size: blob["size"].as_u64().unwrap_or_default(),
                time: blob["clientFileTime"].as_str().unwrap_or_default().into(),
                local: newest(&storage.data.join(&storage.provider).join(container_folder(name))).1,
            });
        }
        match list["pagingInfo"]["continuationToken"].as_str().filter(|t| !t.is_empty()) {
            // Every page has something new, or this would not end.
            Some(token) if !list["blobs"].as_array().is_some_and(Vec::is_empty) =>
                page = format!("?continuationToken={}", escape(token, b"-._~")),
            _ => return Ok(saves),
        }
    }
}

/// The name and address of each of a container's blobs, in the store's order. The service lists them as a map or an array.
fn blobs(manifest: &Value) -> Option<Vec<(String, String)>> {
    let mut out: Vec<(String, String)> = match &manifest["atoms"] {
        Value::Object(map) => map.iter().map(|(name, atom)| Some((name.clone(), atom.as_str()?.into()))).collect::<Option<_>>()?,
        Value::Array(list) => list.iter()
            .map(|a| Some((a["name"].as_str()?.into(), a["atom"].as_str()?.into()))).collect::<Option<_>>()?,
        _ => return None,
    };
    out.sort();
    let unique = out.windows(2).all(|pair| pair[0].0 != pair[1].0);
    let valid = out.iter().all(|(name, atom)| !name.contains('\0') && atom.bytes().all(|c| c.is_ascii_alphanumeric() || b"-,".contains(&c)));
    (unique && valid).then_some(out)
}

fn container_folder(name: &str) -> String {
    let hash = name.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    let mut readable = escape(name, b"-_");
    readable.truncate(100);
    format!("{readable}~{hash:016x}")
}

/// A container's highest version number (0: none) and when that was written.
fn newest(container: &Path) -> (u64, Option<u64>) {
    let number = fs::read_dir(container).into_iter().flatten().flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_prefix('v')?.parse().ok()).max().unwrap_or(0u64);
    let written = fs::metadata(container.join(format!("v{number}")).join("manifest")).and_then(|m| m.modified()).ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_millis() as u64);
    (number, written)
}

/// "2022-01-29T13:31:39.0690000Z", to the second.
fn parse_time(text: &str) -> Option<SystemTime> {
    let part = |range: std::ops::Range<usize>| text.get(range)?.parse::<u64>().ok();
    let (year, month, day) = (part(0..4)?, part(5..7)?, part(8..10)?);
    if year < 1970 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Years from March, so that a leap day is a year's last.
    let (y, m) = if month > 2 { (year, month - 3) } else { (year - 1, month + 9) };
    let days = y * 365 + y / 4 - y / 100 + y / 400 + (m * 153 + 2) / 5 + day - 1 - 719468;
    let seconds = days * 86400 + part(11..13)? * 3600 + part(14..16)? * 60 + part(17..19)?;
    Some(UNIX_EPOCH + Duration::from_secs(seconds))
}

/// Adds a complete new version, as the store itself does: written beside the others, then renamed.
fn store(container: &Path, save: &CloudSave, blobs: &[(String, Vec<u8>)]) -> std::io::Result<()> {
    let number = newest(container).0 + 1;
    let staged = container.join(format!("v{number}.new"));
    if staged.exists() {
        fs::remove_dir_all(&staged)?;
    }
    fs::create_dir_all(&staged)?;
    let mut manifest = Vec::new();
    for text in [&save.name, &save.label].into_iter().chain(blobs.iter().map(|b| &b.0)) {
        manifest.extend((text.len() as u32).to_le_bytes());
        manifest.extend(text.bytes());
    }
    for (i, (_, data)) in blobs.iter().enumerate() {
        let mut file = fs::File::create(staged.join(i.to_string()))?;
        file.write_all(data)?;
        file.sync_all()?;
    }
    let mut file = fs::File::create(staged.join("manifest"))?;
    file.write_all(&manifest)?;
    if let Some(time) = parse_time(&save.time) {
        file.set_modified(time)?; // what the title sees as the save's time
    }
    file.sync_all()?;
    drop(file);
    fs::rename(&staged, container.join(format!("v{number}")))
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

pub fn list(title_id: &str) -> Result<CloudSaves, String> {
    Ok(match open(title_id)? {
        None => CloudSaves { connected: false, saves: Vec::new() },
        Some(storage) => CloudSaves { connected: true, saves: containers(&storage)? },
    })
}

pub fn download(title_id: &str, names: &[String]) -> Result<Option<String>, String> {
    let storage = open(title_id)?.ok_or("Connect your Xbox profile in Accounts first.")?;
    let saves: Vec<CloudSave> = containers(&storage)?.into_iter().filter(|s| names.contains(&s.name)).collect();
    if saves.len() != names.len() {
        return Err("Your Xbox saves have changed. Refresh the list, then try again.".into());
    }
    // Everything is here before anything local changes.
    let mut contents = Vec::new();
    for save in &saves {
        let path = format!("{}/{},savedgame", storage.root, escape(&save.name, b"-._~/"));
        let manifest = request(HOST, &path, VERSION, &storage.authorization, None)?;
        let mut data = Vec::new();
        for (name, atom) in blobs(&manifest).ok_or(UNEXPECTED)? {
            let kind = if atom.contains(',') { "" } else { ",binary" };
            data.push((name, fetch(HOST, &format!("{}/{atom}{kind}", storage.root), VERSION, &storage.authorization, None)?));
        }
        contents.push(data);
    }
    let provider = storage.data.join(&storage.provider);
    let failed = |e: std::io::Error| format!("Could not write the saves: {e}");
    let mut backup = None;
    if saves.iter().any(|s| s.local.is_some()) {
        let folder = storage.data.join("save_backups").join(crate::config::now_unix().to_string());
        copy_tree(&provider, &folder.join(&storage.provider)).map_err(failed)?;
        backup = Some(folder.display().to_string());
    }
    for (save, data) in saves.iter().zip(&contents) {
        store(&provider.join(container_folder(&save.name)), save, data).map_err(failed)?;
    }
    Ok(backup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn writes_containers_the_way_the_store_does() {
        // Folder names the runtime gave the same containers.
        assert_eq!(container_folder("SARC0001"), "SARC0001~f3a9b5e1a0576e49");
        assert_eq!(container_folder("Player"), "Player~333dc56ddffd8ea0");
        assert!(container_folder("Map1.map").starts_with("Map1%2Emap~"));

        let dir = std::env::temp_dir().join(format!("sludgemu-cloud-{}", std::process::id()));
        let save = CloudSave { name: "A".into(), label: "é".into(), size: 0, time: "2022-01-29T13:31:39.0690000Z".into(), local: None };
        fs::create_dir_all(dir.join("v7")).unwrap();
        fs::create_dir_all(dir.join("v9.new")).unwrap();
        store(&dir, &save, &[("b".into(), b"data".to_vec())]).unwrap();
        assert_eq!(fs::read(dir.join("v8").join("0")).unwrap(), b"data");
        assert_eq!(fs::read(dir.join("v8").join("manifest")).unwrap(), b"\x01\0\0\0A\x02\0\0\0\xc3\xa9\x01\0\0\0b");
        assert_eq!(newest(&dir), (8, Some(1643463099000)));
        assert!(!dir.join("v8.new").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reads_both_manifest_shapes() {
        let expected = Some(vec![("a".to_string(), "1-2,binary".to_string()), ("b".into(), "3".into())]);
        assert_eq!(blobs(&json!({"atoms": {"b": "3", "a": "1-2,binary"}})), expected);
        assert_eq!(blobs(&json!({"atoms": [{"name": "b", "atom": "3"}, {"name": "a", "atom": "1-2,binary"}]})), expected);
        assert_eq!(blobs(&json!({"atoms": {"a": "../x"}})), None);
        assert_eq!(blobs(&json!({})), None);
    }
}
