//! Copies a game's saves from the Xbox cloud into the runtime's save store. The cloud is only read.
//! The store's layout is that of src/hle/xgameruntime/game_save_store.h.
use crate::xbox::{fetch, request, UNEXPECTED};
use serde::Serialize;
use serde_json::Value;
use std::fs;
use std::io::{self, Write};
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::collections::{hash_map::DefaultHasher, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const HOST: &str = "titlestorage.xboxlive.com";
const VERSION: u32 = 107;
const LOCAL_QUOTA: u64 = 256 * 1024 * 1024; // SAVE_QUOTA in game_save_store.h

#[derive(Serialize)]
pub struct CloudSave {
    name: String,
    label: String,
    size: u64,
    time: String,
    /// When the local save it would replace was written, in milliseconds.
    local: Option<u64>,
    // Even an incomplete newer version or legacy directory must never be treated as absent.
    local_revision: Option<String>,
}

#[derive(Serialize)]
pub struct CloudSaves {
    connected: bool,
    saves: Vec<CloudSave>,
    account: Option<String>,
}

/// One title's cloud storage and the local folder its saves belong in.
struct Storage {
    authorization: String,
    root: String,
    data: PathBuf,
    provider: PathBuf, // below `data`
    xuid: String,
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
    let data = PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or("LOCALAPPDATA is not set.")?).join("sludgemu").join(format!("{title:08X}"));
    let user: u64 = xuid.parse().map_err(|_| UNEXPECTED)?;
    let user_folder = format!("{user:016X}");
    let provider = PathBuf::from("saves").join(&user_folder).join(provider_folder(&data.join("saves"), &user_folder, scid)?);
    Ok(Some(Storage {
        authorization: if family.is_empty() { authorization } else { format!("{authorization}\r\nx-xbl-pfn: {family}") },
        root: format!("/connectedstorage/users/xuid({xuid})/scids/{scid}"),
        data,
        provider,
        xuid,
    }))
}

/// Which folder a title keeps its containers in depends on the save API it uses, so it is the one it made.
fn provider_folder(saves: &Path, user: &str, scid: &str) -> Result<String, String> {
    let candidates = |root: &Path| -> Vec<String> {
        fs::read_dir(root).into_iter().flatten().flatten()
            .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
            .filter_map(|entry| entry.file_name().into_string().ok())
            .filter(|name| name.eq_ignore_ascii_case(scid) || name.eq_ignore_ascii_case("default")).collect()
    };
    let own = candidates(&saves.join(user));
    if let Some(name) = [scid, "default"].iter().find_map(|name| own.iter().find(|m| m.eq_ignore_ascii_case(name)).cloned()) {
        return Ok(name);
    }
    let mut other: Vec<String> = fs::read_dir(saves).into_iter().flatten().flatten()
        .flat_map(|entry| candidates(&entry.path())).collect();
    other.sort_by_key(|name| name.to_ascii_lowercase());
    other.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
    if other.len() == 1 {
        return Ok(other.pop().unwrap());
    }
    Err("Start this game once with the selected Xbox profile, so that sludgemu knows where it keeps its saves.".into())
}

// Match save_valid_container_name in game_save_store.cpp; reject names the guest would not
// be able to open (and never send dot-segments to the cloud storage URL).
fn valid_container_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 256 { return false; }
    let (parent, file) = name.rsplit_once('/').unwrap_or(("", name));
    parent.bytes().all(|b| b.is_ascii_alphanumeric() || b"_/".contains(&b)) &&
        !file.is_empty() && !file.ends_with('.') && !file.contains("..") &&
        file.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

fn containers(storage: &Storage) -> Result<Vec<CloudSave>, String> {
    let mut saves: Vec<CloudSave> = Vec::new();
    let mut page = String::new();
    let mut tokens = HashSet::new();
    loop {
        let list = request(HOST, &format!("{}{page}", storage.root), VERSION, &storage.authorization, None)?;
        for blob in list["blobs"].as_array().ok_or(UNEXPECTED)? {
            let Some((name, "savedgame")) = blob["fileName"].as_str().and_then(|f| f.rsplit_once(','))
                .map(|(name, kind)| (name, if kind.eq_ignore_ascii_case("savedgame") { "savedgame" } else { "" })) else { continue };
            let label = blob["displayName"].as_str().unwrap_or_default();
            if !valid_container_name(name) || label.contains('\0') || saves.iter().any(|s| s.name == name) {
                return Err(UNEXPECTED.into());
            }
            let provider = storage.data.join(&storage.provider);
            let (local_revision, local) = local_status(&provider, name).map_err(|e| format!("Could not inspect local saves: {e}"))?;
            saves.push(CloudSave {
                name: name.into(),
                label: label.into(),
                size: blob["size"].as_u64().unwrap_or_default(),
                time: blob["clientFileTime"].as_str().unwrap_or_default().into(),
                local,
                local_revision,
            });
        }
        match list["pagingInfo"]["continuationToken"].as_str().filter(|t| !t.is_empty()) {
            // Every page has something new, or this would not end.
            Some(token) if !list["blobs"].as_array().is_some_and(Vec::is_empty) => {
                if !tokens.insert(token.to_owned()) { return Err(UNEXPECTED.into()); }
                page = format!("?continuationToken={}", escape(token, b"-._~"));
            }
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
    let valid = out.iter().all(|(name, atom)| !name.contains('\0') && !atom.is_empty() && atom.bytes().all(|c| c.is_ascii_alphanumeric() || b"-,".contains(&c)));
    (unique && valid).then_some(out)
}

fn container_folder(name: &str) -> String {
    let hash = name.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    let mut readable = escape(name, b"-_");
    readable.truncate(100);
    format!("{readable}~{hash:016x}")
}

/// The legacy store used the full encoded name, without the hash. It may still exist until the
/// runtime opens the provider and migrates it. Treat either layout as occupied even if damaged.
fn fingerprint(path: &Path, hash: &mut DefaultHasher) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_attributes() & 0x400 != 0 {
        return Err(io::Error::other("Save folder contains a reparse point"));
    }
    path.file_name().hash(hash);
    meta.creation_time().hash(hash);
    meta.last_write_time().hash(hash);
    meta.file_size().hash(hash);
    if meta.is_dir() {
        let mut children = fs::read_dir(path)?.collect::<io::Result<Vec<_>>>()?;
        children.sort_by_key(|entry| entry.file_name());
        for child in children { fingerprint(&child.path(), hash)?; }
    }
    Ok(())
}

fn local_status(provider: &Path, name: &str) -> io::Result<(Option<String>, Option<u64>)> {
    let container = provider.join(container_folder(name));
    let legacy = escape(name, b"-_");
    // The unhashed legacy layout could not have contained a component longer than NTFS permits.
    // Do not probe an unrepresentable name; Windows returns an error rather than "not found".
    let old = (legacy.len() <= 255).then(|| provider.join(legacy));
    let mut hash = DefaultHasher::new();
    let mut exists = false;
    for path in std::iter::once(&container).chain(old.as_ref()) {
        if path.try_exists()? {
            fingerprint(path, &mut hash)?;
            exists = true;
        }
    }
    Ok((exists.then(|| format!("{:016x}", hash.finish())), newest(&container).1))
}

/// The highest numbered entry is a reservation, even when incomplete. For display, use the
/// newest readable manifest timestamp; absence of a timestamp is not absence of local data.
fn newest(container: &Path) -> (u64, Option<u64>) {
    let mut versions: Vec<u64> = fs::read_dir(container).into_iter().flatten().flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_prefix('v')?.parse().ok()).collect();
    versions.sort_unstable_by(|a, b| b.cmp(a));
    let written = versions.iter().find_map(|number| {
        fs::metadata(container.join(format!("v{number}")).join("manifest")).and_then(|m| m.modified()).ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_millis() as u64)
    });
    (versions.first().copied().unwrap_or(0), written)
}

/// Logical bytes of the highest complete version, matching game_save_store's quota accounting.
/// Ignore staging and obsolete versions rather than charging their physical duplicate bytes.
fn current_bytes(container: &Path) -> io::Result<u64> {
    let mut versions: Vec<u64> = fs::read_dir(container)?.collect::<io::Result<Vec<_>>>()?
        .into_iter().filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| e.file_name().to_str()?.strip_prefix('v')?.parse().ok()).collect();
    versions.sort_unstable_by(|a, b| b.cmp(a));
    'version: for n in versions {
        let folder = container.join(format!("v{n}"));
        let file = folder.join("manifest");
        let metadata = match fs::metadata(&file) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if metadata.len() > LOCAL_QUOTA { continue; }
        let manifest = fs::read(file)?;
        let mut bytes = manifest.as_slice();
        let mut names = Vec::new();
        while !bytes.is_empty() {
            let Some(len) = bytes.get(..4) else { continue 'version };
            let len = u32::from_le_bytes(len.try_into().unwrap()) as usize;
            bytes = &bytes[4..];
            let Some(name) = bytes.get(..len) else { continue 'version };
            if name.contains(&0) { continue 'version; }
            names.push(name);
            bytes = &bytes[len..];
        }
        if names.len() < 2 { continue; }
        let Ok(name) = std::str::from_utf8(names[0]) else { continue };
        if !container.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case(&container_folder(name))) {
            continue;
        }
        let mut size = 0u64;
        for i in 0..names.len() - 2 {
            let blob = match fs::metadata(folder.join(i.to_string())) {
                Ok(m) if m.is_file() => m,
                Ok(_) => continue 'version,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue 'version,
                Err(e) => return Err(e),
            };
            size = size.saturating_add(blob.len());
        }
        return Ok(size);
    }
    Ok(0)
}

/// Count unselected live containers (including legacy saves the runtime will migrate).
fn retained_bytes(provider: &Path, selected: &[String]) -> io::Result<u64> {
    let entries = match fs::read_dir(provider) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let replaced: Vec<String> = selected.iter().flat_map(|name| [container_folder(name), escape(name, b"-_")]).collect();
    let mut used = 0u64;
    for entry in entries {
        let entry = entry?;
        let Some(name) = entry.file_name().into_string().ok() else { continue };
        if name.ends_with(".gone") || replaced.iter().any(|r| r.eq_ignore_ascii_case(&name)) { continue; }
        let meta = fs::symlink_metadata(entry.path())?;
        if meta.file_attributes() & 0x400 != 0 {
            return Err(io::Error::other("Save folder contains a reparse point"));
        }
        if !meta.is_dir() { continue; }
        if name.contains('~') {
            used = used.saturating_add(current_bytes(&entry.path())?);
        } else {
            for blob in fs::read_dir(entry.path())? {
                let blob = blob?;
                if blob.file_name() == ".display" { continue; }
                if blob.file_type()?.is_file() { used = used.saturating_add(blob.metadata()?.len()); }
            }
        }
    }
    Ok(used)
}

/// Same no-share lock as game_save.cpp; held for the local inspection, backup and publication,
/// not for the network transfer. Windows releases the handle even if a process crashes.
fn lock_store(data: &Path) -> io::Result<fs::File> {
    let saves = data.join("saves");
    fs::create_dir_all(&saves)?;
    fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).share_mode(0)
        .open(saves.join(".import.lock"))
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
    let number = newest(container).0.checked_add(1).ok_or_else(|| io::Error::other("Save version exhausted"))?;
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
        // Never follow a junction/symlink during a backup of local saves.
        if fs::symlink_metadata(entry.path())?.file_attributes() & 0x400 != 0 {
            return Err(io::Error::other("Save backup contains a reparse point"));
        }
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
        None => CloudSaves { connected: false, saves: Vec::new(), account: None },
        Some(storage) => CloudSaves { connected: true, saves: containers(&storage)?, account: Some(storage.xuid) },
    })
}

pub fn download(title_id: &str, account: &str, names: &[String], replace: &[(String, String)]) -> Result<Option<String>, String> {
    let storage = open(title_id)?.ok_or("Connect your Xbox profile in Accounts first.")?;
    if storage.xuid != account {
        return Err("The selected Xbox profile changed. Refresh the list before downloading.".into());
    }
    let saves: Vec<CloudSave> = containers(&storage)?.into_iter().filter(|s| names.contains(&s.name)).collect();
    if saves.len() != names.len() {
        return Err("Your Xbox saves have changed. Refresh the list, then try again.".into());
    }
    // Everything is here before anything local changes.
    let mut contents = Vec::new();
    let mut total_bytes = 0usize;
    for save in &saves {
        let path = format!("{}/{},savedgame", storage.root, escape(&save.name, b"-._~/"));
        let manifest = request(HOST, &path, VERSION, &storage.authorization, None)?;
        let mut data = Vec::new();
        for (name, atom) in blobs(&manifest).ok_or(UNEXPECTED)? {
            let kind = if atom.contains(',') { "" } else { ",binary" };
            let bytes = fetch(HOST, &format!("{}/{atom}{kind}", storage.root), VERSION, &storage.authorization, None)?;
            total_bytes += bytes.len();
            // Bound transient RAM to the runtime's local save quota (256 MiB).
            if total_bytes as u64 > LOCAL_QUOTA {
                return Err("Selected saves are too large for the local save quota.".into());
            }
            data.push((name, bytes));
        }
        contents.push(data);
    }
    if !crate::account::xbox_authorization().is_some_and(|(_, xuid)| xuid == storage.xuid) {
        return Err("The selected Xbox profile changed. Refresh the list before downloading.".into());
    }
    let provider = storage.data.join(&storage.provider);
    let failed = |e: std::io::Error| format!("Could not write the saves: {e}");
    let _lock = lock_store(&storage.data).map_err(|e| format!("The local save store is unavailable. Close running titles and retry: {e}"))?;
    // Recheck after the download: the CLI or another launcher may have saved meanwhile. Never
    // infer consent from today's directory state or a missing manifest timestamp.
    let mut occupied = false;
    for save in &saves {
        let actual = local_status(&provider, &save.name).map_err(failed)?.0;
        let reviewed = replace.iter().find(|(name, _)| name == &save.name).map(|(_, revision)| revision);
        if actual.as_ref() != reviewed {
            return Err("A local save appeared or changed. Refresh the list and choose whether to replace it.".into());
        }
        occupied |= actual.is_some();
    }
    if retained_bytes(&provider, names).map_err(failed)?.saturating_add(total_bytes as u64) > LOCAL_QUOTA {
        return Err("The selected saves plus the retained local saves exceed the local save quota.".into());
    }
    let mut backup = None;
    if occupied {
        let root = storage.data.join("save_backups");
        fs::create_dir_all(&root).map_err(failed)?;
        let mut serial = 0u32;
        let folder = loop {
            let folder = root.join(format!("{}-{}-{serial}", crate::config::now_unix(), std::process::id()));
            match fs::create_dir(&folder) {
                Ok(()) => break folder,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => serial += 1,
                Err(e) => return Err(failed(e)),
            }
        };
        copy_tree(&provider, &folder.join(&storage.provider)).map_err(failed)?;
        backup = Some(folder.display().to_string());
    }
    for (i, (save, data)) in saves.iter().zip(&contents).enumerate() {
        if let Err(e) = store(&provider.join(container_folder(&save.name)), save, data) {
            return Err(format!("Could not write saves after importing {i}: {e}.{}", backup.as_ref()
                .map(|path| format!(" Old saves are in {path}.")).unwrap_or_default()));
        }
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
        assert!(valid_container_name("World/Map1.map"));
        assert!(!valid_container_name("../Map1.map"));

        let dir = std::env::temp_dir().join(format!("sludgemu-cloud-{}", std::process::id()));
        let save = CloudSave { name: "A".into(), label: "é".into(), size: 0, time: "2022-01-29T13:31:39.0690000Z".into(), local: None, local_revision: None };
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
    fn quota_counts_only_complete_retained_versions() {
        let dir = std::env::temp_dir().join(format!("sludgemu-cloud-quota-{}", std::process::id()));
        let save = CloudSave { name: "A".into(), label: "".into(), size: 0, time: "".into(), local: None, local_revision: None };
        let container = dir.join(container_folder("A"));
        store(&container, &save, &[("b".into(), b"data".to_vec())]).unwrap();
        fs::create_dir_all(container.join("v3")).unwrap(); // incomplete high version
        fs::write(container.join("v3/0"), b"orphan").unwrap();
        fs::create_dir(dir.join("Legacy")).unwrap();
        fs::write(dir.join("Legacy/0"), b"old").unwrap();
        assert_eq!(retained_bytes(&dir, &[]).unwrap(), 7);
        assert_eq!(retained_bytes(&dir, &["A".into()]).unwrap(), 3);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn incomplete_versions_and_legacy_saves_still_exist() {
        let dir = std::env::temp_dir().join(format!("sludgemu-cloud-status-{}", std::process::id()));
        let container = dir.join(container_folder("A"));
        fs::create_dir_all(container.join("v1")).unwrap();
        fs::write(container.join("v1/manifest"), b"a").unwrap();
        fs::create_dir_all(container.join("v2")).unwrap();
        assert_eq!(newest(&container).0, 2);
        let reviewed = local_status(&dir, "A").unwrap().0;
        assert!(reviewed.is_some());
        assert!(local_status(&dir, "A").unwrap().1.is_some());
        fs::remove_file(container.join("v1/manifest")).unwrap();
        let removed = local_status(&dir, "A").unwrap();
        assert!(removed.0.is_some() && removed.0 != reviewed && removed.1.is_none());
        fs::create_dir(dir.join("B")).unwrap();
        assert!(local_status(&dir, "B").unwrap().0.is_some());
        fs::create_dir_all(dir.join("user1/default")).unwrap();
        fs::create_dir_all(dir.join("user2/SCID")).unwrap();
        assert_eq!(provider_folder(&dir, "user1", "scid").unwrap(), "default");
        assert!(provider_folder(&dir, "user3", "scid").is_err());
        assert_eq!(local_status(&dir, "C").unwrap(), (None, None));
        let long = ("a/".repeat(100)) + "B";
        assert!(valid_container_name(&long) && escape(&long, b"-_").len() > 255);
        assert_eq!(local_status(&dir, &long).unwrap(), (None, None));
        let lock = lock_store(&dir).unwrap();
        assert!(lock_store(&dir).is_err());
        drop(lock);
        assert!(lock_store(&dir).is_ok());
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
