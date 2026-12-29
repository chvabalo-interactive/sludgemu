//! Local XGameSave storage for the account used by ordinary Play. No network or guest writes.
//! Keep the complete on-disk tree (including older layouts and incomplete versions) in a
//! separate, verified snapshot; never pretend a half-written container is an empty save.
use serde::Serialize;
use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File, Metadata, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
#[cfg(windows)]
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};

// Limits apply to the physical snapshot, not the guest's logical save quota. A provider can
// retain older versions, and a title can use more than one provider.
const MAX_ENTRIES: usize = 32768;
const MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_DEPTH: usize = 12;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalSaves {
    title_id: String,
    owner: String,
    profile: String,
    folder_exists: bool,
    backup_exists: bool,
    providers: Vec<Provider>,
    revision: Option<String>,
    files: usize,
    bytes: u64,
}

#[derive(Serialize)]
struct Provider {
    name: String,
    files: usize,
    bytes: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Backup {
    name: String,
    files: usize,
    bytes: u64,
}

// Both keys come from the backend, never from an arbitrary webview path. The runtime shares
// its `unknown` title folder across titles: never inspect or back up that ambiguous location.
fn title_key(title: &str) -> Result<String, String> {
    if title.len() != 8 || !title.bytes().all(|c| c.is_ascii_hexdigit()) || title == "00000000" {
        return Err("Local saves need a valid eight-digit Xbox title ID. This title has no unique storage folder.".into());
    }
    Ok(title.to_ascii_uppercase())
}

fn owner_key(owner: &str) -> io::Result<&str> {
    let (hex, len) = owner.strip_prefix("MSA-").map_or((owner, 16), |hex| (hex, 64));
    if hex.len() == len && hex.bytes().all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b)) {
        Ok(owner)
    } else {
        Err(io::Error::other("Invalid local profile key"))
    }
}

// save_open_provider percent-encodes all bytes except these safe ASCII characters.
fn provider_key(name: &str) -> bool {
    if name.is_empty() || name.len() > 255 { return false; }
    let mut bytes = name.bytes();
    while let Some(b) = bytes.next() {
        if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' { continue; }
        if b != b'%' || !bytes.next().is_some_and(|c| c.is_ascii_hexdigit())
            || !bytes.next().is_some_and(|c| c.is_ascii_hexdigit()) { return false; }
    }
    true
}

fn check_meta(meta: &Metadata) -> io::Result<()> {
    #[cfg(windows)]
    let reparse = meta.file_attributes() & 0x400 != 0;
    #[cfg(not(windows))]
    let reparse = meta.file_type().is_symlink();
    if reparse || !(meta.is_dir() || meta.is_file()) {
        return Err(io::Error::other("Save storage contains a link, junction or unsupported file"));
    }
    Ok(())
}

// Windows: hold directory handles without FILE_SHARE_DELETE so the checked ancestors cannot
// be renamed out from underneath traversal. OPEN_REPARSE_POINT prevents following the leaf.
// Leaf file handles deny writes/deletes while bytes are copied and verified.
fn open_checked(path: &Path, directory: bool) -> io::Result<File> {
    #[cfg(not(windows))]
    check_meta(&fs::symlink_metadata(path)?)?;
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    options.share_mode(if directory { 3 } else { 1 })
        .custom_flags(0x00200000 | if directory { 0x02000000 } else { 0 });
    let file = options.open(path)?;
    let meta = file.metadata()?;
    check_meta(&meta)?;
    if meta.is_dir() != directory {
        return Err(io::Error::other("Save storage changed or has an unexpected file type"));
    }
    Ok(file)
}

fn existing_dir(path: &Path) -> io::Result<Option<File>> {
    match open_checked(path, true) {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn ensure_dir(path: &Path) -> io::Result<File> {
    match fs::create_dir(path) {
        Ok(()) => (),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
        Err(e) => return Err(e),
    }
    open_checked(path, true)
}

struct Store {
    data: PathBuf,
    saves: PathBuf,
    // Root and every ancestor below it stay pinned until the operation completes.
    _guards: Vec<File>,
    saves_guard: Option<File>,
}

impl Store {
    fn open(root: &Path, title: &str) -> io::Result<Option<Self>> {
        let mut path = fs::canonicalize(root)?;
        let mut guards = vec![open_checked(&path, true)?];
        for part in ["sludgemu", title] {
            path.push(part);
            let Some(guard) = existing_dir(&path)? else { return Ok(None) };
            guards.push(guard);
        }
        let saves = path.join("saves");
        let saves_guard = existing_dir(&saves)?;
        Ok(Some(Self { data: path, saves, _guards: guards, saves_guard }))
    }

    fn lock(&self) -> io::Result<File> {
        if self.saves_guard.is_none() {
            return Err(io::Error::new(io::ErrorKind::NotFound, "No live save directory"));
        }
        // Same exclusive handle as runtime SavesLock and launcher cloud import. Never follow a
        // substituted lock link. No process's live save files are changed by an inspect/backup.
        let path = self.saves.join(".import.lock");
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(windows)]
        options.share_mode(0).custom_flags(0x00200000);
        #[cfg(not(windows))]
        if let Ok(meta) = fs::symlink_metadata(&path) { check_meta(&meta)?; }
        let file = options.open(path)?;
        check_meta(&file.metadata()?)?;
        if !file.metadata()?.is_file() { return Err(io::Error::other("Invalid save store lock")); }
        #[cfg(not(windows))]
        file.try_lock()?;
        Ok(file)
    }

    fn lock_if_present(&self) -> io::Result<Option<File>> {
        if self.saves_guard.is_some() { self.lock().map(Some) } else { Ok(None) }
    }

    fn owner(&self, key: &str) -> io::Result<Option<(PathBuf, File)>> {
        if self.saves_guard.is_none() { return Ok(None); }
        let path = self.saves.join(owner_key(key)?);
        Ok(existing_dir(&path)?.map(|guard| (path, guard)))
    }

    // Keep these backups distinct from cloud-import recovery folders: scoped to this exact title
    // and owner, with no overwrite/merge of another profile's existing data.
    fn backups(&self, key: &str, create: bool) -> io::Result<Option<(PathBuf, Vec<File>)>> {
        let mut path = self.data.clone();
        let mut guards = Vec::new();
        for part in ["save_backups", "local", owner_key(key)?] {
            path.push(part);
            let guard = if create { Some(ensure_dir(&path)?) } else { existing_dir(&path)? };
            let Some(guard) = guard else { return Ok(None) };
            guards.push(guard);
        }
        Ok(Some((path, guards)))
    }
}

#[derive(Default)]
struct Inventory {
    providers: Vec<Provider>,
    hash: DefaultHasher,
    entries: usize,
    files: usize,
    bytes: u64,
}

impl Inventory {
    fn revision(&self) -> String { format!("{:016x}", self.hash.finish()) }

    fn track(&mut self, rel: &Path, meta: &Metadata) -> io::Result<()> {
        check_meta(meta)?;
        self.entries += 1;
        if self.entries > MAX_ENTRIES { return Err(io::Error::other("Too many local save files and folders")); }
        rel.hash(&mut self.hash);
        meta.is_dir().hash(&mut self.hash);
        meta.len().hash(&mut self.hash);
        meta.modified()?.hash(&mut self.hash);
        meta.created().ok().hash(&mut self.hash);
        if meta.is_file() {
            self.files += 1;
            self.bytes = self.bytes.saturating_add(meta.len());
            if self.bytes > MAX_BYTES { return Err(io::Error::other("Local save data exceeds the 2 GiB backup limit")); }
        }
        Ok(())
    }
}

fn entries(path: &Path) -> io::Result<Vec<fs::DirEntry>> {
    let mut result = Vec::new();
    for entry in fs::read_dir(path)? {
        result.push(entry?);
        if result.len() > MAX_ENTRIES { return Err(io::Error::other("Too many local save entries")); }
    }
    result.sort_by_key(|e| e.file_name());
    Ok(result)
}

// Exact byte-by-byte readback, not merely a successful copy or matching length. Preserve file
// modification times (the runtime exposes the manifest's timestamp as the save update time).
fn copy_verified(mut source: &File, target: &Path, meta: &Metadata) -> io::Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(windows)]
    options.share_mode(0);
    let mut destination = options.open(target)?;
    if io::copy(&mut source, &mut destination)? != meta.len() {
        return Err(io::Error::other("Save changed while being backed up"));
    }
    destination.set_modified(meta.modified()?)?;
    destination.sync_all()?;
    drop(destination);
    use std::io::{Seek, SeekFrom};
    source.seek(SeekFrom::Start(0))?;
    let mut written = open_checked(target, false)?;
    let mut a = [0u8; 65536];
    let mut b = [0u8; 65536];
    let mut left = meta.len();
    while left != 0 {
        let size = left.min(a.len() as u64) as usize;
        source.read_exact(&mut a[..size])?;
        written.read_exact(&mut b[..size])?;
        if a[..size] != b[..size] { return Err(io::Error::other("Save backup failed byte verification")); }
        left -= size as u64;
    }
    if source.read(&mut a[..1])? != 0 || written.read(&mut b[..1])? != 0 {
        return Err(io::Error::other("Save backup changed during verification"));
    }
    Ok(())
}

// Scan and (optionally) copy only this exact owner. Include old/incomplete versions and legacy
// layout files rather than attempting to repair/migrate the runtime store in the launcher.
fn walk(root: &Path, rel: &Path, to: Option<&Path>, depth: usize, inventory: &mut Inventory) -> io::Result<()> {
    if depth > MAX_DEPTH { return Err(io::Error::other("Save storage is unexpectedly deeply nested")); }
    let path = root.join(rel);
    let _guard = open_checked(&path, true)?;
    for entry in entries(&path)? {
        let child = rel.join(entry.file_name());
        let meta = fs::symlink_metadata(entry.path())?;
        check_meta(&meta)?;
        let file = open_checked(&entry.path(), meta.is_dir())?;
        let meta = file.metadata()?;
        inventory.track(&child, &meta)?;
        if meta.is_dir() {
            let _target = to.map(|dst| ensure_dir(&dst.join(&child))).transpose()?;
            walk(root, &child, to, depth + 1, inventory)?;
        } else if let Some(dst) = to {
            copy_verified(&file, &dst.join(&child), &meta)?;
        }
    }
    Ok(())
}

fn inventory(owner: &Path, destination: Option<&Path>) -> io::Result<Inventory> {
    let mut result = Inventory::default();
    let _guard = open_checked(owner, true)?;
    for entry in entries(owner)? {
        let name = entry.file_name().into_string().map_err(|_| io::Error::other("Unexpected provider folder name"))?;
        if !provider_key(&name) { return Err(io::Error::other("Unexpected provider folder name")); }
        let dir = open_checked(&entry.path(), true)?;
        let rel = Path::new(&name);
        result.track(rel, &dir.metadata()?)?;
        let _target = destination.map(|dst| ensure_dir(&dst.join(rel))).transpose()?;
        let (before_files, before_bytes) = (result.files, result.bytes);
        walk(owner, rel, destination, 1, &mut result)?;
        result.providers.push(Provider { name, files: result.files - before_files, bytes: result.bytes - before_bytes });
    }
    Ok(result)
}

fn local_root() -> Result<PathBuf, String> {
    std::env::var_os("LOCALAPPDATA").filter(|p| !p.is_empty()).map(PathBuf::from)
        .ok_or_else(|| "LOCALAPPDATA is not set.".into())
}

fn local_error(e: io::Error) -> String { format!("Local save storage is unavailable: {e}. Close running games and retry.") }

pub fn list(title: &str, force_offline: bool) -> Result<LocalSaves, String> {
    let identity = crate::account::effective_local_identity(force_offline)?;
    list_for(&local_root()?, title, &identity.owner_folder(), identity.label())
}

fn list_for(root: &Path, title: &str, owner: &str, label: &str) -> Result<LocalSaves, String> {
    let title_id = title_key(title)?;
    owner_key(owner).map_err(local_error)?;
    let mut summary = LocalSaves { title_id: title_id.clone(), owner: owner.into(), profile: label.into(), folder_exists: false,
        backup_exists: false, providers: Vec::new(), revision: None, files: 0, bytes: 0 };
    let Some(store) = Store::open(root, &title_id).map_err(local_error)? else { return Ok(summary) };
    let _lock = store.lock_if_present().map_err(local_error)?;
    summary.backup_exists = store.backups(owner, false).map_err(local_error)?.is_some();
    if let Some((path, _guard)) = store.owner(owner).map_err(local_error)? {
        let found = inventory(&path, None).map_err(local_error)?;
        summary.folder_exists = true;
        summary.revision = Some(found.revision());
        summary.providers = found.providers;
        summary.files = found.files;
        summary.bytes = found.bytes;
    }
    Ok(summary)
}

fn check_owner(expected: &str, actual: &str) -> Result<(), String> {
    if expected != actual { return Err("The local save profile changed. Refresh the list before continuing.".into()); }
    Ok(())
}

pub fn open_folder(title: &str, force_offline: bool, expected_owner: &str, backups: bool) -> Result<(), String> {
    let identity = crate::account::effective_local_identity(force_offline)?;
    let owner = identity.owner_folder();
    check_owner(expected_owner, &owner)?;
    let store = Store::open(&local_root()?, &title_key(title)?).map_err(local_error)?
        .ok_or("No local save folder yet. Start the game and save first.")?;
    let _lock = store.lock_if_present().map_err(local_error)?;
    // Keep the checked directory handles until Explorer is started. Only open existing, scoped
    // directories built from the imported title and the authoritative owner, with no raw path IPC.
    let (path, _guards) = if backups {
        store.backups(&owner, false).map_err(local_error)?.ok_or("No local backups yet.")?
    } else {
        let (path, guard) = store.owner(&owner).map_err(local_error)?.ok_or("No local save folder yet.")?;
        (path, vec![guard])
    };
    check_owner(&owner, &crate::account::effective_local_identity(force_offline)?.owner_folder())?;
    std::process::Command::new("explorer.exe").arg(crate::paths::strip_verbatim_prefix(&path)).spawn()
        .map(|_| ()).map_err(|e| format!("Cannot open the local save folder: {e}"))
}

pub fn backup(title: &str, force_offline: bool, expected_owner: &str, revision: &str) -> Result<Backup, String> {
    let identity = crate::account::effective_local_identity(force_offline)?;
    let owner = identity.owner_folder();
    check_owner(expected_owner, &owner)?;
    backup_for(&local_root()?, title, &owner, revision, || {
        check_owner(&owner, &crate::account::effective_local_identity(force_offline)?.owner_folder())
    })
}

fn backup_for(root: &Path, title: &str, owner: &str, revision: &str, still_selected: impl FnOnce() -> Result<(), String>) -> Result<Backup, String> {
    let title = title_key(title)?;
    let store = Store::open(root, &title).map_err(local_error)?.ok_or("No local saves to back up.")?;
    let _lock = store.lock().map_err(local_error)?;
    let (source, _source_guard) = store.owner(owner).map_err(local_error)?.ok_or("No local saves to back up.")?;
    let before = inventory(&source, None).map_err(local_error)?;
    if before.revision() != revision { return Err("Local saves changed. Refresh the list before backing up.".into()); }
    if before.files == 0 { return Err("No local save files to back up.".into()); }
    let (backups, _guards) = store.backups(owner, true).map_err(local_error)?.unwrap();
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|_| "Invalid system clock")?.as_secs();
    // Create a unique staging directory, copy independent files and verify before publishing.
    // The final folder is never overwritten, even if an earlier operation crashed.
    let (name, stage, final_path) = (0..1000).find_map(|serial| {
        let name = format!("{now}-{}-{serial}", std::process::id());
        let final_path = backups.join(&name);
        let stage = backups.join(format!("{name}.partial"));
        if fs::symlink_metadata(&final_path).is_ok() { return None; }
        match fs::create_dir(&stage) {
            Ok(()) => Some(Ok((name, stage, final_path))),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => None,
            Err(e) => Some(Err(e)),
        }
    }).ok_or("Too many local backup folders.")?.map_err(local_error)?;
    let result = (|| {
        let _stage_guard = open_checked(&stage, true).map_err(local_error)?;
        // Retain the runtime's directory shape for manual recovery from this portable snapshot.
        let saves = stage.join("saves");
        let _saves = ensure_dir(&saves).map_err(local_error)?;
        let target = saves.join(owner);
        let _target = ensure_dir(&target).map_err(local_error)?;
        let copied = inventory(&source, Some(&target)).map_err(local_error)?;
        if copied.revision() != revision || inventory(&source, None).map_err(local_error)?.revision() != revision {
            return Err("Local saves changed while backing up. Refresh and retry.".into());
        }
        still_selected()?;
        Ok(Backup { name, files: copied.files, bytes: copied.bytes })
    })().and_then(|backup| {
        // Windows rename does not replace an existing nonempty directory. Explicitly refuse even
        // an empty destination; the reserved stage name is unique within our locked store.
        if fs::symlink_metadata(&final_path).is_ok() { return Err("Backup destination already exists.".into()); }
        fs::rename(&stage, &final_path).map_err(local_error)?;
        Ok(backup)
    });
    if result.is_err() { let _ = fs::remove_dir_all(&stage); }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    const OFFLINE: &str = "0009000000000001";
    const OTHER: &str = "0009000000000002";
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!("sludgemu-local-{}-{}", std::process::id(), SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
        fn data(&self) -> PathBuf { self.0.join("sludgemu/1234ABCD") }
        fn owner(&self, id: &str) -> PathBuf { self.data().join("saves").join(id) }
        fn write(&self, id: &str, rel: &str, bytes: &[u8]) {
            let file = self.owner(id).join(rel);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, bytes).unwrap();
        }
        fn list(&self) -> LocalSaves { list_for(&self.0, "1234abcd", OFFLINE, "Offline player").unwrap() }
    }
    impl Drop for Fixture { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

    #[test]
    fn missing_title_and_invalid_paths_never_scan_shared_storage() {
        let f = Fixture::new();
        assert!(!f.list().folder_exists);
        assert!(!f.0.join("sludgemu").exists());
        for title in ["unknown", "0", "00000000", "../x", "123456789", "\\\\server"] { assert!(title_key(title).is_err()); }
        assert!(owner_key("../other").is_err());
        assert!(owner_key(&format!("MSA-{}", "A".repeat(64))).is_ok());
        assert!(provider_key("Config%2Fname-1"));
        for name in [".", "..", "a/b", "a%2", "a%XX", "a\\b", "a:b"] { assert!(!provider_key(name)); }
    }

    #[test]
    fn exact_owner_backup_copies_all_versions_and_legacy_without_mutating_sources() {
        let f = Fixture::new();
        f.write(OFFLINE, "default/A~123/v1/manifest", b"manifest");
        f.write(OFFLINE, "default/A~123/v1/0", b"payload");
        f.write(OFFLINE, "default/A~123/v2.new/0", b"partial");
        f.write(OFFLINE, "default/Legacy/.display", b"legacy");
        f.write(OFFLINE, "Config%2Fname/A~123/v1/0", b"different provider");
        f.write(OTHER, "default/secret", b"other user's data");
        let before = f.list();
        assert_eq!(before.files, 5);
        assert_eq!(before.providers.len(), 2);
        let revision = before.revision.as_deref().unwrap();
        let first = backup_for(&f.0, "1234ABCD", OFFLINE, revision, || Ok(())).unwrap();
        let second = backup_for(&f.0, "1234ABCD", OFFLINE, revision, || Ok(())).unwrap();
        assert_ne!(first.name, second.name);
        let snapshot = f.data().join("save_backups/local").join(OFFLINE).join(first.name).join("saves");
        assert!(!snapshot.join(OTHER).exists());
        let copied = snapshot.join(OFFLINE);
        assert_eq!(fs::read(copied.join("default/A~123/v1/0")).unwrap(), b"payload");
        assert_eq!(fs::read(copied.join("default/A~123/v2.new/0")).unwrap(), b"partial");
        assert_eq!(fs::read(copied.join("default/Legacy/.display")).unwrap(), b"legacy");
        assert_eq!(fs::metadata(copied.join("default/A~123/v1/manifest")).unwrap().modified().unwrap(), fs::metadata(f.owner(OFFLINE).join("default/A~123/v1/manifest")).unwrap().modified().unwrap());
        assert_eq!(f.list().revision, before.revision);
        fs::write(copied.join("default/A~123/v1/0"), b"not linked").unwrap();
        assert_eq!(fs::read(f.owner(OFFLINE).join("default/A~123/v1/0")).unwrap(), b"payload");
    }

    #[test]
    fn retained_backups_remain_visible_without_live_saves() {
        let f = Fixture::new();
        fs::create_dir_all(f.data().join("save_backups/local").join(OFFLINE).join("snapshot")).unwrap();
        let summary = f.list();
        assert!(!summary.folder_exists && summary.backup_exists);
        assert!(!f.data().join("saves").exists());
        assert!(backup_for(&f.0, "1234ABCD", OFFLINE, "old", || Ok(())).is_err());
        assert!(!f.data().join("saves").exists());
    }

    #[test]
    fn stale_selection_and_locked_store_refuse_backup() {
        let f = Fixture::new();
        f.write(OFFLINE, "default/v1/0", b"a");
        let reviewed = f.list().revision.unwrap();
        assert!(check_owner(OTHER, OFFLINE).is_err());
        f.write(OFFLINE, "default/v2/0", b"b");
        assert!(backup_for(&f.0, "1234ABCD", OFFLINE, &reviewed, || Ok(())).is_err());
        let fresh = f.list().revision.unwrap();
        let store = Store::open(&f.0, "1234ABCD").unwrap().unwrap();
        let lock = store.lock().unwrap();
        assert!(list_for(&f.0, "1234ABCD", OFFLINE, "Offline player").is_err());
        assert!(backup_for(&f.0, "1234ABCD", OFFLINE, &fresh, || Ok(())).is_err());
        drop(lock);
        assert!(backup_for(&f.0, "1234ABCD", OFFLINE, &fresh, || check_owner(OFFLINE, OTHER)).is_err());
        let backups = f.data().join("save_backups/local").join(OFFLINE);
        assert_eq!(fs::read_dir(backups).unwrap().count(), 0);
        assert_eq!(fs::read(f.owner(OFFLINE).join("default/v1/0")).unwrap(), b"a");
    }

    #[cfg(unix)]
    #[test]
    fn refuses_links_at_ancestor_owner_provider_and_blob() {
        use std::os::unix::fs::symlink;
        let f = Fixture::new();
        let external = Fixture::new();
        fs::write(external.0.join("secret"), b"private").unwrap();
        f.write(OFFLINE, "default/A/v1/0", b"owned");
        let provider = f.owner(OFFLINE).join("default");
        let revision = f.list().revision.unwrap();
        symlink(external.0.join("secret"), provider.join("blob-link")).unwrap();
        assert!(list_for(&f.0, "1234abcd", OFFLINE, "Offline player").is_err());
        assert!(backup_for(&f.0, "1234ABCD", OFFLINE, &revision, || Ok(())).is_err());
        fs::remove_file(provider.join("blob-link")).unwrap();
        symlink(&external.0, f.owner(OFFLINE).join("evil")).unwrap();
        assert!(list_for(&f.0, "1234abcd", OFFLINE, "Offline player").is_err());
        fs::remove_file(f.owner(OFFLINE).join("evil")).unwrap();
        symlink(&external.0, f.owner(OTHER)).unwrap();
        assert!(list_for(&f.0, "1234abcd", OTHER, "Other").is_err());
        symlink(&external.0, f.data().join("save_backups")).unwrap();
        assert!(backup_for(&f.0, "1234ABCD", OFFLINE, &revision, || Ok(())).is_err());
        assert_eq!(fs::read(external.0.join("secret")).unwrap(), b"private");
    }
}
