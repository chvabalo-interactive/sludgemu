use crate::config::TitleEntry;
use crate::paths::{canonical_stripped, check_max_path, is_under};
use std::path::{Path, PathBuf};

const CONFIG_NAME: &str = "MicrosoftGame.Config";
/// What first-generation Xbox One packages describe themselves with instead.
const MANIFEST_NAME: &str = "AppxManifest.xml";
const CONFIG_MAX_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TitleMeta {
    pub display_name: String,
    pub title_id: String,
    pub store_id: String,
    pub publisher: String,
    pub description: String,
    pub version: String,
}

#[derive(Debug, Clone)]
pub struct ResolvedTitle {
    pub dir: PathBuf,
    pub exe_path: PathBuf,
    pub exe_name: String,
    pub kind: String,
    pub meta: TitleMeta,
}

fn find_tag_range(xml: &str, tag: &str) -> Option<(usize, usize)> {
    // Mirrors xml_find_tag in src/core/title.cpp: the character after the
    // tag name must be whitespace, '>' or '/', so <Executable does not
    // match the <ExecutableList> container that precedes it.
    let needle = format!("<{}", tag);
    let mut from = 0usize;
    loop {
        let rel = xml[from..].find(&needle)?;
        let tag_start = from + rel;
        let after_name = tag_start + needle.len();
        let boundary = xml[after_name..].chars().next();
        if matches!(boundary, Some(' ' | '\t' | '\r' | '\n' | '>' | '/')) {
            let gt = xml[after_name..].find('>')? + after_name;
            return Some((tag_start, gt));
        }
        from = tag_start + 1;
    }
}

fn find_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let (tag_start, gt) = find_tag_range(xml, tag)?;
    let needle_len = tag.len() + 1;
    Some(&xml[tag_start + needle_len..gt])
}

fn xml_attr<'a>(tag_text: &'a str, attr: &str) -> Option<&'a str> {
    let mut search_from = 0usize;
    while let Some(rel) = tag_text[search_from..].find(attr) {
        let pos = search_from + rel;
        let boundary_ok =
            pos == 0 || matches!(tag_text.as_bytes()[pos - 1], b' ' | b'\t' | b'\n' | b'\r');
        let after = &tag_text[pos + attr.len()..];
        if boundary_ok {
            if let Some(after_eq) = after.strip_prefix("=\"") {
                if let Some(end) = after_eq.find('"') {
                    return Some(&after_eq[..end]);
                }
            }
        }
        search_from = pos + attr.len();
        if search_from >= tag_text.len() {
            break;
        }
    }
    None
}

fn xml_text<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let (_tag_start, gt) = find_tag_range(xml, tag)?;
    let rest = &xml[gt + 1..];
    let end = rest.find('<').unwrap_or(rest.len());
    Some(rest[..end].trim())
}

/// A package description, read as text. None if absent or implausibly large.
fn read_xml(dir: &Path, name: &str) -> Option<String> {
    let path = dir.join(name);
    let metadata = std::fs::metadata(&path).ok()?;
    if !metadata.is_file() || metadata.len() > CONFIG_MAX_BYTES {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// The manifest of a first-generation Xbox One package: only without a
/// MicrosoftGame.Config, which later packages carry beside their manifest,
/// and only with an OSName, which Windows apps don't have. Its value isn't
/// fixed: early packages name a system version there instead of "era".
fn read_manifest(dir: &Path) -> Option<String> {
    if dir.join(CONFIG_NAME).exists() {
        return None;
    }
    read_xml(dir, MANIFEST_NAME).filter(|xml| find_tag(xml, "mx:OSName").is_some())
}

/// Whether the native side can find the executable from the folder alone.
pub fn has_config(dir: &Path) -> bool {
    dir.join(CONFIG_NAME).is_file()
}

/// The publisher of the Xbox 360 title a back-compatible package wraps, whose
/// own manifest only has placeholders. The package names the title's ID in its
/// protocol, and those IDs start with two letters for the publisher.
fn xbox_360_publisher(xml: &str) -> Option<&'static str> {
    let id = xml.split("\"ms-360-").nth(1)?;
    Some(match id.get(..4)?.to_ascii_uppercase().as_str() {
        "4156" => "Activision",
        "4253" => "Bethesda Softworks",
        "4343" => "Capcom",
        "434D" => "Codemasters",
        "4541" => "Electronic Arts",
        "4553" => "Eidos Interactive",
        "4B4E" => "Konami",
        "4D53" => "Microsoft Studios",
        "4E4D" => "Namco Bandai",
        "5345" => "SEGA",
        "5351" => "Square Enix",
        "5451" => "THQ",
        "5454" => "Take-Two Interactive",
        "5553" => "Ubisoft",
        "5752" => "Warner Bros. Interactive",
        _ => return None,
    })
}

/// Reads MicrosoftGame.Config strictly read-only (modeled on
/// title_resolve in src/core/title.cpp). The title package may be on
/// read-only media; the launcher never writes into it.
fn read_meta(dir: &Path) -> TitleMeta {
    let mut meta = TitleMeta::default();
    let manifest = read_manifest(dir);
    let Some(xml) = manifest.clone().or_else(|| read_xml(dir, CONFIG_NAME)) else {
        return meta;
    };
    if manifest.is_some() {
        let text = |tag| xml_text(&xml, tag).unwrap_or_default().to_string();
        meta.display_name = text("DisplayName");
        meta.publisher = text("PublisherDisplayName");
        meta.description = text("Description");
        let fission = find_tag(&xml, "mx:XboxFission");
        if fission.and_then(|t| xml_attr(t, "IsFissionApp")) == Some("true") {
            meta.publisher = xbox_360_publisher(&xml).unwrap_or_default().to_string();
            meta.description.clear();
        }
        if let Some(id) = find_tag(&xml, "mx:XboxLive").and_then(|t| xml_attr(t, "TitleId")) {
            meta.title_id = id.to_string();
        }
    }
    if let Some(exe_tag) = find_tag(&xml, "Executable") {
        if let Some(d) = xml_attr(exe_tag, "OverrideDisplayName") {
            meta.display_name = d.to_string();
        }
    }
    if let Some(sv) = find_tag(&xml, "ShellVisuals") {
        if meta.display_name.is_empty() {
            if let Some(d) = xml_attr(sv, "DefaultDisplayName") {
                meta.display_name = d.to_string();
            }
        }
        if let Some(d) = xml_attr(sv, "Description") {
            meta.description = d.to_string();
        }
        if let Some(p) = xml_attr(sv, "PublisherDisplayName") {
            meta.publisher = p.to_string();
        }
    }
    if let Some(v) = xml_text(&xml, "TitleId") {
        meta.title_id = v.to_string();
    }
    if let Some(v) = xml_text(&xml, "StoreId") {
        meta.store_id = v.to_string();
    }
    if let Some(id_tag) = find_tag(&xml, "Identity") {
        if let Some(v) = xml_attr(id_tag, "Version") {
            meta.version = v.to_string();
        }
    }
    // Localized packages name resources in their resources.pri instead of
    // carrying the text; an unresolved reference is no better than no name.
    for field in [
        &mut meta.display_name,
        &mut meta.description,
        &mut meta.publisher,
    ] {
        if field.starts_with("ms-resource:") {
            *field = load_resource(dir, field).unwrap_or_default();
        }
    }
    meta
}

/// The ms-resource URI for a manifest value: a bare name lives in the
/// package's default "resources" map, a path is package-relative.
fn resource_uri(value: &str) -> Option<String> {
    let rest = value.strip_prefix("ms-resource:")?;
    Some(if rest.starts_with("//") {
        value.to_string()
    } else if rest.contains('/') {
        format!("ms-resource:///{}", rest.trim_start_matches('/'))
    } else {
        format!("ms-resource:///resources/{}", rest)
    })
}

/// Reads the string for the host's language from the package's own
/// resources.pri, which works without the package being registered.
fn load_resource(dir: &Path, value: &str) -> Option<String> {
    use windows_sys::Win32::UI::Shell::SHLoadIndirectString;
    let source = format!(
        "@{{{}? {}}}",
        dir.join("resources.pri").display(),
        resource_uri(value)?
    );
    let source: Vec<u16> = source.encode_utf16().chain([0]).collect();
    let mut out = [0u16; 1024];
    let hr = unsafe {
        SHLoadIndirectString(
            source.as_ptr(),
            out.as_mut_ptr(),
            out.len() as u32,
            std::ptr::null(),
        )
    };
    let len = out.iter().position(|&c| c == 0).unwrap_or(out.len());
    (hr >= 0 && len > 0).then(|| String::from_utf16_lossy(&out[..len]))
}

/// ShellVisuals artwork file names referenced by the package manifest,
/// the splash screen first, then wide tiles. Attribute values are split out of the tag text;
/// only values that look like image paths survive. Safety (relative
/// path, containment) is enforced by the artwork loader.
pub fn parse_shell_artwork(xml: &str) -> Vec<String> {
    let Some((tag_start, gt)) = find_tag_range(xml, "ShellVisuals") else {
        return Vec::new();
    };
    let tag_text = &xml[tag_start..gt];
    let mut values: Vec<String> = Vec::new();
    for (i, part) in tag_text.split('"').enumerate() {
        if i % 2 == 1 {
            let v = part.trim();
            let lower = v.to_ascii_lowercase();
            let is_image = lower.ends_with(".png")
                || lower.ends_with(".jpg")
                || lower.ends_with(".jpeg")
                || lower.ends_with(".webp")
                || lower.ends_with(".bmp")
                || lower.ends_with(".ico");
            if is_image && !v.contains(' ') {
                values.push(v.to_string());
            }
        }
    }
    values.sort_by_key(|v| {
        let l = v.to_ascii_lowercase();
        (!l.contains("splash"), !l.contains("wide"))
    });
    values
}

pub fn shell_artwork_names(dir: &Path) -> Vec<String> {
    if let Some(xml) = read_manifest(dir) {
        let splash = find_tag(&xml, "SplashScreen").and_then(|t| xml_attr(t, "Image"));
        return splash.map(str::to_string).into_iter().collect();
    }
    read_xml(dir, CONFIG_NAME)
        .map(|xml| parse_shell_artwork(&xml))
        .unwrap_or_default()
}

fn config_exe_name(dir: &Path) -> Option<String> {
    let manifest = read_manifest(dir);
    let config = read_xml(dir, CONFIG_NAME);
    let name = match (&manifest, &config) {
        (Some(xml), _) => xml_attr(find_tag(xml, "Application")?, "Executable")?,
        (None, Some(xml)) => xml_attr(find_tag(xml, "Executable")?, "Name")?,
        (None, None) => return None,
    };
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

/// The executable name from the package description is a path relative to the
/// package root and may name a subfolder. Only plain folder and file names
/// are accepted: a root, drive prefix, '.' or '..' would let a crafted config
/// point the launcher outside the package (the native loader joins it the
/// same way, so rejecting here is a hard guard, not a cosmetic one).
fn package_relative(name: &str) -> Result<String, String> {
    let normal = Path::new(name)
        .components()
        .all(|c| matches!(c, std::path::Component::Normal(_)));
    if name.is_empty() || name.contains(':') || !normal {
        return Err(format!(
            "Executable name in the package description is not a path inside the package: {}",
            name
        ));
    }
    Ok(name.to_string())
}

/// The title's folder inside an unpacked package, which holds one folder per
/// volume: the title's and the system's. None unless exactly one lists an
/// executable.
fn title_volume(dir: &Path) -> Option<PathBuf> {
    let mut volumes = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| config_exe_name(p).is_some());
    volumes.next().filter(|_| volumes.next().is_none())
}

/// Validates a user-picked path for addition. Returns the canonical,
/// verbatim-stripped stored form plus metadata. Symlinks are resolved by
/// canonicalization, so the stored path and every later containment check
/// operate on real locations.
pub fn resolve_for_add(input: &Path) -> Result<ResolvedTitle, String> {
    if input.as_os_str().is_empty() {
        return Err("No path was selected.".to_string());
    }
    let canonical = canonical_stripped(input)?;
    check_max_path(&canonical, "Title")?;
    let metadata = std::fs::metadata(&canonical)
        .map_err(|e| format!("Cannot stat {}: {}", canonical.display(), e))?;

    if metadata.is_dir() {
        let dir = canonical;
        let Some(exe_name) = config_exe_name(&dir) else {
            if let Some(volume) = title_volume(&dir) {
                return resolve_for_add(&volume);
            }
            return Err(format!(
                "No MicrosoftGame.Config or Xbox One AppxManifest.xml that lists an executable in: {}",
                dir.display()
            ));
        };
        let exe_name = package_relative(&exe_name)?;
        let exe_path = dir.join(&exe_name);
        check_max_path(&exe_path, "Title executable")?;
        if !exe_path.is_file() {
            return Err(format!(
                "Title executable not found: {}",
                exe_path.display()
            ));
        }
        let exe_canonical = canonical_stripped(&exe_path)?;
        if !is_under(&exe_canonical, &dir) {
            return Err("Title executable resolves outside the package folder.".to_string());
        }
        let mut meta = read_meta(&dir);
        if meta.display_name.is_empty() {
            meta.display_name = exe_path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| exe_name.clone());
        }
        Ok(ResolvedTitle {
            dir,
            exe_path,
            exe_name,
            kind: "package".to_string(),
            meta,
        })
    } else if metadata.is_file() {
        let is_exe = canonical
            .extension()
            .map(|e| e.eq_ignore_ascii_case("exe"))
            .unwrap_or(false);
        if !is_exe {
            return Err("Choose a title executable (.exe) or a package folder.".to_string());
        }
        let exe_path = canonical;
        let dir = exe_path
            .parent()
            .map(|p| p.to_path_buf())
            .ok_or_else(|| "Executable path has no parent folder.".to_string())?;
        let exe_name = exe_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let mut meta = read_meta(&dir);
        if meta.display_name.is_empty() {
            meta.display_name = exe_path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| exe_name.clone());
        }
        Ok(ResolvedTitle {
            dir,
            exe_path,
            exe_name,
            kind: "exe".to_string(),
            meta,
        })
    } else {
        Err("Choose a title executable (.exe) or a package folder.".to_string())
    }
}

fn valid_title_id(value: &str) -> Option<u32> {
    u32::from_str_radix(value.trim(), 16).ok().filter(|id| *id != 0)
}

fn executable_sha256(path: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("Cannot verify executable identity: {e}"))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buffer).map_err(|e| format!("Cannot read executable identity: {e}"))?;
        if n == 0 { break; }
        digest.update(&buffer[..n]);
    }
    Ok(digest.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub fn identity_fingerprint(title: &ResolvedTitle) -> Result<Option<String>, String> {
    if valid_title_id(&title.meta.title_id).is_some() || !title.meta.store_id.trim().is_empty() {
        Ok(None)
    } else {
        executable_sha256(&title.exe_path).map(Some)
    }
}

/// A relink is a move of the same title, never replacement by an unrelated
/// executable. A version change is fine when stable package IDs agree. Raw
/// executable-only entries instead require the exact byte identity.
pub fn relink_entry(entry: &TitleEntry, resolved: &ResolvedTitle) -> Result<TitleEntry, String> {
    if entry.kind != resolved.kind {
        return Err("Choose the same kind of installation as the original entry.".into());
    }
    let old_id = valid_title_id(&entry.title_id);
    let new_id = valid_title_id(&resolved.meta.title_id);
    let old_store = entry.store_id.trim();
    let new_store = resolved.meta.store_id.trim();
    let same_title = old_id.is_some() && old_id == new_id;
    let same_store = !old_store.is_empty() && old_store.eq_ignore_ascii_case(new_store);
    // Native save namespaces use title IDs, including the absence of one.
    // Even matching StoreId or executable bytes must not switch that namespace.
    let conflicting_title = old_id != new_id || (old_id.is_none() &&
        !entry.title_id.trim().eq_ignore_ascii_case(resolved.meta.title_id.trim()));
    let conflicting_store = !old_store.is_empty() && !new_store.is_empty() && !same_store;
    let mismatch = "The selected installation is not the same game. Choose its new location instead.";
    if conflicting_title || conflicting_store {
        return Err(mismatch.into());
    }
    let fingerprint = if same_title || same_store {
        // An explicitly selected executable in a package may share that
        // package's metadata with other binaries; keep the original exe name.
        if entry.kind == "exe" && !entry.exe_name.eq_ignore_ascii_case(&resolved.exe_name) {
            return Err(mismatch.into());
        }
        None
    } else if old_id.is_none() && old_store.is_empty() {
        let old_hash = match &entry.executable_sha256 {
            Some(hash) => hash.clone(),
            None => executable_sha256(&exe_path_for(entry)).map_err(|_| {
                "This older library entry has no verifiable title identity and its original executable is unavailable. Reconnect it first, or add the new installation separately.".to_string()
            })?,
        };
        let new_hash = executable_sha256(&resolved.exe_path)?;
        if new_hash != old_hash {
            return Err(mismatch.into());
        }
        Some(new_hash)
    } else {
        return Err(mismatch.into());
    };

    let mut updated = entry.clone();
    updated.path_label = stored_path(resolved).display().to_string();
    updated.exe_name = resolved.exe_name.clone();
    // A validated title ID stays the same; preserve the store ID if a new package omits it.
    if new_id.is_some() { updated.title_id = resolved.meta.title_id.clone(); }
    if !new_store.is_empty() { updated.store_id = resolved.meta.store_id.clone(); }
    updated.display_name = resolved.meta.display_name.clone();
    updated.publisher = resolved.meta.publisher.clone();
    updated.description = resolved.meta.description.clone();
    updated.version = resolved.meta.version.clone();
    updated.executable_sha256 = fingerprint;
    Ok(updated)
}

pub fn stored_path(resolved: &ResolvedTitle) -> &Path {
    if resolved.kind == "package" { &resolved.dir } else { &resolved.exe_path }
}

/// The package directory for a stored entry, re-canonicalized at use time
/// so artwork confinement always measures against the real location.
pub fn package_dir(entry: &TitleEntry) -> Result<PathBuf, String> {
    let stored = Path::new(&entry.path_label);
    let canonical = canonical_stripped(stored)?;
    if entry.kind == "package" {
        Ok(canonical)
    } else {
        canonical
            .parent()
            .map(|p| p.to_path_buf())
            .ok_or_else(|| "Stored title path has no parent folder.".to_string())
    }
}

pub fn exe_path_for(entry: &TitleEntry) -> PathBuf {
    let stored = Path::new(&entry.path_label);
    if entry.kind == "package" {
        stored.join(&entry.exe_name)
    } else {
        stored.to_path_buf()
    }
}

pub fn recheck(entry: &TitleEntry) -> (bool, bool) {
    let stored = Path::new(&entry.path_label);
    let exists = stored.exists();
    let exe_exists = if entry.kind == "package" {
        stored.join(&entry.exe_name).is_file()
    } else {
        stored.is_file()
    };
    (exists, exe_exists)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static FIXTURE_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn fixture(config_xml: &str, exe_name: &str) -> PathBuf {
        let n = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("sludge-launcher-test-{}-{}", std::process::id(), n));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("MicrosoftGame.Config"), config_xml).unwrap();
        std::fs::write(dir.join(exe_name), b"MZ").unwrap();
        dir
    }

    fn library_entry(title: &ResolvedTitle) -> TitleEntry {
        TitleEntry {
            id: "0123456789abcdef0123456789abcdef".into(),
            path_label: stored_path(title).display().to_string(),
            kind: title.kind.clone(),
            display_name: title.meta.display_name.clone(),
            title_id: title.meta.title_id.clone(),
            store_id: title.meta.store_id.clone(),
            publisher: title.meta.publisher.clone(),
            description: title.meta.description.clone(),
            version: title.meta.version.clone(),
            exe_name: title.exe_name.clone(),
            added_at: 20,
            favorite: true,
            last_played_at: Some(40),
            executable_sha256: identity_fingerprint(title).unwrap(),
        }
    }

    #[test]
    fn relink_keeps_library_identity_and_refuses_other_games() {
        let xml = r#"<Game><Identity Version="1.0"/><Executable Name="game.exe"/><TitleId>ABCD1234</TitleId><StoreId>STORE</StoreId></Game>"#;
        let old_dir = fixture(xml, "game.exe");
        let new_dir = fixture(&xml.replace("1.0", "2.0"), "game.exe");
        let bad_dir = fixture(&xml.replace("ABCD1234", "ABCD1235"), "game.exe");
        let missing_id = fixture(&xml.replace("<TitleId>ABCD1234</TitleId>", ""), "game.exe");
        let old = library_entry(&resolve_for_add(&old_dir).unwrap());
        std::fs::remove_dir_all(&old_dir).unwrap(); // moved installation
        let new = relink_entry(&old, &resolve_for_add(&new_dir).unwrap()).unwrap();
        assert_eq!(new.id, old.id);
        assert_eq!(new.added_at, old.added_at);
        assert_eq!(new.last_played_at, old.last_played_at);
        assert!(new.favorite);
        assert_eq!(new.version, "2.0");
        assert_ne!(new.path_label, old.path_label);
        assert!(relink_entry(&old, &resolve_for_add(&bad_dir).unwrap()).is_err());
        assert!(relink_entry(&old, &resolve_for_add(&missing_id).unwrap()).is_err());
        let no_id = library_entry(&resolve_for_add(&missing_id).unwrap());
        assert!(relink_entry(&no_id, &resolve_for_add(&new_dir).unwrap()).is_err());
        let _ = std::fs::remove_dir_all(&missing_id);
        let _ = std::fs::remove_dir_all(&new_dir);
        let _ = std::fs::remove_dir_all(&bad_dir);
    }

    #[test]
    fn metadata_less_relink_uses_exact_binary_identity() {
        let old_dir = fixture("<Game/>", "game.exe");
        let new_dir = fixture("<Game/>", "game.exe");
        let old = library_entry(&resolve_for_add(&old_dir.join("game.exe")).unwrap());
        assert!(old.executable_sha256.is_some());
        std::fs::remove_dir_all(&old_dir).unwrap();
        let new_path = new_dir.join("game.exe");
        let resolved = resolve_for_add(&new_path).unwrap();
        assert!(relink_entry(&old, &resolved).is_ok());
        std::fs::write(&new_path, b"MZdifferent").unwrap();
        assert!(relink_entry(&old, &resolved).is_err());
        let _ = std::fs::remove_dir_all(&new_dir);
    }

    #[test]
    fn resolves_package_with_executable_list_layout() {
        let xml = "<Game><Identity Version=\"1.0.2.1\"/><ExecutableList><Executable Name=\"game.exe\" OverrideDisplayName=\"My Game\"/></ExecutableList><TitleId>ABCD1234</TitleId></Game>";
        let dir = fixture(xml, "game.exe");
        let resolved = resolve_for_add(&dir).unwrap();
        assert_eq!(resolved.kind, "package");
        assert_eq!(resolved.exe_name, "game.exe");
        assert_eq!(resolved.meta.display_name, "My Game");
        assert_eq!(resolved.meta.title_id, "ABCD1234");
        assert_eq!(resolved.meta.version, "1.0.2.1");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_first_generation_package_from_its_manifest() {
        let xml = "<Package><Identity Name=\"x\" Version=\"1.5.0.0\"/><Properties><DisplayName>My Game</DisplayName><PublisherDisplayName>Pub</PublisherDisplayName><Description>Desc</Description></Properties><Prerequisites><mx:OSName>era</mx:OSName></Prerequisites><Applications><Application Id=\"App\" Executable=\"game.exe\" EntryPoint=\"My.App\"><VisualElements Logo=\"Logo.png\"><SplashScreen Image=\"Splash.png\"/></VisualElements><mx:XboxLive TitleId=\"ABCD1234\"/></Application></Applications></Package>";
        let dir = fixture("<Game/>", "game.exe");
        std::fs::write(dir.join(MANIFEST_NAME), xml).unwrap();
        // Later packages have both files: the config decides.
        assert!(resolve_for_add(&dir).is_err());
        std::fs::remove_file(dir.join(CONFIG_NAME)).unwrap();
        let resolved = resolve_for_add(&dir).unwrap();
        assert_eq!((resolved.kind.as_str(), resolved.exe_name.as_str()), ("package", "game.exe"));
        assert_eq!(
            resolved.meta,
            TitleMeta {
                display_name: "My Game".into(),
                title_id: "ABCD1234".into(),
                store_id: String::new(),
                publisher: "Pub".into(),
                description: "Desc".into(),
                version: "1.5.0.0".into(),
            }
        );
        assert!(!has_config(&dir));
        assert_eq!(shell_artwork_names(&dir), ["Splash.png"]);
        // Early packages name a system version.
        std::fs::write(dir.join(MANIFEST_NAME), xml.replace(">era<", ">os-nov-2012<")).unwrap();
        assert_eq!(resolve_for_add(&dir).unwrap().meta.title_id, "ABCD1234");
        // A Windows app's manifest isn't a console package.
        std::fs::write(
            dir.join(MANIFEST_NAME),
            xml.replace("<mx:OSName>era</mx:OSName>", ""),
        )
        .unwrap();
        assert!(resolve_for_add(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_the_title_volume_of_an_unpacked_package() {
        let xml = "<Game><Executable Name=\"game.exe\"/></Game>";
        let dir = fixture("<Game/>", "unused.exe");
        std::fs::remove_file(dir.join(CONFIG_NAME)).unwrap();
        for volume in ["Mount", "Other"] {
            std::fs::create_dir_all(dir.join(volume)).unwrap();
            std::fs::write(dir.join(volume).join("game.exe"), b"MZ").unwrap();
        }
        std::fs::write(dir.join("Mount").join(CONFIG_NAME), xml).unwrap();
        let resolved = resolve_for_add(&dir).unwrap();
        assert_eq!(resolved.dir, canonical_stripped(&dir.join("Mount")).unwrap());
        // With two titles there is no telling which one was meant.
        std::fs::write(dir.join("Other").join(CONFIG_NAME), xml).unwrap();
        assert!(resolve_for_add(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_plain_executable_file() {
        let dir = fixture("<Game/>", "game.exe");
        let exe = dir.join("game.exe");
        let resolved = resolve_for_add(&exe).unwrap();
        assert_eq!(resolved.kind, "exe");
        assert_eq!(resolved.dir, canonical_stripped(&dir).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_config_with_traversal_executable_name() {
        let xml =
            "<Game><ExecutableList><Executable Name=\"..\\evil.exe\"/></ExecutableList></Game>";
        let dir = fixture(xml, "game.exe");
        assert!(resolve_for_add(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_non_executable_file() {
        let dir = fixture("<Game/>", "game.exe");
        let note = dir.join("notes.txt");
        std::fs::write(&note, b"hi").unwrap();
        assert!(resolve_for_add(&note).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_flat_config_like_native() {
        let xml = "<Game><Identity Name=\"x\" Version=\"1.2.3.4\"/><Executable Name=\"game.exe\" OverrideDisplayName=\"My Game\"/><ShellVisuals DefaultDisplayName=\"Fallback\" Description=\"Desc\" PublisherDisplayName=\"Pub\"/><TitleId>ABCD1234</TitleId><StoreId>9XYZ</StoreId></Game>";
        assert_eq!(
            xml_attr(find_tag(xml, "Executable").unwrap(), "Name"),
            Some("game.exe")
        );
        assert_eq!(xml_text(xml, "TitleId"), Some("ABCD1234"));
        assert_eq!(
            xml_attr(find_tag(xml, "Identity").unwrap(), "Version"),
            Some("1.2.3.4")
        );
        assert_eq!(
            xml_attr(
                find_tag(xml, "ShellVisuals").unwrap(),
                "PublisherDisplayName"
            ),
            Some("Pub")
        );
    }

    #[test]
    fn executable_list_container_does_not_shadow_executable() {
        let xml = "<Game><ExecutableList><Executable Name=\"game.exe\"/></ExecutableList></Game>";
        assert_eq!(
            xml_attr(find_tag(xml, "Executable").unwrap(), "Name"),
            Some("game.exe")
        );
    }

    #[test]
    fn shell_artwork_prefers_wide_over_small_logo() {
        let xml = "<Game><ShellVisuals LogoImage=\"Images/Square.png\" WideLogoImage=\"Images/Wide310x150Logo.png\" DefaultDisplayName=\"x\"/></Game>";
        assert_eq!(
            parse_shell_artwork(xml),
            vec![
                "Images/Wide310x150Logo.png".to_string(),
                "Images/Square.png".to_string()
            ]
        );
    }

    #[test]
    fn shell_artwork_prefers_the_splash_screen_over_wide_logo() {
        let xml = r#"<Game><ShellVisuals StoreLogo="images\StoreLogo.png" Square480x480Logo="images\WideLogo.png" SplashScreenImage="images\SplashScreen.png"/></Game>"#;
        assert_eq!(
            parse_shell_artwork(xml),
            ["images\\SplashScreen.png", "images\\WideLogo.png", "images\\StoreLogo.png"]
        );
    }

    #[test]
    fn names_the_publisher_of_a_wrapped_xbox_360_title() {
        let xml = "<Package><Properties><DisplayName>My Game</DisplayName><PublisherDisplayName>TempDisplayPublisher</PublisherDisplayName><Description>TempDescription</Description></Properties><mx:OSName>era</mx:OSName><Application Executable=\"game.exe\"/><Protocol Name=\"ms-360-45410850\"/><mx:XboxFission IsFissionApp=\"true\"/></Package>";
        let dir = fixture("<Game/>", "game.exe");
        std::fs::remove_file(dir.join(CONFIG_NAME)).unwrap();
        for (id, publisher) in [("45410850", "Electronic Arts"), ("00000850", "")] {
            std::fs::write(dir.join(MANIFEST_NAME), xml.replace("45410850", id)).unwrap();
            let meta = resolve_for_add(&dir).unwrap().meta;
            assert_eq!((meta.publisher.as_str(), meta.description.as_str()), (publisher, ""));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_traversal_executable_names() {
        assert!(package_relative("game.exe").is_ok());
        assert!(package_relative("Binaries\\XSX\\game.exe").is_ok());
        assert!(package_relative("sub/game.exe").is_ok());
        assert!(package_relative("..\\evil.exe").is_err());
        assert!(package_relative("sub\\..\\..\\evil.exe").is_err());
        assert!(package_relative(".\\game.exe").is_err());
        assert!(package_relative("\\evil.exe").is_err());
        assert!(package_relative("C:evil.exe").is_err());
        assert!(package_relative("C:\\evil.exe").is_err());
        assert!(package_relative("..").is_err());
        assert!(package_relative("").is_err());
    }

    #[test]
    fn maps_manifest_resource_references() {
        assert_eq!(
            resource_uri("ms-resource:PackageTitle").as_deref(),
            Some("ms-resource:///resources/PackageTitle")
        );
        assert_eq!(
            resource_uri("ms-resource:Strings/Title").as_deref(),
            Some("ms-resource:///Strings/Title")
        );
        assert_eq!(
            resource_uri("ms-resource://Pkg/resources/Title").as_deref(),
            Some("ms-resource://Pkg/resources/Title")
        );
        assert_eq!(resource_uri("Plain Name"), None);
    }

    #[test]
    fn resolves_package_with_executable_in_subfolder() {
        let xml = "<Game><ExecutableList><Executable Name=\"Binaries\\XSX\\game.exe\"/></ExecutableList></Game>";
        let dir = fixture(xml, "unused.exe");
        std::fs::create_dir_all(dir.join("Binaries\\XSX")).unwrap();
        std::fs::write(dir.join("Binaries\\XSX\\game.exe"), b"MZ").unwrap();
        let resolved = resolve_for_add(&dir).unwrap();
        assert_eq!(resolved.exe_name, "Binaries\\XSX\\game.exe");
        assert_eq!(resolved.meta.display_name, "game.exe");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
