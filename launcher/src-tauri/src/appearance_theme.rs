// One global cosmetic preference shared by Tauri and the native overlay. It
// lives outside settings.ini so independent runtime edits cannot overwrite it.
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const DEFAULT: &str = "midnight";
const THEMES: [&str; 10] = [DEFAULT, "xbox-carbon", "molten", "arctic", "crimson",
    "midnight-tinted", "xbox-carbon-tinted", "molten-tinted", "arctic-tinted", "crimson-tinted"];
const FILE_NAME: &str = "appearance-theme";
// Longest valid ID is eighteen bytes; also allow one text-file line ending.
// Match src/gpu/appearance_theme.cpp and do not read arbitrarily large files.
const READ_LIMIT: u64 = 32;
static WRITE_LOCK: Mutex<()> = Mutex::new(());

fn path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .filter(|dir| !dir.is_empty())
        .map(|dir| PathBuf::from(dir).join("sludgemu").join(FILE_NAME))
}

fn read_from(path: &Path) -> &'static str {
    let Ok(file) = File::open(path) else { return DEFAULT };
    let mut bytes = Vec::with_capacity(READ_LIMIT as usize);
    if file.take(READ_LIMIT).read_to_end(&mut bytes).is_err() || bytes.len() == READ_LIMIT as usize {
        return DEFAULT;
    }
    let id = bytes.strip_suffix(b"\r\n").or_else(|| bytes.strip_suffix(b"\n")).unwrap_or(&bytes);
    THEMES.into_iter().find(|theme| theme.as_bytes() == id).unwrap_or(DEFAULT)
}

pub fn load() -> &'static str {
    path().as_deref().map(read_from).unwrap_or(DEFAULT)
}

fn save_to(path: &Path, theme: &str) -> Result<(), String> {
    if !THEMES.contains(&theme) {
        return Err("Unknown appearance theme.".into());
    }
    // atomic_write's temp name is per-process. Serialize same-process writers
    // while leaving readers lock-free (they see either complete version).
    let _guard = WRITE_LOCK.lock().map_err(|_| "Appearance lock is poisoned.".to_string())?;
    super::config::atomic_write(path, theme.as_bytes())
}

pub fn save(theme: &str) -> Result<(), String> {
    let path = path().ok_or_else(|| "Cannot save appearance: LOCALAPPDATA is not set.".to_string())?;
    save_to(&path, theme)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn exact_identifiers_round_trip_and_bad_data_falls_back() {
        let dir = std::env::temp_dir().join(format!("sludgemu-theme-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join(FILE_NAME);
        let settings = dir.join("settings.ini");
        fs::write(&settings, b"opacity=81\r\n").unwrap();
        assert_eq!(read_from(&path), DEFAULT); // missing
        for theme in THEMES {
            save_to(&path, theme).unwrap();
            assert_eq!(fs::read(&path).unwrap(), theme.as_bytes());
            assert_eq!(read_from(&path), theme);
            fs::write(&path, format!("{theme}\r\n")).unwrap();
            assert_eq!(read_from(&path), theme);
        }
        // Reject unrecognized API inputs rather than silently persisting a fallback.
        for invalid in ["", "Arctic", "arctic\n", " arctic", "../settings.ini"] {
            assert!(save_to(&path, invalid).is_err());
            assert_eq!(read_from(&path), "crimson-tinted");
        }
        fs::write(&path, b"xbox-carbon\r\n").unwrap();
        assert_eq!(read_from(&path), "xbox-carbon");
        fs::write(&path, b"molten\n").unwrap();
        assert_eq!(read_from(&path), "molten");
        for bad in [&b"molten\0junk"[..], b"Arctic", b"arctic\n\n", b"arctic\r", &[b'a'; 128], b"\xff", b""] {
            fs::write(&path, bad).unwrap();
            assert_eq!(read_from(&path), DEFAULT);
        }
        assert_eq!(fs::read(&settings).unwrap(), b"opacity=81\r\n");
        fs::remove_dir_all(dir).unwrap();
    }
}
