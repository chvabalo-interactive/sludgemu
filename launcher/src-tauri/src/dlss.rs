#[tauri::command]
pub async fn install_dlss() -> Result<(), String> {
    #[cfg(windows)]
    let result = tauri::async_runtime::spawn_blocking(windows::install)
        .await
        .map_err(|e| format!("DLSS setup did not finish: {e}"))?;
    #[cfg(not(windows))]
    let result = Err("DLSS setup is only available on Windows.".into());
    result
}

#[tauri::command(async)]
pub fn dlss_installed() -> bool {
    #[cfg(windows)]
    {
        windows::installed()
    }
    #[cfg(not(windows))]
    false
}

#[cfg(windows)]
mod windows {
    use base64::{engine::general_purpose::STANDARD, Engine};
    use sha2::{Digest, Sha256};
    use std::ffi::OsString;
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, Read};
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};
    use windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION;
    use windows_sys::Win32::Storage::FileSystem::{
        MoveFileExW, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ,
        MOVEFILE_WRITE_THROUGH,
    };
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;
    use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;

    struct Asset {
        entry: &'static str,
        file: &'static str,
        bytes: u64,
        sha256: &'static str,
    }

    // Production x64 files and their notices from the archive pinned in CMakeLists.txt.
    // Never let a native launch see the interposer until its dependencies are in place.
    #[rustfmt::skip]
    const ASSETS: [Asset; 7] = [
        Asset { entry: "license.txt", file: "NVIDIA-Streamline-LICENSE.txt", bytes: 1591, sha256: "7b6f23e7d6f3ad6292f9308d2b42cdc3d82ae4e9b2abb55f230279d83bedd43d" },
        Asset { entry: "3rd-party-licenses.md", file: "NVIDIA-Streamline-third-party-licenses.md", bytes: 14682, sha256: "cb251639994465f31d2178c16acedf1ff4f9cef1c370a09782ed36d4c86c1dca" },
        Asset { entry: "bin/x64/nvngx_dlss.license.txt", file: "nvngx_dlss.license.txt", bytes: 26727, sha256: "3027f23ca5a46dd9cb8183fbd522983a86f64d7daac5982912bf9f214671f294" },
        Asset { entry: "bin/x64/nvngx_dlss.dll", file: "nvngx_dlss.dll", bytes: 58956912, sha256: "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e" },
        Asset { entry: "bin/x64/sl.common.dll", file: "sl.common.dll", bytes: 843904, sha256: "38eea3b4209afc455636ea372b5933d65fcc13becec6c84d101dcfc4d8648f75" },
        Asset { entry: "bin/x64/sl.dlss.dll", file: "sl.dlss.dll", bytes: 422016, sha256: "18871eea87c90345da97d8109faa81ea7d5840e8d99b51b55b0e46cfa177f84e" },
        Asset { entry: "bin/x64/sl.interposer.dll", file: "sl.interposer.dll", bytes: 652928, sha256: "b1d7395aebd7b9722841d64dcf7433680020b6a8e421f851c16d5ba0c2182edf" },
    ];
    const DEPENDENCIES: std::ops::Range<usize> = 3..ASSETS.len() - 1;
    const DOWNLOAD: &str = "https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip";
    const ARCHIVE_SHA256: &str = "32041e51db0cab709a271b72a352281b690c2abbd669a827809401a5dd23956b";
    const ARCHIVE_BYTES: &str = "276016170";

    fn runtime_dir() -> Result<PathBuf, String> {
        let mut path = crate::launch::sludgemu_exe()?;
        path.pop();
        Ok(path)
    }

    // Keep an open read handle to files we're retaining to prevent their replacement during install.
    fn matching_file(dir: &Path, asset: &Asset) -> Result<Option<File>, String> {
        let path = dir.join(asset.file);
        let io_error = |e| format!("Cannot read {}: {e}", path.display());
        let mut file = match OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io_error(e)),
        };
        let meta = file.metadata().map_err(io_error)?;
        let matches = meta.is_file()
            && meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0
            && meta.len() == asset.bytes
            && sha256_matches(&mut file, asset.sha256).map_err(io_error)?;
        if !matches {
            return Err(format!(
                "{} is not the expected NVIDIA Streamline 2.14.16 file. Setup will not overwrite it; move it out of the emulator folder before retrying.",
                path.display()
            ));
        }
        Ok(Some(file))
    }

    fn sha256_matches(file: &mut File, expected: &str) -> io::Result<bool> {
        let mut hasher = Sha256::new();
        let mut buffer = [0; 64 * 1024];
        loop {
            let n = file.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hasher.update(&buffer[..n]);
        }
        let digest = hasher.finalize();
        let hex = b"0123456789abcdef";
        Ok(expected.len() == digest.len() * 2
            && digest
                .iter()
                .zip(expected.as_bytes().chunks_exact(2))
                .all(|(&byte, pair)| {
                    hex[(byte >> 4) as usize] == pair[0] && hex[(byte & 15) as usize] == pair[1]
                }))
    }

    pub(super) fn installed() -> bool {
        runtime_dir().is_ok_and(|dir| {
            ASSETS
                .iter()
                .rev()
                .all(|asset| matching_file(&dir, asset).is_ok_and(|file| file.is_some()))
        })
    }

    fn setup_lock(dir: &Path) -> Result<File, String> {
        let path = dir.join(".sludgemu-dlss-install.lock");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&path)
            .map_err(|e| {
                if e.raw_os_error() == Some(ERROR_SHARING_VIOLATION as i32) {
                    "DLSS setup is already running for this folder; retry after it finishes.".into()
                } else {
                    format!("Cannot start DLSS setup in {}: {e}. Extract the release to a writable folder and retry.", dir.display())
                }
            })?;
        let metadata = file
            .metadata()
            .map_err(|e| format!("Cannot read the DLSS setup lock: {e}"))?;
        if !metadata.is_file() || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(format!(
                "DLSS setup lock is not a regular file: {}",
                path.display()
            ));
        }
        Ok(file)
    }

    struct Stage(PathBuf);

    impl Stage {
        fn create(dir: &Path) -> Result<Self, String> {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let path = dir.join(format!(".dlss-{}-{stamp:x}", std::process::id()));
            fs::create_dir(&path).map_err(|e| format!("Cannot create a DLSS setup folder: {e}"))?;
            Ok(Self(path))
        }
    }

    impl Drop for Stage {
        fn drop(&mut self) {
            for name in ASSETS.iter().map(|asset| asset.file).chain(["sdk.zip"]) {
                let _ = fs::remove_file(self.0.join(name));
            }
            let _ = fs::remove_dir(&self.0);
        }
    }

    fn download(stage: &Path, missing: &[&Asset]) -> Result<(), String> {
        let mut system = [0; 260];
        let n = unsafe { GetSystemDirectoryW(system.as_mut_ptr(), system.len() as u32) } as usize;
        if n == 0 || n >= system.len() {
            return Err("Cannot locate the Windows system directory for DLSS setup.".into());
        }
        let system = PathBuf::from(OsString::from_wide(&system[..n]));
        // Embed the helper, rather than looking up an executable or a script in the release folder.
        let script = include_str!("../../scripts/install-dlss.ps1");
        let encoded = STANDARD.encode(
            script
                .encode_utf16()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let manifest = missing
            .iter()
            .map(|x| format!("{}|{}|{}", x.entry, x.file, x.bytes))
            .collect::<Vec<_>>()
            .join(";");
        let result = Command::new(system.join(r"WindowsPowerShell\v1.0\powershell.exe"))
            .args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
                &encoded,
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .current_dir(&system)
            .env("SLUDGE_DLSS_STAGE", stage)
            .env("SLUDGE_DLSS_URL", DOWNLOAD)
            .env("SLUDGE_DLSS_ARCHIVE_HASH", ARCHIVE_SHA256)
            .env("SLUDGE_DLSS_ARCHIVE_BYTES", ARCHIVE_BYTES)
            .env("SLUDGE_DLSS_MANIFEST", manifest)
            .output()
            .map_err(|e| format!("Cannot start Windows PowerShell for DLSS setup: {e}"))?;
        if result.status.success() {
            return Ok(());
        }
        let message = String::from_utf8_lossy(&result.stdout);
        if message.trim().is_empty() {
            return Err(format!("Windows PowerShell could not run DLSS setup ({}). Check local PowerShell restrictions and retry.", result.status));
        }
        Err(message.trim().into())
    }

    fn move_new(source: &Path, destination: &Path) -> io::Result<()> {
        let wide = |path: &Path| {
            path.as_os_str()
                .encode_wide()
                .chain([0])
                .collect::<Vec<_>>()
        };
        // Same-volume rename, without MOVEFILE_REPLACE_EXISTING or cross-volume copying.
        let ok = unsafe {
            MoveFileExW(
                wide(source).as_ptr(),
                wide(destination).as_ptr(),
                MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    pub(super) fn install() -> Result<(), String> {
        let dir = runtime_dir()?;
        let _lock = setup_lock(&dir)?;
        let mut existing = Vec::with_capacity(ASSETS.len());
        for asset in &ASSETS {
            existing.push(matching_file(&dir, asset)?);
        }
        if existing.iter().all(Option::is_some) {
            return Ok(());
        }
        if existing.last().is_some_and(Option::is_some)
            && existing[DEPENDENCIES].iter().any(Option::is_none)
        {
            return Err("An existing sl.interposer.dll could start a partial DLSS runtime. Close the emulator, move that interposer out of its folder, and retry setup.".into());
        }

        let missing: Vec<_> = ASSETS
            .iter()
            .zip(&existing)
            .filter_map(|(asset, retained)| retained.is_none().then_some(asset))
            .collect();
        let stage = Stage::create(&dir)?;
        download(&stage.0, &missing)?;
        for &asset in &missing {
            if matching_file(&stage.0, asset)?.is_none() {
                return Err(format!(
                    "The verified SDK did not produce {}. Retry DLSS setup.",
                    asset.file
                ));
            }
        }
        let mut published = Vec::<&Asset>::new();
        for asset in missing {
            let dest = dir.join(asset.file);
            if let Err(e) = move_new(&stage.0.join(asset.file), &dest) {
                // The interposer hasn't been published. Revert only our verified additions;
                // if a move back is blocked, setup can reuse those files on retry.
                for added in published.into_iter().rev() {
                    if matching_file(&dir, added).is_ok_and(|f| f.is_some()) {
                        let _ = move_new(&dir.join(added.file), &stage.0.join(added.file));
                    }
                }
                return Err(format!("Cannot install {}: {e}. Check permissions or move any conflicting file, then retry.", dest.display()));
            }
            published.push(asset);
        }
        Ok(())
    }
}
