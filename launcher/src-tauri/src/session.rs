use serde::Serialize;
use std::io::{self, ErrorKind, Read};
use std::process::Child;
use std::sync::{Mutex, MutexGuard};
use tauri::{AppHandle, Manager};

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Session {
    pid: u32,
    title_id: String,
    phase: &'static str,
    detail: String,
    exit_code: Option<u32>,
    #[serde(skip_serializing)]
    entry_recorded: bool,
}

#[derive(Default)]
struct Desktop {
    session: Option<Session>,
    // Destroy and process exit are asynchronous and can arrive in either order.
    releasing: bool,
    released: bool,
}

impl Desktop {
    fn restore_ready(&mut self) -> bool {
        if self.released && self.session.as_ref().is_some_and(Session::finished) {
            self.released = false;
            return true;
        }
        false
    }
}

static DESKTOP: Mutex<Desktop> = Mutex::new(Desktop {
    session: None,
    releasing: false,
    released: false,
});

impl Session {
    /// Only the first native title-entry event marks the game as played.
    /// Process spawn, warm-up, cancellation, and startup failure are not play.
    fn advance(&mut self, phase: &'static str) -> Option<&str> {
        self.phase = phase;
        if phase == "running" && !self.entry_recorded {
            self.entry_recorded = true;
            return Some(&self.title_id);
        }
        None
    }

    fn finished(&self) -> bool {
        matches!(self.phase, "exited" | "failed" | "crashed")
    }

    fn finish(&mut self, status: Result<u32, String>, failure: Option<String>) {
        self.exit_code = status.as_ref().ok().copied();
        match status {
            Ok(code) if code == 0xdead || code >= 0x80000000 => {
                self.detail = format!("Runtime stopped during {} (0x{code:08X}).", self.phase);
                self.phase = "crashed";
            }
            // Closing the native warm-up window is a normal cancellation.
            Ok(0) if failure.is_none() && self.phase != "starting" => {
                self.phase = "exited";
            }
            status => {
                self.detail = failure.unwrap_or_else(|| match status {
                    Ok(code) => format!("Unexpected runtime exit during {} (code {code}).", self.phase),
                    Err(message) => message,
                });
                self.phase = "failed";
            }
        }
    }
}

#[tauri::command]
pub fn get_session() -> Option<Session> {
    DESKTOP.lock().unwrap().session.clone()
}

#[tauri::command]
pub fn dismiss_session(pid: u32) {
    let mut desktop = DESKTOP.lock().unwrap();
    if desktop
        .session
        .as_ref()
        .is_some_and(|s| s.pid == pid && s.finished())
    {
        desktop.session = None;
    }
}

/// No game runs, and none can start until the guard is dropped.
pub fn idle() -> Result<MutexGuard<'static, ()>, String> {
    // Serialize the check and what follows without holding the UI's state lock over I/O.
    static START: Mutex<()> = Mutex::new(());
    let guard = START
        .try_lock()
        .map_err(|_| "A game is starting, or saves are being copied.".to_string())?;
    let desktop = DESKTOP.lock().unwrap();
    if desktop.releasing || desktop.released || desktop.session.as_ref().is_some_and(|s| !s.finished()) {
        return Err("A game is already starting or running.".into());
    }
    Ok(guard)
}

pub fn launch(
    app: AppHandle,
    id: String,
    start: impl FnOnce() -> Result<Child, String>,
) -> Result<u32, String> {
    let _guard = idle()?;
    let child = start()?;
    let pid = child.id();
    DESKTOP.lock().unwrap().session = Some(Session {
        pid,
        title_id: id,
        phase: "starting",
        detail: String::new(),
        exit_code: None,
        entry_recorded: false,
    });
    tauri::async_runtime::spawn_blocking(move || monitor(app, child));
    Ok(pid)
}

fn event(input: &mut impl Read) -> io::Result<Option<(&'static str, String)>> {
    let mut header = [0; 4];
    match input.read_exact(&mut header[..1]) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    input.read_exact(&mut header[1..])?;
    let phase = match u16::from_le_bytes([header[0], header[1]]) {
        1 => "resolving",
        2 => "initializing",
        3 => "loading",
        4 => "warming",
        5 => "graphics",
        6 => "running",
        7 => "failed",
        _ => return Err(io::Error::other("Unknown runtime event")),
    };
    let len = u16::from_le_bytes([header[2], header[3]]) as usize;
    if len > 1024 || (phase != "failed" && len != 0) {
        return Err(io::Error::other("Invalid runtime event length"));
    }
    let mut detail = String::new();
    if len != 0 {
        let mut bytes = [0; 2048];
        let bytes = &mut bytes[..len * 2];
        input.read_exact(bytes)?;
        detail.extend(char::decode_utf16(bytes.chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]])))
            .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)));
    }
    Ok(Some((phase, detail)))
}

fn monitor(app: AppHandle, mut child: Child) {
    let mut input = child.stdout.take().unwrap();
    let failure = loop {
        match event(&mut input) {
            Ok(Some(("failed", message))) => break Some(message),
            Ok(Some((phase, _))) => {
                let entered = DESKTOP.lock().unwrap().session.as_mut().unwrap()
                    .advance(phase).map(str::to_owned);
                if let Some(id) = entered {
                    // One small config write at title entry, before destroying
                    // the WebView; a history failure must not stop gameplay.
                    if let Err(e) = crate::config::record_title_entry(&app, &id) {
                        eprintln!("Cannot record recent game: {e}");
                    }
                    if let Some(window) = app.get_webview_window("main") {
                        DESKTOP.lock().unwrap().releasing = true;
                        if window.destroy().is_err() {
                            DESKTOP.lock().unwrap().releasing = false;
                        }
                    }
                }
            }
            Ok(None) => break None,
            Err(e) => break Some(format!("Cannot read runtime status: {e}")),
        }
    };
    drop(input);
    // The process handle, not a log string, pipe EOF or stale dump file, is authoritative.
    let status = child.wait().map_err(|e| e.to_string()).and_then(|s| {
        s.code()
            .map(|c| c as u32)
            .ok_or_else(|| "No runtime exit status".to_string())
    });
    let mut desktop = DESKTOP.lock().unwrap();
    desktop.session.as_mut().unwrap().finish(status, failure);
    let restore = desktop.restore_ready();
    drop(desktop);
    if restore {
        restore_window(app);
    }
}

fn restore_window(app: AppHandle) {
    tauri::async_runtime::spawn_blocking(move || {
        if let Err(e) = tauri::WebviewWindowBuilder::from_config(&app, &app.config().app.windows[0])
            .and_then(|builder| builder.build())
        {
            rfd::MessageDialog::new()
                .set_title("sludgemu")
                .set_description(format!("Cannot reopen the library: {e}"))
                .set_level(rfd::MessageLevel::Error)
                .show();
            app.exit(1);
        }
    });
}

pub fn run_event(app: &AppHandle, event: tauri::RunEvent) {
    if let tauri::RunEvent::ExitRequested {
        api, code: None, ..
    } = event
    {
        let mut desktop = DESKTOP.lock().unwrap();
        if desktop.releasing {
            api.prevent_exit();
            desktop.releasing = false;
            desktop.released = true;
            if desktop.restore_ready() {
                drop(desktop);
                restore_window(app.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn running() -> Session {
        Session {
            pid: 7,
            title_id: "title".into(),
            phase: "running",
            detail: String::new(),
            exit_code: None,
            entry_recorded: false,
        }
    }

    #[test]
    fn only_first_native_running_event_counts_as_recently_played() {
        let mut s = running();
        for phase in ["starting", "resolving", "initializing", "loading", "warming", "graphics"] {
            assert_eq!(s.advance(phase), None);
        }
        s.finish(Ok(1), Some("Could not load title".into()));
        assert!(!s.entry_recorded);
        let mut s = running();
        assert_eq!(s.advance("warming"), None);
        assert_eq!(s.advance("running"), Some("title"));
        assert_eq!(s.advance("running"), None);
        s.finish(Ok(0xc0000005), None);
        assert!(s.entry_recorded); // reached title, then crashed
    }

    #[test]
    fn fast_exit_and_late_exit_each_restore_exactly_once() {
        for exit_first in [true, false] {
            let mut d = Desktop {
                session: Some(running()),
                ..Default::default()
            };
            for finish in [exit_first, !exit_first] {
                if finish {
                    d.session.as_mut().unwrap().finish(Ok(0), None);
                } else {
                    d.released = true;
                }
                assert_eq!(d.restore_ready(), finish != exit_first);
            }
            assert!(!d.restore_ready());
            assert_eq!(d.session.unwrap().phase, "exited");
        }
    }

    #[test]
    fn startup_failure_and_process_crash_remain_distinct() {
        let mut s = running();
        s.phase = "loading";
        s.finish(Ok(1), Some("Missing image".into()));
        assert_eq!((s.phase, s.detail.as_str()), ("failed", "Missing image"));
        for code in [0xdead, 0xc0000005] {
            let mut s = running();
            s.finish(Ok(code), Some("Truncated runtime status".into()));
            assert_eq!(s.phase, "crashed");
            assert!(s.detail.contains(&format!("0x{code:08X}")));
            assert_eq!(s.exit_code, Some(code));
        }
    }

    #[test]
    fn event_stream_preserves_unicode_and_rejects_bad_frames() {
        let mut stream = vec![4, 0, 0, 0, 7, 0, 2, 0];
        stream.extend("遊戲".encode_utf16().flat_map(u16::to_le_bytes));
        let mut input = stream.as_slice();
        assert_eq!(event(&mut input).unwrap().unwrap().0, "warming");
        assert_eq!(event(&mut input).unwrap(), Some(("failed", "遊戲".into())));
        assert_eq!(event(&mut input).unwrap(), None);
        for invalid in [
            &[7][..],
            &[7, 0, 1, 0],
            &[7, 0, 0, 9],
            &[9, 0, 0, 0],
            &[6, 0, 1, 0],
        ] {
            assert!(event(&mut &invalid[..]).is_err());
        }
    }
}
