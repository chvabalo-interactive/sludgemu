#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    // Legacy invocations only. Do not initialize Tauri, change cwd or reinterpret
    // arguments intended for the CLI (including the title's own `--` tail).
    let mut args = std::env::args_os().skip(1).peekable();
    if args.peek().is_some() {
        let status = std::env::current_exe().and_then(|exe| {
            std::process::Command::new(exe.with_file_name("sludgemu-cli.exe"))
                .args(args)
                .status()
        });
        match status {
            Ok(exit) => std::process::exit(exit.code().unwrap_or(1)),
            Err(e) => {
                rfd::MessageDialog::new()
                    .set_title("sludgemu")
                    .set_description(format!("Cannot start sludgemu-cli.exe: {e}"))
                    .set_level(rfd::MessageLevel::Error)
                    .show();
                std::process::exit(1);
            }
        }
    }
    if tauri::webview_version().is_err() {
        // No web UI is available yet. Never start an installer without consent.
        use rfd::{MessageButtons, MessageDialog, MessageDialogResult};
        let setup = std::env::current_exe()
            .ok()
            .map(|exe| exe.with_file_name("MicrosoftEdgeWebview2Setup.exe"));
        if let Some(path) = setup.filter(|p| p.is_file()) {
            if MessageDialog::new()
                .set_title("sludgemu")
                .set_description("The launcher needs Microsoft Edge WebView2. Download and install it from Microsoft now?")
                .set_buttons(MessageButtons::YesNo)
                .show() != MessageDialogResult::Yes
            {
                return;
            }
            if std::process::Command::new(path)
                .args(["/silent", "/install"])
                .status()
                .is_ok_and(|s| s.success())
                && tauri::webview_version().is_ok()
            {
                return launcher_lib::run();
            }
        }
        MessageDialog::new().set_title("sludgemu")
            .set_description("Install the Evergreen WebView2 Runtime from developer.microsoft.com/microsoft-edge/webview2 and reopen sludgemu.")
            .show();
        std::process::exit(1);
    }
    launcher_lib::run();
}
