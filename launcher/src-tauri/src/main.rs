#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    if tauri::webview_version().is_err() {
        // No web UI is available yet. Never start an installer without consent.
        use rfd::{MessageButtons, MessageDialog, MessageDialogResult};
        let setup = std::env::current_exe()
            .ok()
            .map(|exe| exe.with_file_name("MicrosoftEdgeWebview2Setup.exe"));
        if let Some(path) = setup.filter(|p| p.is_file()) {
            if MessageDialog::new()
                .set_title("SludgeMu")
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
        MessageDialog::new().set_title("SludgeMu")
            .set_description("Install the Evergreen WebView2 Runtime from developer.microsoft.com/microsoft-edge/webview2 and reopen SludgeMu.")
            .show();
        std::process::exit(1);
    }
    launcher_lib::run();
}
