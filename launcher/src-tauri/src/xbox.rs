//! Requests to Xbox Live with the launcher's own sign-in.
use serde_json::Value;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Networking::WinHttp::*;

const MAX_RESPONSE: usize = 64 * 1024 * 1024;
pub const UNEXPECTED: &str = "Xbox sent an unexpected answer.";
const FAILED: &str = "Could not reach Xbox. Check your connection, then refresh.";

struct Handle(*mut c_void);

impl Handle {
    fn new(handle: *mut c_void) -> Result<Self, String> {
        if handle.is_null() { Err(FAILED.into()) } else { Ok(Self(handle)) }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { WinHttpCloseHandle(self.0) };
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// A JSON answer. `body`: posted as JSON; without one this is a GET.
pub fn request(host: &str, path: &str, version: u32, authorization: &str, body: Option<&Value>) -> Result<Value, String> {
    serde_json::from_slice(&fetch(host, path, version, authorization, body)?).map_err(|_| UNEXPECTED.into())
}

/// `authorization`: that header's value, and any further headers after a line end.
pub fn fetch(host: &str, path: &str, version: u32, authorization: &str, body: Option<&Value>) -> Result<Vec<u8>, String> {
    let headers = wide(&format!(
        "Accept-Language: en-US\r\nContent-Type: application/json\r\nx-xbl-contract-version: {version}\r\nAuthorization: {authorization}"
    ));
    let sent = body.map(Value::to_string).unwrap_or_default();
    let mut answer = Vec::new();
    let mut status = 0u32;
    unsafe {
        let session = Handle::new(WinHttpOpen(wide("sludgemu").as_ptr(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, null(), null(), 0))?;
        // WinHTTP defaults can omit TLS 1.3 even when Schannel supports it.
        let protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
        let redirects = WINHTTP_OPTION_REDIRECT_POLICY_NEVER; // the authorization is for this host only
        for (option, value) in [
            (WINHTTP_OPTION_SECURE_PROTOCOLS, protocols),
            (WINHTTP_OPTION_REDIRECT_POLICY, redirects),
            (WINHTTP_OPTION_DECOMPRESSION, WINHTTP_DECOMPRESSION_FLAG_GZIP),
        ] {
            if WinHttpSetOption(session.0, option, (&raw const value).cast(), 4) == 0 {
                return Err(FAILED.into());
            }
        }
        if WinHttpSetTimeouts(session.0, 5000, 5000, 5000, 15000) == 0 {
            return Err(FAILED.into());
        }
        let connection = Handle::new(WinHttpConnect(session.0, wide(host).as_ptr(), 443, 0))?;
        let verb = wide(if body.is_some() { "POST" } else { "GET" });
        let request = Handle::new(WinHttpOpenRequest(connection.0, verb.as_ptr(), wide(path).as_ptr(), null(), null(), null(), WINHTTP_FLAG_SECURE))?;
        let mut size = 4u32;
        if WinHttpSendRequest(request.0, headers.as_ptr(), u32::MAX, sent.as_ptr().cast(), sent.len() as u32, sent.len() as u32, 0) == 0
            || WinHttpReceiveResponse(request.0, null_mut()) == 0
            || WinHttpQueryHeaders(request.0, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, null(), (&raw mut status).cast(), &mut size, null_mut()) == 0
        {
            return Err(FAILED.into());
        }
        loop {
            let mut chunk = [0u8; 16384];
            let mut read = 0u32;
            if WinHttpReadData(request.0, chunk.as_mut_ptr().cast(), chunk.len() as u32, &mut read) == 0
                || answer.len() + read as usize > MAX_RESPONSE
            {
                return Err(FAILED.into());
            }
            if read == 0 {
                break;
            }
            answer.extend_from_slice(&chunk[..read as usize]);
        }
    }
    match status {
        200 => Ok(answer),
        401 | 403 => Err("Xbox did not accept your sign-in. Refresh your profile in Accounts, then try again.".into()),
        429 => Err("Xbox is limiting lookups. Wait a few minutes, then refresh.".into()),
        _ => Err(format!("Xbox could not answer (HTTP {status}).")),
    }
}
