//! The published game stats of the player's Xbox friends. Read only, and only when asked for.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Networking::WinHttp::*;

const MAX_RESPONSE: usize = 8 * 1024 * 1024;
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

/// `body`: posted as JSON; without one this is a GET.
fn request(host: &str, path: &str, version: u32, authorization: &str, body: Option<&Value>) -> Result<Value, String> {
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
        for (option, value) in [(WINHTTP_OPTION_SECURE_PROTOCOLS, protocols), (WINHTTP_OPTION_REDIRECT_POLICY, redirects)] {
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
        200 => serde_json::from_slice(&answer).map_err(|_| "Xbox sent an unexpected answer.".into()),
        401 | 403 => Err("Xbox did not accept your sign-in. Refresh your profile in Accounts, then try again.".into()),
        429 => Err("Xbox is limiting lookups. Wait a few minutes, then refresh.".into()),
        _ => Err(format!("Xbox could not answer (HTTP {status}).")),
    }
}

fn number(value: &Value) -> Option<f64> {
    value.as_f64().or_else(|| value.as_str()?.parse().ok()).filter(|n| n.is_finite())
}

/// Names by XUID and the stats answer -> the columns and a row for everyone with a value, most played first.
/// Friends without one haven't played or keep it private; Xbox does not say which.
fn table(names: &BTreeMap<String, String>, own: &str, stats: &Value) -> Value {
    let lists = |of: &Value| -> Vec<Value> {
        of["statlistscollection"].as_array().into_iter().flatten()
            .flat_map(|list| list["stats"].as_array().cloned().unwrap_or_default()).collect()
    };
    let headline: Vec<Value> = stats["groups"].as_array().into_iter().flatten().flat_map(lists).collect();
    let mut columns: BTreeMap<(i64, String), (String, bool)> = BTreeMap::new();
    let key = |stat: &Value| {
        let order = number(&stat["groupproperties"]["Ordinal"]).unwrap_or(f64::MAX) as i64;
        (order, stat["name"].as_str().unwrap_or_default().to_string())
    };
    for stat in &headline {
        let properties = &stat["groupproperties"];
        if let Some(name) = properties["DisplayName"].as_str() {
            columns.insert(key(stat), (name.into(), properties["DisplayFormat"] == "Percentage"));
        }
    }
    let minutes = lists(stats);
    let mut rows: Vec<(f64, Value)> = names.iter().filter_map(|(xuid, name)| {
        let of = |list: &[Value], wanted: &dyn Fn(&Value) -> bool| {
            list.iter().find(|s| s["xuid"] == *xuid && wanted(s)).and_then(|s| number(&s["value"]))
        };
        let played = of(&minutes, &|s| s["name"] == "MinutesPlayed");
        let values: Vec<_> = columns.keys().map(|column| of(&headline, &|s| key(s) == *column)).collect();
        (played.is_some() || values.iter().any(Option::is_some)).then(|| {
            (played.unwrap_or(-1.0), json!({"name": name, "you": xuid == own, "minutes": played, "values": values}))
        })
    }).collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    json!({
        "connected": true,
        "columns": columns.values().map(|(name, percent)| json!({"name": name, "percent": percent})).collect::<Vec<_>>(),
        "players": rows.into_iter().map(|(_, row)| row).collect::<Vec<_>>(),
    })
}

pub fn list(title_id: &str) -> Result<Value, String> {
    let title = u32::from_str_radix(title_id, 16).ok().filter(|id| *id != 0)
        .ok_or("This game has no valid Xbox title ID.")?.to_string();
    let Some((authorization, own)) = crate::account::xbox_authorization() else {
        return Ok(json!({"connected": false, "columns": [], "players": []}));
    };
    let people = request("peoplehub.xboxlive.com", "/users/me/people/social/decoration/detail", 5, &authorization, None)?;
    // Only gamertags leave this function: the answer has real names too.
    let mut names: BTreeMap<String, String> = people["people"].as_array().ok_or("Xbox sent an unexpected answer.")?.iter()
        .filter_map(|p| Some((p["xuid"].as_str()?.into(), p["gamertag"].as_str()?.into()))).collect();
    names.insert(own.clone(), "You".into());
    let stats = request("userstats.xboxlive.com", "/batch", 2, &authorization, Some(&json!({
        "arrangebyfield": "xuid",
        "xuids": names.keys().collect::<Vec<_>>(),
        "groups": [{"name": "Hero", "titleId": title}],
        "stats": [{"name": "MinutesPlayed", "titleId": title}],
    })))?;
    Ok(table(&names, &own, &stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_have_values_and_the_most_played_comes_first() {
        let hero = |xuid: &str, order: &str, name: &str, value: Value| {
            let mut stat = json!({"xuid": xuid, "name": name, "groupproperties":
                {"Ordinal": order, "DisplayName": format!("Stat {order}"), "DisplayFormat": if order == "1" { "Percentage" } else { "Integer" }}});
            if !value.is_null() {
                stat["value"] = value;
            }
            stat
        };
        let stats = json!({
            "groups": [{"name": "Hero", "statlistscollection": [
                {"stats": [hero("1", "10", "B", json!("7")), hero("1", "1", "A", json!("12.5"))]},
                {"stats": [hero("2", "10", "B", Value::Null), hero("2", "1", "A", Value::Null)]},
                {"stats": [hero("3", "10", "B", Value::Null), hero("3", "1", "A", json!(3))]},
            ]}],
            "statlistscollection": [{"stats": [
                {"xuid": "1", "name": "MinutesPlayed", "value": "60"},
                {"xuid": "2", "name": "MinutesPlayed"},
                {"xuid": "3", "name": "MinutesPlayed", "value": "600"},
            ]}],
        });
        let names = [("1", "One"), ("2", "Two"), ("3", "You")].map(|(id, name)| (id.to_string(), name.to_string())).into();
        assert_eq!(table(&names, "3", &stats), json!({
            "connected": true,
            "columns": [{"name": "Stat 1", "percent": true}, {"name": "Stat 10", "percent": false}],
            "players": [
                {"name": "You", "you": true, "minutes": 600.0, "values": [3.0, null]},
                {"name": "One", "you": false, "minutes": 60.0, "values": [12.5, 7.0]},
            ],
        }));
        assert_eq!(table(&names, "3", &json!({}))["players"], json!([]));
    }
}
