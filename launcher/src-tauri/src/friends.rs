//! The published game stats of the player's Xbox friends. Read only, and only when asked for.
use crate::xbox::request;
use serde_json::{json, Value};
use std::collections::BTreeMap;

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
