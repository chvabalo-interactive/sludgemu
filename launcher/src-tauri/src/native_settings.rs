use std::io::{ErrorKind, Read, Write};
use std::path::Path;

use super::{atomic_write, Profile, NOTIFICATION_POSITIONS, OUTPUT_HEIGHTS, UPSCALE_MODES};

// Keep the parsing rules aligned with src/gpu/user_settings.cpp.
const NATIVE_LIMIT: usize = 4096;

struct Field {
    key: &'static str,
    valid: &'static [u32],
    fallback: Option<u32>,
    read: fn(&Profile) -> Option<u32>,
    apply: fn(&mut Profile, Option<u32>),
}

macro_rules! boolean {
    ($field:ident) => {
        Field {
            key: stringify!($field),
            valid: &[0, 1],
            fallback: Some(0),
            read: |p| Some(u32::from(p.$field)),
            apply: |p, n| p.$field = n == Some(1),
        }
    };
}

macro_rules! optional_number {
    ($field:ident, $valid:expr) => {
        Field {
            key: stringify!($field),
            valid: $valid,
            fallback: None,
            read: |p| p.$field,
            apply: |p, n| p.$field = n,
        }
    };
}

macro_rules! optional_boolean {
    ($field:ident) => {
        Field {
            key: stringify!($field),
            valid: &[0, 1],
            fallback: None,
            read: |p| p.$field.map(u32::from),
            apply: |p, n| p.$field = n.map(|v| v != 0),
        }
    };
}

const DLSS_KEY: &str = "dlss";
const FIELDS: [Field; 13] = [
    Field {
        key: DLSS_KEY,
        valid: &[0, 1],
        fallback: None,
        read: |p| match p.upscaler.as_str() {
            "dlss" => Some(1),
            "fsr" => Some(0),
            _ => None,
        },
        apply: |p, n| {
            let choice = match n {
                Some(1) => "dlss",
                Some(0) => "fsr",
                _ => "auto",
            };
            if p.upscaler != choice {
                p.upscaler = choice.to_string();
            }
        },
    },
    boolean!(gpu_debug),
    boolean!(gpu_dred),
    boolean!(gpu_serialize),
    boolean!(frame_stats),
    boolean!(no_warm_pipelines),
    optional_boolean!(fullscreen),
    optional_boolean!(vsync),
    optional_number!(output_height, OUTPUT_HEIGHTS),
    optional_number!(dlss_mode, UPSCALE_MODES),
    optional_number!(fsr_mode, UPSCALE_MODES),
    optional_number!(achievement_toast_position, NOTIFICATION_POSITIONS),
    optional_number!(shader_notice_position, NOTIFICATION_POSITIONS),
];

pub(super) struct SettingsIni {
    bytes: Vec<u8>,
    values: [Option<u32>; FIELDS.len()],
    // None leaves the record alone; Some(None) removes it (inherit).
    edits: [Option<Option<u32>>; FIELDS.len()],
}

fn records(mut text: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        if text.is_empty() {
            return None;
        }
        let end = text
            .iter()
            .position(|&b| b == b'\r' || b == b'\n')
            .unwrap_or(text.len());
        let mut next = end;
        if let Some(&sep) = text.get(end) {
            next += 1;
            if sep == b'\r' && text.get(next) == Some(&b'\n') {
                next += 1;
            }
        }
        let record = (&text[..end], &text[end..next]);
        text = &text[next..];
        Some(record)
    })
}

fn field_value(line: &[u8]) -> Option<(usize, &[u8])> {
    let equals = line.iter().position(|&b| b == b'=')?;
    let i = FIELDS
        .iter()
        .position(|field| field.key.as_bytes() == &line[..equals])?;
    Some((i, &line[equals + 1..]))
}

impl SettingsIni {
    pub(super) fn load(path: &Path) -> Result<Self, String> {
        let mut bytes = Vec::new();
        match std::fs::File::open(path) {
            Ok(file) => {
                file.take(NATIVE_LIMIT as u64)
                    .read_to_end(&mut bytes)
                    .map_err(|e| format!("Cannot read {}: {}", path.display(), e))?;
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(format!("Cannot open {}: {}", path.display(), e)),
        }
        Ok(Self::parse(bytes))
    }

    fn parse(bytes: Vec<u8>) -> Self {
        let mut values = [None; FIELDS.len()];
        if bytes.len() < NATIVE_LIMIT {
            let text = bytes.split(|&b| b == 0).next().unwrap_or_default();
            for (record, _) in records(text) {
                let Some((i, value)) = field_value(record) else {
                    continue;
                };
                if value.is_empty() || value.len() > 4 || !value.iter().all(u8::is_ascii_digit) {
                    continue;
                }
                let number = value
                    .iter()
                    .fold(0, |n, &b| n * 10 + u32::from(b - b'0'));
                if FIELDS[i].valid.contains(&number) {
                    values[i] = Some(number);
                }
            }
        }
        Self {
            bytes,
            values,
            edits: [None; FIELDS.len()],
        }
    }

    pub(super) fn migrate(&mut self, legacy: &Profile) {
        for (i, field) in FIELDS.iter().enumerate() {
            if self.values[i].is_none() {
                let value = (field.read)(legacy);
                if value != field.fallback && value.is_some_and(|n| field.valid.contains(&n)) {
                    self.edits[i] = Some(value);
                }
            }
        }
    }

    fn value(&self, i: usize) -> Option<u32> {
        self.edits[i].unwrap_or(self.values[i]).or(FIELDS[i].fallback)
    }

    pub(super) fn apply(&self, profile: &mut Profile) {
        for (i, field) in FIELDS.iter().enumerate() {
            (field.apply)(profile, self.value(i));
        }
    }

    pub(super) fn update(&mut self, profile: &Profile) {
        for (i, field) in FIELDS.iter().enumerate() {
            let value = (field.read)(profile);
            // Auto means do not change the stored preference, even if it is FSR.
            if field.key == DLSS_KEY && value.is_none() {
                continue;
            }
            if value != self.value(i) {
                self.edits[i] = Some(value);
            }
        }
    }

    fn render(&self) -> Vec<u8> {
        let mut remaining = self.edits;
        let mut out = Vec::with_capacity(self.bytes.len());
        let mut separator = &b"\n"[..];
        for (record, end) in records(&self.bytes) {
            if !end.is_empty() {
                separator = end;
            }
            if let Some((i, _)) = field_value(record) {
                if self.edits[i].is_some() {
                    if let Some(Some(value)) = remaining[i].take() {
                        write!(&mut out, "{}={}", FIELDS[i].key, value).unwrap();
                        out.extend_from_slice(end);
                    }
                    continue;
                }
            }
            out.extend_from_slice(record);
            out.extend_from_slice(end);
        }
        for (field, edit) in FIELDS.iter().zip(remaining) {
            if let Some(Some(value)) = edit {
                if !out.is_empty() && !out.ends_with(b"\n") && !out.ends_with(b"\r") {
                    out.extend_from_slice(separator);
                }
                write!(&mut out, "{}={}", field.key, value).unwrap();
                out.extend_from_slice(separator);
            }
        }
        out
    }

    pub(super) fn save(&self, path: &Path) -> Result<(), String> {
        if self.edits.iter().all(Option::is_none) {
            return Ok(());
        }
        if self.bytes.len() >= NATIVE_LIMIT || self.bytes.contains(&0) {
            return Err(format!(
                "Cannot edit malformed native settings {}.",
                path.display(),
            ));
        }
        let out = self.render();
        if out.len() >= NATIVE_LIMIT {
            return Err(format!(
                "Native settings {} would exceed the runtime size limit.",
                path.display(),
            ));
        }
        atomic_write(path, &out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toast_position_uses_shared_ini_and_reset_preserves_title_hint() {
        let original = b"hud_x=0.25\r\n# keep this comment\r\n";
        let mut initial = SettingsIni::parse(original.to_vec());
        let mut profile = Profile::default();
        initial.apply(&mut profile);
        assert_eq!(profile.achievement_toast_position, None);
        initial.update(&profile);
        assert_eq!(initial.render(), original);
        for position in 0..=5 {
            let mut ini = SettingsIni::parse(original.to_vec());
            profile.achievement_toast_position = Some(position);
            ini.update(&profile);
            let bytes = ini.render();
            let mut expected = original.to_vec();
            expected.extend_from_slice(format!("achievement_toast_position={position}\r\n").as_bytes());
            assert_eq!(bytes, expected);
            let mut reloaded = SettingsIni::parse(bytes);
            let mut actual = Profile::default();
            reloaded.apply(&mut actual);
            assert_eq!(actual.achievement_toast_position, Some(position));
            actual.achievement_toast_position = None;
            reloaded.update(&actual);
            assert_eq!(reloaded.render(), original);
        }
        let bad = SettingsIni::parse(b"achievement_toast_position=42\n".to_vec());
        bad.apply(&mut profile);
        assert_eq!(profile.achievement_toast_position, None);
    }

    #[test]
    fn shader_notice_position_round_trips_without_changing_other_notifications() {
        let original = b"hud_x=0.25\r\nachievement_toast_position=2\r\n";
        let mut ini = SettingsIni::parse(original.to_vec());
        let mut profile = Profile::default();
        ini.apply(&mut profile);
        assert_eq!(profile.shader_notice_position, None);
        ini.update(&profile);
        assert_eq!(ini.render(), original);

        for position in 0..=5 {
            profile.shader_notice_position = Some(position);
            ini.update(&profile);
            let mut expected = original.to_vec();
            expected.extend_from_slice(format!("shader_notice_position={position}\r\n").as_bytes());
            assert_eq!(ini.render(), expected);
            ini = SettingsIni::parse(expected);
            ini.apply(&mut profile);
            assert_eq!(profile.shader_notice_position, Some(position));
            assert_eq!(profile.achievement_toast_position, Some(2));
        }
        let bad = SettingsIni::parse(b"shader_notice_position=42\n".to_vec());
        bad.apply(&mut profile);
        assert_eq!(profile.shader_notice_position, None);
    }

    #[test]
    fn edits_only_owned_fields_and_preserves_binary_comments_and_hud() {
        let mut ini = SettingsIni::parse(
            b"# HUD \xff\r\nopacity=83\r\nhud_x=217\r\nhud_frame_details=1\r\nhud_memory_details=0\r\nhud_storage_details=1\r\nvsync=1\r\nvsync=garbage\r\nvsync=0\r\nfullscreen=1\r\nscale=120".to_vec(),
        );
        let mut p = Profile::default();
        ini.apply(&mut p);
        assert_eq!(p.vsync, Some(false));
        p.vsync = Some(true);
        p.fullscreen = None;
        p.output_height = Some(0);
        ini.update(&p);
        assert_eq!(
            ini.render().as_slice(),
            b"# HUD \xff\r\nopacity=83\r\nhud_x=217\r\nhud_frame_details=1\r\nhud_memory_details=0\r\nhud_storage_details=1\r\nvsync=1\r\nscale=120\r\noutput_height=0\r\n",
        );
    }

    #[test]
    fn migration_fills_missing_shared_values_without_overriding_native_choices() {
        let mut ini = SettingsIni::parse(b"dlss=0\rgpu_debug=0\routput_height=999\r".to_vec());
        let mut profile = Profile {
            upscaler: "dlss".into(),
            gpu_debug: true,
            gpu_serialize: true,
            output_height: Some(900),
            ..Profile::default()
        };
        ini.migrate(&profile);
        ini.apply(&mut profile);
        assert_eq!(profile.upscaler, "fsr");
        assert!(!profile.gpu_debug);
        assert!(profile.gpu_serialize);
        assert_eq!(profile.output_height, Some(900));
        assert_eq!(
            ini.render().as_slice(),
            b"dlss=0\rgpu_debug=0\routput_height=900\rgpu_serialize=1\r",
        );
    }

    #[test]
    fn global_auto_leaves_the_saved_provider_but_explicit_choices_replace_it() {
        let mut ini = SettingsIni::parse(b"dlss=0\n".to_vec());
        let mut profile = Profile::default();
        ini.update(&profile);
        assert_eq!(ini.render().as_slice(), b"dlss=0\n");
        profile.upscaler = "dlss".into();
        ini.update(&profile);
        assert_eq!(ini.render().as_slice(), b"dlss=1\n");
        profile.upscaler = "fsr".into();
        ini.update(&profile);
        assert_eq!(ini.render().as_slice(), b"dlss=0\n");
    }
}
