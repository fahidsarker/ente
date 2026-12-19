//! Google Takeout JSON sidecars: per-file metadata (`IMG_1.jpg.json` and its
//! variants) and per-folder album names (`metadata.json`).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use serde_json::{Map, Value};

use crate::{Location, kind::name_and_extension, owning_folder};

/// File name of the sidecar that names a Takeout album folder.
pub const ALBUM_METADATA_FILE_NAME: &str = "metadata.json";

/// Metadata read from a per-file sidecar. Times are epoch microseconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sidecar {
    pub creation_time: Option<i64>,
    pub modification_time: Option<i64>,
    pub location: Option<Location>,
    pub description: Option<String>,
}

/// Parses a per-file sidecar, or `None` when it isn't a JSON object.
pub fn parse_sidecar(text: &str) -> Option<Sidecar> {
    let object = parse_object(text)?;
    let field = |name: &str| object.get(name);
    Some(Sidecar {
        creation_time: field("photoTakenTime")
            .and_then(timestamp)
            .or_else(|| field("creationTime").and_then(timestamp)),
        modification_time: field("modificationTime").and_then(timestamp),
        location: field("geoData")
            .and_then(location)
            .or_else(|| field("geoDataExif").and_then(location)),
        description: field("description")
            .and_then(non_empty_string)
            .or_else(|| field("caption").and_then(non_empty_string)),
    })
}

/// Parses a folder's `metadata.json` for its album title.
pub fn parse_album_name(text: &str) -> Option<String> {
    parse_object(text)?.get("title").and_then(non_empty_string)
}

fn parse_object(text: &str) -> Option<Map<String, Value>> {
    match serde_json::from_str(text) {
        Ok(Value::Object(object)) => Some(object),
        Ok(_) => None,
        Err(error) => {
            log::warn!("Ignoring an unreadable Takeout sidecar: {error}");
            None
        }
    }
}

/// A Takeout `{ "timestamp": ... }` in epoch seconds, as microseconds. Google
/// writes strings; Ente Desktop 1.7.11 and earlier wrote numbers. Zero means
/// missing.
fn timestamp(value: &Value) -> Option<i64> {
    let seconds = match value.get("timestamp")? {
        Value::String(text) => parse_int(text)?,
        Value::Number(number) => {
            let seconds = number.as_f64()?.floor();
            if !seconds.is_finite() || seconds.abs() >= 1e15 {
                return None;
            }
            seconds as i64
        }
        _ => return None,
    };
    if seconds == 0 {
        return None;
    }
    seconds.checked_mul(1_000_000)
}

/// JavaScript's `parseInt(text, 10)`: leading whitespace, an optional sign,
/// then as many digits as there are.
fn parse_int(text: &str) -> Option<i64> {
    let text = text.trim_start();
    let (negative, digits) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    let value: i64 = digits[..end].parse().ok()?;
    Some(if negative { -value } else { value })
}

/// Takeout writes (0, 0) for a missing location.
fn location(value: &Value) -> Option<Location> {
    let latitude = value.get("latitude")?.as_f64()?;
    let longitude = value.get("longitude")?.as_f64()?;
    (latitude != 0.0 || longitude != 0.0).then_some(Location {
        latitude,
        longitude,
    })
}

fn non_empty_string(value: &Value) -> Option<String> {
    value
        .as_str()
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

/// Per-file sidecars found in an upload, matched to media files in the same
/// folder.
#[derive(Debug, Default)]
pub struct Sidecars {
    by_key: HashMap<(PathBuf, String), Sidecar>,
}

impl Sidecars {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the sidecar read from `json_path`. Paths whose names aren't
    /// UTF-8 or don't end in `.json` (in any case) are ignored.
    pub fn insert(&mut self, json_path: &Path, sidecar: Sidecar) {
        let Some(stem) = json_path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(strip_json_extension)
        else {
            return;
        };
        self.by_key.insert(
            (owning_folder(json_path).to_owned(), stem.to_owned()),
            sidecar,
        );
    }

    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }

    /// The sidecar for the media file at `media_path`, using Takeout's naming
    /// rules: names clipped to 46 characters, the `.supplemental-metadata`
    /// suffix (itself clipped), `(n)` after the extension or before it, and
    /// `-edited` copies sharing the original's sidecar.
    pub fn find(&self, media_path: &Path) -> Option<&Sidecar> {
        let file_name = media_path.file_name()?.to_str()?;
        let folder = owning_folder(media_path);
        let get = |stem: String| self.by_key.get(&(folder.to_owned(), stem));

        const MAX_NAME_LENGTH: usize = 46;
        const SUPPLEMENTAL: &str = ".supplemental-metadata";
        const EDITED: &str = "-edited";

        let (original_name, extension) = name_and_extension(file_name);
        let extension = extension.map_or_else(String::new, |extension| format!(".{extension}"));

        // Takeout moves a trailing "(n)" after any clipped metadata suffix.
        let (mut name, numbered) = split_numbered_suffix(original_name);
        // Edited files reuse the original file's sidecar.
        if let Some(unedited) = name.strip_suffix(EDITED) {
            name = unedited;
        }

        let base = format!("{name}{extension}");
        if let Some(found) = get(format!("{base}{numbered}"))
            .or_else(|| get(format!("{}{numbered}", clip(&base, MAX_NAME_LENGTH))))
        {
            return Some(found);
        }

        // Newer exports append a suffix, sometimes without clipping.
        let supplemental = format!("{name}{extension}{SUPPLEMENTAL}");
        if let Some(found) = get(format!(
            "{}{numbered}",
            clip(&supplemental, MAX_NAME_LENGTH)
        )) {
            return Some(found);
        }
        // Some exports leave "(n)" before the extension.
        let original_supplemental = format!("{original_name}{extension}{SUPPLEMENTAL}");
        if !numbered.is_empty()
            && let Some(found) = get(clip(&original_supplemental, MAX_NAME_LENGTH).to_owned())
        {
            return Some(found);
        }
        // Prefer clipped matches before untruncated sidecars.
        if let Some(found) = get(format!("{supplemental}{numbered}")) {
            return Some(found);
        }
        if numbered.is_empty() {
            None
        } else {
            get(original_supplemental)
        }
    }
}

/// `name` without its `.json` extension, matched in any case as
/// [`classify`](crate::kind::classify) does.
fn strip_json_extension(name: &str) -> Option<&str> {
    let split = name.len().checked_sub(".json".len())?;
    let (stem, extension) = (name.get(..split)?, name.get(split..)?);
    extension.eq_ignore_ascii_case(".json").then_some(stem)
}

/// Splits a trailing `(digits)` off `name`.
fn split_numbered_suffix(name: &str) -> (&str, &str) {
    let Some(inner) = name.strip_suffix(')') else {
        return (name, "");
    };
    let digits = inner.len() - inner.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    let open = inner.len() - digits;
    if digits > 0 && open > 0 && inner.as_bytes()[open - 1] == b'(' {
        name.split_at(open - 1)
    } else {
        (name, "")
    }
}

/// The longest prefix of `s` that fits in `max` UTF-16 code units, matching
/// JavaScript's `slice`.
fn clip(s: &str, max: usize) -> &str {
    let mut units = 0;
    for (index, c) in s.char_indices() {
        units += c.len_utf16();
        if units > max {
            return &s[..index];
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sidecars(json_names: &[&str]) -> Sidecars {
        let mut sidecars = Sidecars::new();
        for name in json_names {
            sidecars.insert(
                &Path::new("/takeout/Album").join(name),
                Sidecar {
                    description: Some((*name).to_owned()),
                    ..Sidecar::default()
                },
            );
        }
        sidecars
    }

    fn found(sidecars: &Sidecars, media: &str) -> Option<String> {
        sidecars
            .find(&Path::new("/takeout/Album").join(media))
            .and_then(|sidecar| sidecar.description.clone())
    }

    #[test]
    fn matches_media_to_sidecars() {
        for (media, json) in [
            ("IMG20210211125718-edited.jpg", "IMG20210211125718.jpg.json"),
            ("IMG20210211174722.jpg", "IMG20210211174722.jpg.json"),
            (
                "21345678901234567890123456789012345678901234567.png",
                "2134567890123456789012345678901234567890123456.json",
            ),
            ("IMG20210211174722(1).jpg", "IMG20210211174722.jpg(1).json"),
            (
                "IMG2021021(4455)74722(1).jpg",
                "IMG2021021(4455)74722.jpg(1).json",
            ),
            (
                "IMG2021021.json74722(1).jpg",
                "IMG2021021.json74722.jpg(1).json",
            ),
            (
                "IMG2021021(1)74722(1).jpg",
                "IMG2021021(1)74722.jpg(1).json",
            ),
            ("IMG_1159.HEIC", "IMG_1159.HEIC.supplemental-metadata.json"),
            (
                "PXL_20241231_151646544.MP.jpg",
                "PXL_20241231_151646544.MP.jpg.supplemental-met.json",
            ),
            (
                "PXL_20241231_151646544.MP.jpg",
                "PXL_20241231_151646544.MP.jpg.supplemental-metadata.json",
            ),
            (
                "PXL_20240827_094331806.PORTRAIT(1).jpg",
                "PXL_20240827_094331806.PORTRAIT.jpg.supplement(1).json",
            ),
            (
                "PXL_20240827_094331806.PORTRAIT(1).jpg",
                "PXL_20240827_094331806.PORTRAIT.jpg.supplemental-metadata(1).json",
            ),
            (
                "PXL_20240827_094331806.PORTRAIT(1).jpg",
                "PXL_20240827_094331806.PORTRAIT(1).jpg.supplemental-metadata.json",
            ),
            (
                "PXL_20240506_142610305.LONG_EXPOSURE-01.COVER.jpg",
                "PXL_20240506_142610305.LONG_EXPOSURE-01.COVER..json",
            ),
            (
                "PXL_20211120_223243932.MOTION-02.ORIGINAL.jpg",
                "PXL_20211120_223243932.MOTION-02.ORIGINAL.jpg..json",
            ),
            (
                "20220322_205147-edited(1).jpg",
                "20220322_205147.jpg.supplemental-metadata(1).json",
            ),
            (
                "skytree (2).jpg",
                "skytree (2).jpg.supplemental-metadata.json",
            ),
        ] {
            assert_eq!(
                found(&sidecars(&[json]), media).as_deref(),
                Some(json),
                "{media} -> {json}"
            );
        }
    }

    #[test]
    fn prefers_clipped_sidecars_over_full_ones() {
        for (media, full, clipped) in [
            (
                "PXL_20241231_151646544.MP.jpg",
                "PXL_20241231_151646544.MP.jpg.supplemental-metadata.json",
                "PXL_20241231_151646544.MP.jpg.supplemental-met.json",
            ),
            (
                "PXL_20240827_094331806.PORTRAIT(1).jpg",
                "PXL_20240827_094331806.PORTRAIT.jpg.supplemental-metadata(1).json",
                "PXL_20240827_094331806.PORTRAIT.jpg.supplement(1).json",
            ),
            (
                "PXL_20240827_094331806.PORTRAIT(1).jpg",
                "PXL_20240827_094331806.PORTRAIT(1).jpg.supplemental-metadata.json",
                "PXL_20240827_094331806.PORTRAIT(1).jpg.supplem.json",
            ),
            (
                "PXL_20240827_094331806.PORTRAIT(1).jpg",
                "PXL_20240827_094331806.PORTRAIT.jpg.supplemental-metadata(1).json",
                "PXL_20240827_094331806.PORTRAIT(1).jpg.supplem.json",
            ),
            (
                "PXL_20240827_094331806.PORTRAIT(1).jpg",
                "PXL_20240827_094331806.PORTRAIT(1).jpg.supplemental-metadata.json",
                "PXL_20240827_094331806.PORTRAIT.jpg.supplement(1).json",
            ),
        ] {
            assert_eq!(
                found(&sidecars(&[full, clipped]), media).as_deref(),
                Some(clipped),
                "{media}"
            );
            assert_eq!(
                found(&sidecars(&[full]), media).as_deref(),
                Some(full),
                "{media}"
            );
        }
    }

    #[test]
    fn records_sidecars_with_any_case_of_json_extension() {
        let mut sidecars = Sidecars::new();
        for name in ["IMG_1.jpg.JSON", "IMG_2.jpg.Json", "IMG_3.JPG.json"] {
            assert_eq!(
                crate::kind::classify(name),
                crate::kind::Classification::Sidecar
            );
            let sidecar = parse_sidecar(&format!(r#"{{"description":"{name}"}}"#)).unwrap();
            sidecars.insert(&Path::new("/takeout/Album").join(name), sidecar);
        }
        sidecars.insert(
            Path::new("/takeout/Album/IMG_4.jpg.txt"),
            Sidecar::default(),
        );
        sidecars.insert(Path::new("/takeout/Album/é.json"), Sidecar::default());
        for (media, json) in [
            ("IMG_1.jpg", "IMG_1.jpg.JSON"),
            ("IMG_2.jpg", "IMG_2.jpg.Json"),
            ("IMG_3.JPG", "IMG_3.JPG.json"),
        ] {
            assert_eq!(found(&sidecars, media).as_deref(), Some(json), "{media}");
        }
        assert!(
            sidecars
                .find(Path::new("/takeout/Album/IMG_3.jpg"))
                .is_none()
        );
        assert!(
            sidecars
                .find(Path::new("/takeout/Album/IMG_4.jpg"))
                .is_none()
        );
        assert!(sidecars.find(Path::new("/takeout/Album/é")).is_some());
        assert_eq!(strip_json_extension("json"), None);
        assert_eq!(strip_json_extension(".json"), Some(""));
    }

    #[test]
    fn matches_only_within_the_same_folder() {
        let mut sidecars = Sidecars::new();
        sidecars.insert(Path::new("/t/A/IMG_1.jpg.json"), Sidecar::default());
        sidecars.insert(
            Path::new("/t/C/metadata/IMG_3.jpg.json"),
            Sidecar::default(),
        );
        assert!(sidecars.find(Path::new("/t/A/IMG_1.jpg")).is_some());
        assert!(sidecars.find(Path::new("/t/B/IMG_1.jpg")).is_none());
        assert!(sidecars.find(Path::new("/t/C/IMG_3.jpg")).is_some());
        assert!(sidecars.find(Path::new("/t/A/IMG_2.jpg")).is_none());
    }

    #[test]
    fn parses_sidecar_fields() {
        let sidecar = parse_sidecar(
            r#"{
                "title": "IMG_1.jpg",
                "description": "",
                "photoTakenTime": { "timestamp": "1600000000", "formatted": "..." },
                "creationTime": { "timestamp": "1700000000" },
                "modificationTime": { "timestamp": 1650000000.7 },
                "geoData": { "latitude": 0.0, "longitude": 0.0 },
                "geoDataExif": { "latitude": 12.5, "longitude": -45.25 },
                "caption": "At the beach"
            }"#,
        )
        .unwrap();
        assert_eq!(
            sidecar,
            Sidecar {
                creation_time: Some(1_600_000_000_000_000),
                modification_time: Some(1_650_000_000_000_000),
                location: Some(Location {
                    latitude: 12.5,
                    longitude: -45.25
                }),
                description: Some("At the beach".to_owned()),
            }
        );
    }

    #[test]
    fn falls_back_and_ignores_missing_values() {
        let sidecar = parse_sidecar(
            r#"{
                "photoTakenTime": { "timestamp": "0" },
                "creationTime": { "timestamp": " 1700000000abc" },
                "modificationTime": { "timestamp": "none" },
                "geoData": { "latitude": 0, "longitude": 0 },
                "geoDataExif": { "latitude": "1", "longitude": 2 }
            }"#,
        )
        .unwrap();
        assert_eq!(
            sidecar,
            Sidecar {
                creation_time: Some(1_700_000_000_000_000),
                ..Sidecar::default()
            }
        );
        assert_eq!(parse_sidecar("[1, 2]"), None);
        assert_eq!(parse_sidecar("null"), None);
        assert_eq!(parse_sidecar("{ not json"), None);
    }

    #[test]
    fn picks_a_non_empty_caption() {
        for (json, expected) in [
            (
                r#"{"description":"description","caption":"caption"}"#,
                Some("description"),
            ),
            (r#"{"description":"description"}"#, Some("description")),
            (r#"{"caption":"caption"}"#, Some("caption")),
            (r#"{"description":"","caption":"caption"}"#, Some("caption")),
            (
                r#"{"description":null,"caption":"caption"}"#,
                Some("caption"),
            ),
            (
                r#"{"description":123,"caption":"caption"}"#,
                Some("caption"),
            ),
            (r#"{"description":"","caption":""}"#, None),
            (r#"{"caption":""}"#, None),
            (r#"{"caption":123}"#, None),
            ("{}", None),
        ] {
            assert_eq!(
                parse_sidecar(json).unwrap().description.as_deref(),
                expected,
                "{json}"
            );
        }
    }

    #[test]
    fn parses_album_names() {
        assert_eq!(
            parse_album_name(r#"{"title":"Trip to Rome","description":""}"#).as_deref(),
            Some("Trip to Rome")
        );
        assert_eq!(parse_album_name(r#"{"title":""}"#), None);
        assert_eq!(parse_album_name(r#"{"title":5}"#), None);
        assert_eq!(parse_album_name("[]"), None);
    }

    #[test]
    fn splits_numbered_suffixes() {
        assert_eq!(split_numbered_suffix("IMG(12)"), ("IMG", "(12)"));
        assert_eq!(split_numbered_suffix("IMG()"), ("IMG()", ""));
        assert_eq!(split_numbered_suffix("IMG(a)"), ("IMG(a)", ""));
        assert_eq!(split_numbered_suffix("12)"), ("12)", ""));
        assert_eq!(split_numbered_suffix("(3)"), ("", "(3)"));
    }
}
