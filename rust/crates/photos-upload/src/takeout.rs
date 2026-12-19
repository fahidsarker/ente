//! JSON sidecars: Google Takeout's per-file metadata (`IMG_1.jpg.json` and
//! its variants) and per-folder album names (`metadata.json`), and the
//! per-file metadata immich-go's `archive` command writes (`IMG_1.jpg.JSON`,
//! recognised by its `software` field).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use chrono::{DateTime, Datelike};
use serde_json::{Map, Value};

use crate::{Location, kind::name_and_extension, owning_folder};

/// File name of the sidecar that names a Takeout album folder.
pub const ALBUM_METADATA_FILE_NAME: &str = "metadata.json";

/// What wrote a per-file sidecar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SidecarSource {
    #[default]
    Takeout,
    ImmichGo,
}

/// Metadata read from a per-file sidecar. Times are epoch microseconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sidecar {
    pub source: SidecarSource,
    pub creation_time: Option<i64>,
    pub modification_time: Option<i64>,
    pub location: Option<Location>,
    pub description: Option<String>,
    /// The file's original name (immich-go), always a plain file name.
    pub title: Option<String>,
    /// The albums the file is in (immich-go), without empty or repeated
    /// titles.
    pub albums: Vec<String>,
    pub favorited: bool,
    /// Archived (immich-go).
    pub archived: bool,
    /// In the trash (immich-go).
    pub trashed: bool,
}

/// Parses a per-file sidecar, or `None` when it isn't a JSON object.
pub fn parse_sidecar(text: &str) -> Option<Sidecar> {
    let object = parse_object(text)?;
    let is_immich_go = object
        .get("software")
        .and_then(Value::as_str)
        .is_some_and(|software| software.contains("immich-go"));
    if is_immich_go {
        return Some(parse_immich_go(&object));
    }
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
        favorited: is_true(field("favorited")),
        ..Sidecar::default()
    })
}

/// immich-go writes Go's `assets.Metadata`, leaving out empty fields.
fn parse_immich_go(object: &Map<String, Value>) -> Sidecar {
    let field = |name: &str| object.get(name);
    let mut albums: Vec<String> = Vec::new();
    for album in field("albums")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let title = album.get("title").and_then(Value::as_str).map(str::trim);
        if let Some(title) = title.filter(|title| !title.is_empty())
            && !albums.iter().any(|known| known == title)
        {
            albums.push(title.to_owned());
        }
    }
    // A zero coordinate is left out.
    let coordinate = |name: &str, limit: f64| match field(name) {
        None => Some(0.0),
        Some(value) => value.as_f64().filter(|value| value.abs() <= limit),
    };
    let location = coordinate("latitude", 90.0)
        .zip(coordinate("longitude", 180.0))
        .filter(|&(latitude, longitude)| latitude != 0.0 || longitude != 0.0)
        .map(|(latitude, longitude)| Location {
            latitude,
            longitude,
        });
    Sidecar {
        source: SidecarSource::ImmichGo,
        creation_time: field("dateTaken").and_then(go_time),
        modification_time: field("fileDate").and_then(go_time),
        location,
        description: field("description").and_then(non_empty_string),
        title: field("fileName")
            .and_then(Value::as_str)
            .filter(|name| is_plain_file_name(name))
            .map(str::to_owned),
        albums,
        favorited: is_true(field("favorited")),
        archived: is_true(field("archived")),
        trashed: is_true(field("trashed")),
    }
}

/// A Go `time.Time` in RFC 3339, as epoch microseconds. Go's zero time (year
/// 1) means missing.
fn go_time(value: &Value) -> Option<i64> {
    let time = DateTime::parse_from_rfc3339(value.as_str()?).ok()?;
    (time.year() > 1).then(|| time.timestamp_micros())
}

fn is_plain_file_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\'])
}

fn is_true(value: Option<&Value>) -> bool {
    value == Some(&Value::Bool(true))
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
    /// Takeout sidecars, by folder and name without `.json`.
    by_key: HashMap<(PathBuf, String), Sidecar>,
    /// immich-go sidecars, by folder and the full name of their media file.
    exact: HashMap<(PathBuf, String), Sidecar>,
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
        let key = (owning_folder(json_path).to_owned(), stem.to_owned());
        match sidecar.source {
            SidecarSource::Takeout => self.by_key.insert(key, sidecar),
            SidecarSource::ImmichGo => self.exact.insert(key, sidecar),
        };
    }

    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty() && self.exact.is_empty()
    }

    /// Whether an immich-go sidecar is in `folder` or below it.
    pub fn has_immich_go_under(&self, folder: &Path) -> bool {
        self.exact
            .keys()
            .any(|(owner, _)| owner.starts_with(folder))
    }

    /// The sidecar for the media file at `media_path`: the immich-go sidecar
    /// with exactly its name, else a Takeout one by Takeout's naming rules:
    /// names clipped to 46 characters, the `.supplemental-metadata` suffix
    /// (itself clipped), `(n)` after the extension or before it, and
    /// `-edited` copies sharing the original's sidecar.
    pub fn find(&self, media_path: &Path) -> Option<&Sidecar> {
        let file_name = media_path.file_name()?.to_str()?;
        let folder = owning_folder(media_path);
        if let Some(found) = self.exact.get(&(folder.to_owned(), file_name.to_owned())) {
            return Some(found);
        }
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
                "caption": "At the beach",
                "favorited": true,
                "archived": true,
                "trashed": true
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
                // Only immich-go's archived and trashed flags are read.
                favorited: true,
                ..Sidecar::default()
            }
        );
    }

    /// As immich-go writes it.
    const IMMICH_GO: &str = r#"{
  "software": "immich-go version:0.27.0,  commit:5a3f0c1, date:2025-06-01T10:00:00Z",
  "fileName": "IMG_1.jpg",
  "latitude": 41.9,
  "longitude": 12.5,
  "fileDate": "1969-12-31T23:59:59Z",
  "dateTaken": "2023-10-01T14:34:56.123+02:00",
  "description": "Forum",
  "albums": [
    {
      "title": "Rome",
      "description": "Trip",
      "latitude": 41.9,
      "longitude": 12.5
    },
    {
      "title": " Best "
    },
    {
      "title": "Rome"
    },
    {
      "title": ""
    }
  ],
  "tags": [
    {
      "value": "holiday"
    }
  ],
  "rating": 4,
  "trashed": true,
  "archived": true,
  "favorited": true,
  "fromPartner": true
}"#;

    #[test]
    fn parses_immich_go_sidecars() {
        assert_eq!(
            parse_sidecar(IMMICH_GO).unwrap(),
            Sidecar {
                source: SidecarSource::ImmichGo,
                creation_time: Some(1_696_163_696_123_000),
                modification_time: Some(-1_000_000),
                location: Some(Location {
                    latitude: 41.9,
                    longitude: 12.5
                }),
                description: Some("Forum".to_owned()),
                title: Some("IMG_1.jpg".to_owned()),
                albums: vec!["Rome".to_owned(), "Best".to_owned()],
                favorited: true,
                archived: true,
                trashed: true,
            }
        );
    }

    #[test]
    fn drops_only_the_unusable_immich_go_fields() {
        let software = r#""software": "immich-go version:dev""#;
        let parse = |fields: &str| parse_sidecar(&format!("{{{software}{fields}}}")).unwrap();
        assert_eq!(
            parse(""),
            Sidecar {
                source: SidecarSource::ImmichGo,
                ..Sidecar::default()
            }
        );
        let sidecar = parse(
            r#", "dateTaken": "yesterday", "fileDate": "0001-01-01T00:00:00Z",
               "latitude": 91, "longitude": 12, "description": "Kept",
               "albums": "Rome", "favorited": "true", "archived": 1"#,
        );
        assert_eq!(
            sidecar,
            Sidecar {
                source: SidecarSource::ImmichGo,
                description: Some("Kept".to_owned()),
                ..Sidecar::default()
            }
        );
        let location = |fields| parse(fields).location;
        assert_eq!(location(r#", "latitude": 0, "longitude": 0"#), None);
        assert_eq!(location(r#", "latitude": 10, "longitude": 181"#), None);
        assert_eq!(location(r#", "latitude": "10", "longitude": 12"#), None);
        assert_eq!(
            location(r#", "latitude": 10"#),
            Some(Location {
                latitude: 10.0,
                longitude: 0.0
            })
        );
        assert_eq!(
            location(r#", "longitude": 12.5"#),
            Some(Location {
                latitude: 0.0,
                longitude: 12.5
            })
        );
        for name in ["a/b.jpg", "a\\b.jpg", "..", ".", ""] {
            let fields = format!(r#", "fileName": {}"#, Value::from(name));
            assert_eq!(parse(&fields).title, None, "{name}");
        }
        // Without its marker, the same JSON is read as Takeout's.
        let takeout =
            parse_sidecar(r#"{"dateTaken": "2023-10-01T14:34:56Z", "software": "Picasa"}"#);
        assert_eq!(takeout, Some(Sidecar::default()));
    }

    #[test]
    fn immich_go_sidecars_match_only_their_own_file() {
        let mut sidecars = Sidecars::new();
        for name in [
            "IMG_1.jpg.JSON",
            "IMG_1(1).jpg.JSON",
            "IMG_2.jpg.JSON",
            "IMG_2-edited.jpg.JSON",
            "IMG_3~1.jpg.JSON",
        ] {
            let sidecar = parse_sidecar(&format!(
                r#"{{"software": "immich-go version:1", "description": "{name}"}}"#
            ))
            .unwrap();
            sidecars.insert(&Path::new("/takeout/Album").join(name), sidecar);
        }
        for (media, json) in [
            ("IMG_1.jpg", Some("IMG_1.jpg.JSON")),
            ("IMG_1(1).jpg", Some("IMG_1(1).jpg.JSON")),
            ("IMG_2-edited.jpg", Some("IMG_2-edited.jpg.JSON")),
            ("IMG_3~1.jpg", Some("IMG_3~1.jpg.JSON")),
            ("IMG_1-edited.jpg", None),
            ("IMG_1(2).jpg", None),
            ("IMG_3.jpg", None),
        ] {
            assert_eq!(found(&sidecars, media).as_deref(), json, "{media}");
        }
        assert!(sidecars.has_immich_go_under(Path::new("/takeout")));
        assert!(!sidecars.has_immich_go_under(Path::new("/other")));
        assert!(!self::sidecars(&["IMG_1.jpg.json"]).has_immich_go_under(Path::new("/")));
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
