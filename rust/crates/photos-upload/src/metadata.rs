//! A file's content hash and the metadata uploaded with it, assembled the way
//! Ente Desktop's `extractImageOrVideoMetadata` does.

use std::{
    fs::File,
    io::{self, Read},
    path::Path,
};

use chrono::{DateTime, NaiveDateTime, TimeZone, Utc};
use ente_core::{b64, crypto::hash::HashState};
use ente_exif::{Limits, Mode, TextEncoding};
use ente_photos::files::Kind;
use serde::{Serialize, Serializer};

use crate::{Location, date, takeout::Sidecar};

/// How much of a file is hashed at a time.
const HASH_CHUNK_SIZE: usize = 4 * 1024 * 1024;

/// The length of the BLAKE2b digest Ente uses for file hashes.
pub(crate) const HASH_BYTES: usize = 64;

/// A date written as never set by some cameras.
const UNSET_DATE_TIME: &str = "4501-01-01T00:00:00";

/// The content hash of a file: BLAKE2b-512 of its bytes, base64 encoded.
pub fn hash_file(path: &Path) -> io::Result<String> {
    hash_reader(File::open(path)?)
}

/// The content hash of everything `reader` yields. See [`hash_file`].
pub fn hash_reader(mut reader: impl Read) -> io::Result<String> {
    let mut state = HashState::new(Some(HASH_BYTES), None).map_err(io::Error::other)?;
    let mut chunk = vec![0; HASH_CHUNK_SIZE];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => state.update(&chunk[..read]),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(b64::encode(&state.finalize()))
}

/// The content hash of a Live Photo, from its halves'.
pub fn live_photo_hash(image_hash: &str, video_hash: &str) -> String {
    format!("{image_hash}:{video_hash}")
}

/// What a file is on Ente. Serialized as the `fileType` number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileType {
    Image,
    Video,
    LivePhoto,
}

impl FileType {
    pub fn code(self) -> u8 {
        match self {
            Self::Image => 0,
            Self::Video => 1,
            Self::LivePhoto => 2,
        }
    }

    /// The kind files of this type have once they're on Ente.
    pub fn kind(self) -> Kind {
        match self {
            Self::Image => Kind::Image,
            Self::Video => Kind::Video,
            Self::LivePhoto => Kind::LivePhoto,
        }
    }
}

impl Serialize for FileType {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.code())
    }
}

/// A capture date as the file records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureDate {
    /// Wall-clock time where it was taken, `YYYY-MM-DDTHH:MM:SS.sss`.
    pub date_time: String,
    /// The UTC offset written with it, such as `+05:30`.
    pub offset: Option<String>,
    /// The instant in epoch microseconds. Without an offset the wall-clock
    /// time is read in the local time zone.
    pub timestamp: i64,
}

impl CaptureDate {
    /// Parses an ISO 8601 (or EXIF style) date. A date without an offset is
    /// read in `zone`. `None` for unparseable, zero and never-set dates.
    pub fn parse<Tz: TimeZone>(text: &str, zone: &Tz) -> Option<Self> {
        let parsed = ente_exif::DateTime::parse(text)?;
        let offset = parsed.offset_minutes.map(format_offset);
        Self::new(parsed, offset, parsed.unix_micros(), zone)
    }

    /// `instant` is the date's epoch microseconds where the file says which
    /// instant it is; without it the wall clock `parsed` is read in `zone`.
    fn new<Tz: TimeZone>(
        parsed: ente_exif::DateTime,
        offset: Option<String>,
        instant: Option<i64>,
        zone: &Tz,
    ) -> Option<Self> {
        let date_time = format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}",
            parsed.year,
            parsed.month,
            parsed.day,
            parsed.hour,
            parsed.minute,
            parsed.second,
            parsed.nanosecond / 1_000_000
        );
        let micros = match instant {
            Some(instant) => instant,
            None => {
                let local =
                    NaiveDateTime::parse_from_str(&date_time, "%Y-%m-%dT%H:%M:%S%.3f").ok()?;
                date::local_time(zone, local)?.timestamp_micros()
            }
        };
        // Times are kept to the millisecond, as JavaScript does.
        let timestamp = micros - micros.rem_euclid(1000);
        (timestamp != 0 && !date_time.starts_with(UNSET_DATE_TIME)).then_some(Self {
            date_time,
            offset,
            timestamp,
        })
    }
}

fn format_offset(minutes: i16) -> String {
    let sign = if minutes < 0 { '-' } else { '+' };
    let minutes = minutes.unsigned_abs();
    format!("{sign}{:02}:{:02}", minutes / 60, minutes % 60)
}

/// Metadata embedded in a photo (EXIF, XMP, IPTC) or a video container.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Embedded {
    pub creation_date: Option<CaptureDate>,
    /// A creation time without a wall-clock date (video `creation_time`).
    pub creation_time: Option<i64>,
    pub location: Option<Location>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub description: Option<String>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
}

/// Reads a photo's embedded metadata, reading dates without an offset in
/// `zone`. `None` (logged) when the file can't be read or parsed.
pub fn read_image_metadata<Tz: TimeZone>(path: &Path, zone: &Tz) -> Option<Embedded> {
    let read = File::open(path)
        .map_err(ente_exif::Error::from)
        .and_then(|mut file| ente_exif::read(&mut file, Mode::Summary, Limits::default()));
    match read {
        Ok(metadata) => Some(embedded_from_exif(&metadata, zone)),
        Err(error) => {
            log::info!("No embedded metadata read from {}: {error}", path.display());
            None
        }
    }
}

fn embedded_from_exif<Tz: TimeZone>(metadata: &ente_exif::Metadata, zone: &Tz) -> Embedded {
    let mut creation_date = None;
    metadata.capture_date_time_with(|capture| {
        // The instant is known for dates with an offset, and for dates without
        // a time, which are midnight UTC as in JavaScript.
        creation_date = ente_exif::DateTime::parse(&capture.date_time).and_then(|parsed| {
            CaptureDate::new(
                parsed,
                capture.offset_time.clone(),
                capture.timestamp_micros,
                zone,
            )
        });
        creation_date.is_some()
    });
    let dimensions = metadata.display_dimensions();
    let text = |value: Option<&str>| {
        value
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };
    Embedded {
        creation_date,
        creation_time: None,
        location: metadata
            .exif_location()
            .filter(|location| location.latitude != 0.0 || location.longitude != 0.0)
            .or_else(|| metadata.xmp_location())
            .map(|location| Location {
                latitude: location.latitude,
                longitude: location.longitude,
            }),
        width: dimensions.map(|d| d.width),
        height: dimensions.map(|d| d.height),
        description: text(metadata.xmp_description(None))
            .or_else(|| text(metadata.iptc_caption(TextEncoding::Utf8).as_deref()))
            .or_else(|| text(metadata.exif_description())),
        camera_make: text(metadata.camera_make()),
        camera_model: text(metadata.camera_model()),
    }
}

/// The metadata document uploaded (encrypted) with every file.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileMetadata {
    pub file_type: FileType,
    pub title: String,
    pub creation_time: i64,
    pub modification_time: i64,
    pub hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latitude: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub longitude: Option<f64>,
    /// Whole seconds, rounded up.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<u64>,
    /// Set when the thumbnail is the black placeholder.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub has_static_thumbnail: bool,
}

/// The public magic metadata uploaded with a file. Empty fields are left out.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PublicMagicMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub date_time: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset_time: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caption: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_make: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_model: Option<String>,
}

/// Everything known about a photo or video that goes into its metadata.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    /// [`FileType::Image`] or [`FileType::Video`]. A Live Photo is assembled
    /// from its image, then [`Assembled::into_live_photo`].
    pub file_type: FileType,
    /// The file name.
    pub title: &'a str,
    /// The content hash from [`hash_file`].
    pub hash: &'a str,
    /// The file's modification time in epoch microseconds.
    pub modified: i64,
    /// The file's birth time in epoch microseconds, where the file system
    /// records one.
    pub born: Option<i64>,
    pub sidecar: Option<&'a Sidecar>,
    pub embedded: Option<&'a Embedded>,
    /// A video's duration in seconds.
    pub duration: Option<f64>,
}

/// A file's metadata and public magic metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct Assembled {
    pub metadata: FileMetadata,
    pub public: PublicMagicMetadata,
}

/// Assembles a file's metadata with Ente Desktop's precedence:
///
/// - creation time: the Takeout sidecar, then the embedded capture date, then
///   the date in the file name (read in `zone`, ignored when after `now`),
///   then the earlier of the file's birth and modification times;
/// - modification time: the sidecar, then the file's;
/// - location and caption: the sidecar, then embedded metadata;
/// - the capture date's wall-clock time and offset, dimensions and camera go
///   into the public magic metadata.
pub fn assemble<Tz: TimeZone>(source: Source<'_>, zone: &Tz, now: DateTime<Utc>) -> Assembled {
    let sidecar = source.sidecar;
    let embedded = source.embedded;
    let mut public = PublicMagicMetadata::default();

    let modification_time = sidecar
        .and_then(|sidecar| sidecar.modification_time)
        .unwrap_or(source.modified);

    let sidecar_creation_time = sidecar.and_then(|sidecar| sidecar.creation_time);
    let creation_date = embedded
        .and_then(|embedded| embedded.creation_date.as_ref())
        .filter(|_| sidecar_creation_time.is_none());
    let creation_time = if let Some(date) = creation_date {
        public.date_time = Some(date.date_time.clone());
        public.offset_time = date.offset.clone();
        date.timestamp
    } else if let Some(time) = sidecar_creation_time {
        time
    } else if let Some(time) = embedded.and_then(|embedded| embedded.creation_time) {
        time
    } else {
        date::creation_time_from_file_name(source.title, zone, now).unwrap_or_else(|| {
            source
                .born
                .filter(|&born| born > 0)
                .map_or(modification_time, |born| born.min(modification_time))
        })
    };

    let duration = match source.file_type {
        FileType::Video => source
            .duration
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .map(|seconds| seconds.ceil() as u64),
        FileType::Image | FileType::LivePhoto => None,
    };

    let location = sidecar
        .and_then(|sidecar| sidecar.location)
        .or_else(|| embedded.and_then(|embedded| embedded.location));

    if let Some(embedded) = embedded {
        public.w = embedded.width.filter(|&w| w != 0);
        public.h = embedded.height.filter(|&h| h != 0);
        public.camera_make = embedded.camera_make.clone();
        public.camera_model = embedded.camera_model.clone();
    }
    public.caption = sidecar
        .and_then(|sidecar| sidecar.description.clone())
        .or_else(|| embedded.and_then(|embedded| embedded.description.clone()));

    Assembled {
        metadata: FileMetadata {
            file_type: source.file_type,
            title: source.title.to_owned(),
            creation_time,
            modification_time,
            hash: source.hash.to_owned(),
            latitude: location.map(|location| location.latitude),
            longitude: location.map(|location| location.longitude),
            duration,
            has_static_thumbnail: false,
        },
        public,
    }
}

impl Assembled {
    /// Turns an image's metadata into its Live Photo's: the type changes and
    /// the hash becomes `imageHash:videoHash`.
    pub fn into_live_photo(mut self, video_hash: &str) -> Self {
        self.metadata.file_type = FileType::LivePhoto;
        self.metadata.hash = live_photo_hash(&self.metadata.hash, video_hash);
        self
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use chrono::FixedOffset;
    use serde_json::json;

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    const HOUR: i64 = 3_600_000_000;

    fn zone() -> FixedOffset {
        FixedOffset::east_opt(2 * 3600).unwrap()
    }

    fn now() -> DateTime<Utc> {
        DateTime::from_timestamp(1_800_000_000, 0).unwrap()
    }

    fn source<'a>(title: &'a str) -> Source<'a> {
        Source {
            file_type: FileType::Image,
            title,
            hash: "hash",
            modified: 1_600_000_000_000_000,
            born: None,
            sidecar: None,
            embedded: None,
            duration: None,
        }
    }

    fn capture(date_time: &str, offset: Option<&str>, timestamp: i64) -> CaptureDate {
        CaptureDate {
            date_time: date_time.to_owned(),
            offset: offset.map(str::to_owned),
            timestamp,
        }
    }

    #[test]
    fn hashes_in_chunks_as_blake2b_512() -> TestResult {
        let bytes: Vec<u8> = (0..HASH_CHUNK_SIZE * 2 + 5).map(|i| i as u8).collect();
        let expected = b64::encode(&ente_core::crypto::hash::hash(&bytes, Some(64), None)?);
        assert_eq!(hash_reader(bytes.as_slice())?, expected);
        assert_eq!(
            hash_reader(&b""[..])?,
            "eGoC90IBWQPGxv2FJVLScpEvR0DhWEdhiobiF/cfVBnSXhAxr+5YUxOJZESTTrBLkDpoWxRIt1XVb3Aa/pvizg=="
        );
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&bytes)?;
        assert_eq!(hash_file(file.path())?, expected);
        Ok(())
    }

    #[test]
    fn serializes_like_desktop() -> TestResult {
        let mut assembled = assemble(
            Source {
                file_type: FileType::Video,
                duration: Some(2.1),
                ..source("a.mp4")
            },
            &zone(),
            now(),
        );
        assembled.metadata.has_static_thumbnail = true;
        assert_eq!(
            serde_json::to_value(&assembled.metadata)?,
            json!({
                "fileType": 1,
                "title": "a.mp4",
                "creationTime": 1_600_000_000_000_000_i64,
                "modificationTime": 1_600_000_000_000_000_i64,
                "hash": "hash",
                "duration": 3,
                "hasStaticThumbnail": true,
            })
        );
        assert_eq!(serde_json::to_value(&assembled.public)?, json!({}));

        let live = assemble(source("a.heic"), &zone(), now()).into_live_photo("video");
        assert_eq!(live.metadata.file_type.code(), 2);
        assert_eq!(live.metadata.hash, "hash:video");
        assert_eq!(live.metadata.title, "a.heic");
        assert_eq!(
            serde_json::to_value(&live.metadata)?,
            json!({
                "fileType": 2,
                "title": "a.heic",
                "creationTime": 1_600_000_000_000_000_i64,
                "modificationTime": 1_600_000_000_000_000_i64,
                "hash": "hash:video",
            })
        );
        Ok(())
    }

    #[test]
    fn creation_time_precedence() {
        let date = capture("2020-01-02T03:04:05.000", Some("+05:30"), 1_000 * HOUR);
        let embedded = Embedded {
            creation_date: Some(date),
            creation_time: Some(2_000 * HOUR),
            ..Embedded::default()
        };
        let sidecar = Sidecar {
            creation_time: Some(3_000 * HOUR),
            ..Sidecar::default()
        };
        let sidecar_without_date = Sidecar {
            modification_time: Some(4_000 * HOUR),
            ..Sidecar::default()
        };
        let named = "Screenshot_20181227-152914.png";
        let named_time = DateTime::parse_from_rfc3339("2018-12-27T15:29:14+02:00")
            .map(|date| date.timestamp_micros())
            .ok();
        let assemble = |source: Source<'_>| assemble(source, &zone(), now());

        // The sidecar wins, and the embedded wall-clock date is then unused.
        let both = assemble(Source {
            sidecar: Some(&sidecar),
            embedded: Some(&embedded),
            ..source(named)
        });
        assert_eq!(both.metadata.creation_time, 3_000 * HOUR);
        assert_eq!(both.public.date_time, None);

        // Then the embedded capture date, with its wall clock and offset.
        let exif = assemble(Source {
            sidecar: Some(&sidecar_without_date),
            embedded: Some(&embedded),
            ..source(named)
        });
        assert_eq!(exif.metadata.creation_time, 1_000 * HOUR);
        assert_eq!(exif.metadata.modification_time, 4_000 * HOUR);
        assert_eq!(
            exif.public.date_time.as_deref(),
            Some("2020-01-02T03:04:05.000")
        );
        assert_eq!(exif.public.offset_time.as_deref(), Some("+05:30"));

        // Then a video's bare creation time.
        let bare = Embedded {
            creation_date: None,
            ..embedded
        };
        let video = assemble(Source {
            embedded: Some(&bare),
            ..source(named)
        });
        assert_eq!(video.metadata.creation_time, 2_000 * HOUR);
        assert_eq!(video.public.date_time, None);

        // Then the file name, read in the local zone.
        let empty = Embedded::default();
        let from_name = assemble(Source {
            embedded: Some(&empty),
            born: Some(1),
            ..source(named)
        });
        assert_eq!(Some(from_name.metadata.creation_time), named_time);

        // Then the earlier of birth and modification time.
        let earliest = |born, sidecar| {
            assemble(Source {
                born,
                sidecar,
                ..source("IMG_0001.jpg")
            })
            .metadata
            .creation_time
        };
        assert_eq!(earliest(None, None), 1_600_000_000_000_000);
        assert_eq!(earliest(Some(0), None), 1_600_000_000_000_000);
        assert_eq!(earliest(Some(5), None), 5);
        assert_eq!(
            earliest(Some(1_700_000_000_000_000), None),
            1_600_000_000_000_000
        );
        // The sidecar's modification time takes the file's place.
        assert_eq!(
            earliest(Some(4_500 * HOUR), Some(&sidecar_without_date)),
            4_000 * HOUR
        );
    }

    #[test]
    fn location_caption_dimensions_and_camera() -> TestResult {
        let embedded = Embedded {
            location: Some(Location {
                latitude: 1.0,
                longitude: 2.0,
            }),
            width: Some(4000),
            height: Some(0),
            description: Some("embedded".to_owned()),
            camera_make: Some("Make".to_owned()),
            camera_model: Some("Model".to_owned()),
            ..Embedded::default()
        };
        let sidecar = Sidecar {
            location: Some(Location {
                latitude: 3.0,
                longitude: 4.0,
            }),
            description: Some("sidecar".to_owned()),
            ..Sidecar::default()
        };

        let from_exif = assemble(
            Source {
                embedded: Some(&embedded),
                ..source("a.jpg")
            },
            &zone(),
            now(),
        );
        assert_eq!(from_exif.metadata.latitude, Some(1.0));
        assert_eq!(from_exif.metadata.longitude, Some(2.0));
        assert_eq!(
            serde_json::to_value(&from_exif.public)?,
            json!({
                "w": 4000,
                "caption": "embedded",
                "cameraMake": "Make",
                "cameraModel": "Model",
            })
        );

        let from_sidecar = assemble(
            Source {
                embedded: Some(&embedded),
                sidecar: Some(&sidecar),
                ..source("a.jpg")
            },
            &zone(),
            now(),
        );
        assert_eq!(from_sidecar.metadata.latitude, Some(3.0));
        assert_eq!(from_sidecar.metadata.longitude, Some(4.0));
        assert_eq!(from_sidecar.public.caption.as_deref(), Some("sidecar"));

        // Durations are for videos only.
        let image = assemble(
            Source {
                duration: Some(5.0),
                ..source("a.jpg")
            },
            &zone(),
            now(),
        );
        assert_eq!(image.metadata.duration, None);
        Ok(())
    }

    #[test]
    fn parses_capture_dates() {
        let zone = zone();
        assert_eq!(
            CaptureDate::parse("2023-06-01T12:34:56+0530", &zone),
            Some(capture(
                "2023-06-01T12:34:56.000",
                Some("+05:30"),
                1_685_603_096_000_000
            ))
        );
        assert_eq!(
            CaptureDate::parse("2023-06-01T07:04:56.123456Z", &zone),
            Some(capture(
                "2023-06-01T07:04:56.123",
                Some("+00:00"),
                1_685_603_096_123_000
            ))
        );
        // Without an offset, the wall clock is local.
        assert_eq!(
            CaptureDate::parse("2023:06:01 09:04:56", &zone),
            Some(capture(
                "2023-06-01T09:04:56.000",
                None,
                1_685_603_096_000_000
            ))
        );
        assert_eq!(CaptureDate::parse("1970-01-01T00:00:00Z", &zone), None);
        assert_eq!(CaptureDate::parse("4501-01-01T00:00:00Z", &zone), None);
        assert_eq!(CaptureDate::parse("not a date", &zone), None);
    }

    /// A 64 × 48 JPEG with XMP `properties`.
    fn jpeg_with_xmp(
        properties: &str,
    ) -> Result<tempfile::NamedTempFile, Box<dyn std::error::Error>> {
        let xmp = format!(
            "http://ns.adobe.com/xap/1.0/\0<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description xmlns:exif=\"http://ns.adobe.com/exif/1.0/\" xmlns:tiff=\"http://ns.adobe.com/tiff/1.0/\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\" {properties}><dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">At the beach</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF>"
        );
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&[0xff, 0xd8, 0xff, 0xe1])?;
        file.write_all(&u16::try_from(xmp.len() + 2)?.to_be_bytes())?;
        file.write_all(xmp.as_bytes())?;
        file.write_all(&[
            0xff, 0xc0, 0, 11, 8, 0, 48, 0, 64, 1, 1, 0x11, 0, 0xff, 0xd9,
        ])?;
        Ok(file)
    }

    #[test]
    fn reads_embedded_capture_dates_with_their_offset() -> TestResult {
        for (text, expected) in [
            // The file's offset counts, not the local +02:00.
            (
                "2023-06-01T12:34:56+05:30",
                capture(
                    "2023-06-01T12:34:56.000",
                    Some("+05:30"),
                    1_685_603_096_000_000,
                ),
            ),
            (
                "2023-06-01T09:04:56",
                capture("2023-06-01T09:04:56.000", None, 1_685_603_096_000_000),
            ),
            // Dates without a time are midnight UTC.
            (
                "2023-06-01",
                capture("2023-06-01T00:00:00.000", None, 1_685_577_600_000_000),
            ),
        ] {
            let file = jpeg_with_xmp(&format!("exif:DateTimeOriginal=\"{text}\""))?;
            let embedded = read_image_metadata(file.path(), &zone()).ok_or("no metadata")?;
            assert_eq!(embedded.creation_date, Some(expected), "{text}");
        }

        // An unset date falls through to the next one.
        let file = jpeg_with_xmp(
            r#"exif:DateTimeOriginal="1970-01-01T00:00:00Z" exif:DateTimeDigitized="2023-06-01T07:04:56Z""#,
        )?;
        let embedded = read_image_metadata(file.path(), &zone()).ok_or("no metadata")?;
        assert_eq!(
            embedded.creation_date.map(|date| date.timestamp),
            Some(1_685_603_096_000_000)
        );
        Ok(())
    }

    #[test]
    fn reads_embedded_image_metadata() -> TestResult {
        let file = jpeg_with_xmp(
            r#"tiff:Orientation="6" tiff:Make=" Camera Co " exif:DateTimeOriginal="2024-01-01T12:00:00.123456"
            exif:GPSLatitude="40,30N" exif:GPSLongitude="74,15W""#,
        )?;

        let embedded = read_image_metadata(file.path(), &zone()).ok_or("no metadata")?;
        assert_eq!(
            embedded.creation_date,
            Some(capture(
                "2024-01-01T12:00:00.123",
                None,
                1_704_103_200_123_000
            ))
        );
        assert_eq!((embedded.width, embedded.height), (Some(48), Some(64)));
        assert_eq!(
            embedded.location,
            Some(Location {
                latitude: 40.5,
                longitude: -74.25
            })
        );
        assert_eq!(embedded.description.as_deref(), Some("At the beach"));
        assert_eq!(embedded.camera_make, None, "only EXIF Make is read");

        assert_eq!(
            read_image_metadata(Path::new("/no/such/file"), &zone()),
            None
        );
        Ok(())
    }
}
