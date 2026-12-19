//! Video facts and thumbnail frames from `ffprobe` and `ffmpeg`. The crate
//! builds the arguments and reads the output; running the tools is up to the
//! caller, through [`VideoTools`].

use std::{ffi::OsString, io, path::Path};

use chrono::TimeZone;
use serde_json::Value;

use crate::{
    Location,
    metadata::{CaptureDate, Embedded},
};

/// An external video tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Ffmpeg,
    Ffprobe,
}

/// Runs the video tools for the crate.
pub trait VideoTools: Send + Sync {
    /// Runs `tool` with `args` and returns what it wrote to standard output.
    /// Fails when the tool can't start, times out or exits unsuccessfully,
    /// with [`io::ErrorKind::NotFound`] when it isn't installed.
    fn run(&self, tool: Tool, args: &[OsString]) -> io::Result<Vec<u8>>;
}

/// What `ffprobe` tells about a video.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VideoInfo {
    /// Creation date, location and display dimensions.
    pub embedded: Embedded,
    /// Duration in seconds.
    pub duration: Option<f64>,
    /// Whether the video uses an HDR transfer (PQ or HLG), whose frames need
    /// tone mapping.
    pub hdr: bool,
}

/// Probes `input`, reading dates without an offset in `zone`. `None` (logged)
/// when `ffprobe` fails or its output can't be read.
pub fn probe<Tz: TimeZone>(tools: &dyn VideoTools, input: &Path, zone: &Tz) -> Option<VideoInfo> {
    let parsed = tools
        .run(Tool::Ffprobe, &probe_args(input))
        .and_then(|output| {
            parse_probe(&output, zone).ok_or_else(|| io::Error::other("unexpected output"))
        });
    match parsed {
        Ok(info) => Some(info),
        Err(error) => {
            log::log!(
                failure_level(&error),
                "Could not probe video {}: {error}",
                input.display()
            );
            None
        }
    }
}

/// A frame of `input` for its thumbnail, as PNG, scaled to at most 720 px
/// tall: at one second in, else the first frame. HDR frames that can't be tone
/// mapped are used as they are, since many `ffmpeg` builds lack the `zscale`
/// filter. `None` (logged) when `ffmpeg` gives no frame.
pub fn thumbnail_frame(tools: &dyn VideoTools, input: &Path, hdr: bool) -> Option<Vec<u8>> {
    let tone_mappings: &[bool] = if hdr { &[true, false] } else { &[false] };
    let mut last_error = None;
    for &tone_map in tone_mappings {
        for seek_seconds in [1, 0] {
            match tools.run(Tool::Ffmpeg, &thumbnail_args(input, seek_seconds, tone_map)) {
                // Seeking past the end writes nothing.
                Ok(frame) if !frame.is_empty() => return Some(frame),
                Ok(_) => last_error = Some(io::Error::other("no frame")),
                Err(error) => last_error = Some(error),
            }
        }
    }
    if let Some(error) = last_error {
        log::log!(
            failure_level(&error),
            "Could not extract a frame of {}: {error}",
            input.display()
        );
    }
    None
}

/// A missing tool fails for every video, so it isn't worth a warning each time.
fn failure_level(error: &io::Error) -> log::Level {
    match error.kind() {
        io::ErrorKind::NotFound => log::Level::Debug,
        _ => log::Level::Warn,
    }
}

/// `ffprobe` arguments that print the container and first video stream as
/// JSON.
pub fn probe_args(input: &Path) -> Vec<OsString> {
    let mut args: Vec<OsString> = [
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "v:0",
        "-i",
    ]
    .into_iter()
    .map(OsString::from)
    .collect();
    args.push(file_url(input));
    args
}

/// `ffmpeg` arguments that write one frame at `seek_seconds` as PNG to
/// standard output, scaled to at most 720 px tall (Ente Desktop's thumbnail
/// command), tone mapped from HDR to SDR when `tone_map`.
pub fn thumbnail_args(input: &Path, seek_seconds: u8, tone_map: bool) -> Vec<OsString> {
    let mut filters = vec!["scale=-2:'min(720,trunc(ih/2)*2)'"];
    if tone_map {
        filters.extend([
            "zscale=transfer=linear",
            "tonemap=tonemap=hable:desat=0",
            "zscale=primaries=709:transfer=709:matrix=709",
        ]);
    }
    let mut args: Vec<OsString> = vec!["-nostdin".into(), "-v".into(), "error".into(), "-i".into()];
    args.push(file_url(input));
    args.extend(
        [
            "-ss".to_owned(),
            format!("00:00:0{seek_seconds}"),
            "-vframes".to_owned(),
            "1".to_owned(),
            "-vf".to_owned(),
            filters.join(","),
            "-c:v".to_owned(),
            "png".to_owned(),
            "-f".to_owned(),
            "image2pipe".to_owned(),
            "pipe:1".to_owned(),
        ]
        .map(OsString::from),
    );
    args
}

/// The `file:` URL for a path, so names with a colon aren't read as
/// protocols.
fn file_url(path: &Path) -> OsString {
    let mut url = OsString::from("file:");
    url.push(path.as_os_str());
    url
}

/// Reads `ffprobe` JSON output, as the tags Ente Desktop reads with `ffmpeg`:
/// the QuickTime creation date (with its wall-clock time and offset), else
/// the `creation_time` instant; the QuickTime ISO 6709 location, else
/// `location`; plus the duration, the displayed dimensions and HDR.
pub fn parse_probe<Tz: TimeZone>(output: &[u8], zone: &Tz) -> Option<VideoInfo> {
    let json: Value = serde_json::from_slice(output).ok()?;
    let format = json.get("format");
    let stream = json
        .get("streams")
        .and_then(Value::as_array)
        .and_then(|streams| streams.first());
    let tag = |name: &str| {
        [format, stream]
            .into_iter()
            .flatten()
            .find_map(|object| object.get("tags")?.get(name)?.as_str())
    };

    let mut embedded = Embedded::default();
    match tag("com.apple.quicktime.creationdate").and_then(|text| CaptureDate::parse(text, zone)) {
        Some(date) => embedded.creation_date = Some(date),
        None => {
            embedded.creation_time = tag("creation_time")
                .and_then(|text| CaptureDate::parse(text, zone))
                .map(|date| date.timestamp);
        }
    }
    embedded.location = tag("com.apple.quicktime.location.ISO6709")
        .and_then(parse_location)
        .or_else(|| tag("location").and_then(parse_location));

    if let Some(stream) = stream {
        let side = |name: &str| {
            stream
                .get(name)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        };
        if let (Some(width), Some(height)) = (side("width"), side("height")) {
            let (width, height) = if rotation(stream).rem_euclid(180) == 90 {
                (height, width)
            } else {
                (width, height)
            };
            embedded.width = Some(width);
            embedded.height = Some(height);
        }
    }

    let hdr = stream
        .and_then(|stream| stream.get("color_transfer")?.as_str())
        .is_some_and(|transfer| matches!(transfer, "smpte2084" | "arib-std-b67"));
    let duration = format
        .and_then(|format| format.get("duration")?.as_str()?.parse::<f64>().ok())
        .filter(|seconds| seconds.is_finite() && *seconds > 0.0);

    Some(VideoInfo {
        embedded,
        duration,
        hdr,
    })
}

/// The rotation in degrees of a video stream, from its display matrix (or
/// the older `rotate` tag).
fn rotation(stream: &Value) -> i64 {
    let side_data = stream
        .get("side_data_list")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find_map(|data| data.get("rotation")?.as_i64());
    side_data
        .or_else(|| stream.get("tags")?.get("rotate")?.as_str()?.parse().ok())
        .unwrap_or(0)
}

/// An ISO 6709 location such as `+37.3349-122.0090+010.000/`, read as Ente
/// Desktop does: the first two signed numbers, rejected when either is zero.
fn parse_location(text: &str) -> Option<Location> {
    let numbers = signed_numbers(text);
    let (&latitude, &longitude) = (numbers.first()?, numbers.get(1)?);
    if latitude == 0.0 || longitude == 0.0 || !latitude.is_finite() || !longitude.is_finite() {
        log::warn!("Ignoring unparseable video location {text:?}");
        return None;
    }
    Some(Location {
        latitude,
        longitude,
    })
}

/// The matches of `[+-]\d+\.*\d+` in `text`, read as JavaScript's
/// `parseFloat` does (up to a second dot).
fn signed_numbers(text: &str) -> Vec<f64> {
    let bytes = text.as_bytes();
    let digits = |from: usize| {
        bytes[from..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let mut numbers = Vec::new();
    let mut start = 0;
    while start < bytes.len() {
        let whole = if matches!(bytes[start], b'+' | b'-') {
            digits(start + 1)
        } else {
            0
        };
        let after_whole = start + 1 + whole;
        let dots = bytes[after_whole..]
            .iter()
            .take_while(|&&b| b == b'.')
            .count();
        let fraction = digits(after_whole + dots);
        // The pattern needs two digits, with any dots between them.
        let end = if whole > 0 && fraction > 0 {
            after_whole + dots + fraction
        } else if whole > 1 {
            after_whole
        } else {
            start += 1;
            continue;
        };
        let number = &text[start..end];
        let number = match number.match_indices('.').nth(1) {
            Some((second_dot, _)) => &number[..second_dot],
            None => number,
        };
        numbers.extend(number.parse::<f64>().ok());
        start = end;
    }
    numbers
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use chrono::FixedOffset;

    use super::*;

    fn zone() -> FixedOffset {
        FixedOffset::east_opt(3600).unwrap()
    }

    fn strings(args: &[OsString]) -> Vec<&str> {
        args.iter().map(|arg| arg.to_str().unwrap()).collect()
    }

    #[test]
    fn builds_probe_and_thumbnail_arguments() {
        let input = Path::new("/videos/a:b.mov");
        assert_eq!(
            strings(&probe_args(input)),
            [
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                "-select_streams",
                "v:0",
                "-i",
                "file:/videos/a:b.mov"
            ]
        );
        assert_eq!(
            strings(&thumbnail_args(input, 1, false)),
            [
                "-nostdin",
                "-v",
                "error",
                "-i",
                "file:/videos/a:b.mov",
                "-ss",
                "00:00:01",
                "-vframes",
                "1",
                "-vf",
                "scale=-2:'min(720,trunc(ih/2)*2)'",
                "-c:v",
                "png",
                "-f",
                "image2pipe",
                "pipe:1"
            ]
        );
        let hdr = thumbnail_args(input, 0, true);
        assert_eq!(strings(&hdr)[6], "00:00:00");
        assert_eq!(
            strings(&hdr)[10],
            "scale=-2:'min(720,trunc(ih/2)*2)',zscale=transfer=linear,tonemap=tonemap=hable:desat=0,zscale=primaries=709:transfer=709:matrix=709"
        );
    }

    #[test]
    fn parses_quicktime_probe_output() {
        let output = br#"{
            "streams": [{
                "codec_type": "video", "width": 1920, "height": 1080,
                "color_transfer": "arib-std-b67",
                "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}]
            }],
            "format": {
                "duration": "3.016000",
                "tags": {
                    "creation_time": "2023-06-01T07:04:57.000000Z",
                    "com.apple.quicktime.creationdate": "2023-06-01T12:34:56+0530",
                    "com.apple.quicktime.location.ISO6709": "+12.9716+077.5946+920.000/"
                }
            }
        }"#;
        let info = parse_probe(output, &zone()).unwrap();
        assert_eq!(
            info.embedded,
            Embedded {
                creation_date: Some(CaptureDate {
                    date_time: "2023-06-01T12:34:56.000".to_owned(),
                    offset: Some("+05:30".to_owned()),
                    timestamp: 1_685_603_096_000_000,
                }),
                location: Some(Location {
                    latitude: 12.9716,
                    longitude: 77.5946,
                }),
                width: Some(1080),
                height: Some(1920),
                ..Embedded::default()
            }
        );
        assert_eq!(info.duration, Some(3.016));
        assert!(info.hdr);
    }

    #[test]
    fn parses_generic_probe_output() {
        let output = br#"{
            "streams": [{"width": 640, "height": 480, "color_transfer": "bt709", "tags": {"rotate": "180"}}],
            "format": {"tags": {"creation_time": "2020-01-01T00:00:00.000000Z", "location": "-33.8688+151.2093/"}}
        }"#;
        let info = parse_probe(output, &zone()).unwrap();
        assert_eq!(info.embedded.creation_date, None);
        assert_eq!(info.embedded.creation_time, Some(1_577_836_800_000_000));
        assert_eq!(
            info.embedded.location,
            Some(Location {
                latitude: -33.8688,
                longitude: 151.2093,
            })
        );
        assert_eq!(
            (info.embedded.width, info.embedded.height),
            (Some(640), Some(480))
        );
        assert_eq!(info.duration, None);
        assert!(!info.hdr);

        // Zero dates and zero coordinates are ignored, as on desktop.
        let output = br#"{"streams": [], "format": {"duration": "N/A", "tags": {
            "creation_time": "1970-01-01T00:00:00.000000Z", "location": "+00.0000+151.2093/"}}}"#;
        assert_eq!(parse_probe(output, &zone()).unwrap(), VideoInfo::default());

        assert_eq!(parse_probe(b"not json", &zone()), None);
    }

    #[test]
    fn reads_iso_6709_locations_like_desktop() {
        assert_eq!(
            signed_numbers("+37.3349-122.0090+010.000/"),
            [37.3349, -122.009, 10.0]
        );
        assert_eq!(signed_numbers("+37-122/"), [37.0, -122.0]);
        assert_eq!(signed_numbers("+1-2/"), Vec::<f64>::new());
        assert_eq!(signed_numbers("+12..5-7.25"), [12.0, -7.25]);
        assert_eq!(
            parse_location("+37-122/").map(|l| l.longitude),
            Some(-122.0)
        );
        assert_eq!(parse_location("garbage"), None);
    }

    struct Fake {
        calls: Mutex<Vec<Vec<OsString>>>,
        replies: Mutex<Vec<io::Result<Vec<u8>>>>,
    }

    impl VideoTools for Fake {
        fn run(&self, tool: Tool, args: &[OsString]) -> io::Result<Vec<u8>> {
            assert_eq!(tool, Tool::Ffmpeg);
            self.calls.lock().unwrap().push(args.to_vec());
            self.replies.lock().unwrap().remove(0)
        }
    }

    #[test]
    fn falls_back_to_the_first_frame() {
        let fake = |replies| Fake {
            calls: Mutex::new(Vec::new()),
            replies: Mutex::new(replies),
        };
        let input = Path::new("/v.mp4");

        let short = fake(vec![Ok(Vec::new()), Ok(b"frame".to_vec())]);
        assert_eq!(
            thumbnail_frame(&short, input, false),
            Some(b"frame".to_vec())
        );
        let calls = short.calls.lock().unwrap();
        assert_eq!(strings(&calls[0])[6], "00:00:01");
        assert_eq!(strings(&calls[1])[6], "00:00:00");

        let first = fake(vec![Ok(b"one".to_vec())]);
        assert_eq!(thumbnail_frame(&first, input, false), Some(b"one".to_vec()));

        // Without `zscale`, HDR frames are used without tone mapping.
        let no_zscale = fake(vec![
            Err(io::Error::other("no such filter")),
            Err(io::Error::other("no such filter")),
            Ok(b"hdr".to_vec()),
        ]);
        assert_eq!(
            thumbnail_frame(&no_zscale, input, true),
            Some(b"hdr".to_vec())
        );
        let tone_mapped: Vec<bool> = no_zscale
            .calls
            .lock()
            .unwrap()
            .iter()
            .map(|args| strings(args)[10].contains("tonemap"))
            .collect();
        assert_eq!(tone_mapped, [true, true, false]);

        let broken = fake(vec![Err(io::Error::other("a")), Err(io::Error::other("b"))]);
        assert_eq!(thumbnail_frame(&broken, input, false), None);
    }
}
