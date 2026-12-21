//! RAW/HEIC/PSD fallback conversion to JPEG via `sips` (macOS) or `vips`.
//!
//! The crate builds the tool arguments and manages temporary files; spawning
//! the external process is delegated to the caller via [`JpegConverter`].

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::Path;

use tempfile::TempDir;

/// Lowercase image extensions that get a single JPEG conversion retry when
/// native decoding fails. Keep in sync with `web/packages/media/formats.ts`
/// (`needsJPEGConversionExtensions`).
pub const NEEDS_JPEG_CONVERSION_EXTENSIONS: &[&str] = &[
    "arw", "cr2", "cr3", "dng", "heic", "jp2", "nef", "nrw", "orf", "pef", "psd", "raf", "rw2",
    "srw", "tif", "tiff",
];

/// Returns whether `extension` (with or without leading `.`, case-insensitive)
/// is eligible for the JPEG conversion fallback.
pub fn needs_jpeg_conversion(extension: &str) -> bool {
    let ext = extension.strip_prefix('.').unwrap_or(extension);
    NEEDS_JPEG_CONVERSION_EXTENSIONS
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(ext))
}

/// External image converter used for the JPEG fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertTool {
    Sips,
    Vips,
}

impl ConvertTool {
    pub const fn binary_name(self) -> &'static str {
        match self {
            Self::Sips => "sips",
            Self::Vips => "vips",
        }
    }

    pub fn for_os(os: &str) -> Option<Self> {
        match os {
            "macos" => Some(Self::Sips),
            "linux" | "windows" => Some(Self::Vips),
            _ => None,
        }
    }

    pub fn for_current_os() -> Option<Self> {
        Self::for_os(std::env::consts::OS)
    }
}

/// Runs the platform's JPEG conversion tool for the crate.
pub trait JpegConverter: Send + Sync {
    /// Runs `tool` with `args`. Fails with [`io::ErrorKind::NotFound`] when
    /// the tool is not available on PATH, or another [`io::Error`] on timeout
    /// or non-zero exit status.
    fn run(&self, tool: ConvertTool, args: &[OsString]) -> io::Result<()>;
}

#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error("JPEG conversion is not available on this platform")]
    UnsupportedPlatform,
    #[error("JPEG conversion tool `{}` is not installed", .0.binary_name())]
    ToolUnavailable(ConvertTool),
    #[error("JPEG conversion with `{}` failed: {message}", tool.binary_name())]
    Failed { tool: ConvertTool, message: String },
    #[error("temporary conversion file error: {0}")]
    Io(#[from] io::Error),
}

impl ConvertError {
    pub fn is_storage_full(&self) -> bool {
        matches!(self, Self::Io(error) if error.kind() == io::ErrorKind::StorageFull)
    }
}

/// Builds `sips` arguments matching `desktop/src/main/services/image.ts`
/// (`-o` is `sips`'s short form of `--out`).
pub fn sips_args(input: &Path, output: &Path) -> Vec<OsString> {
    vec![
        OsString::from("-s"),
        OsString::from("format"),
        OsString::from("jpeg"),
        input.as_os_str().to_os_string(),
        OsString::from("-o"),
        output.as_os_str().to_os_string(),
    ]
}

/// Builds `vips copy` arguments matching `desktop/src/main/services/image.ts`.
pub fn vips_args(input: &Path, output: &Path) -> Vec<OsString> {
    vec![
        OsString::from("copy"),
        input.as_os_str().to_os_string(),
        output.as_os_str().to_os_string(),
    ]
}

/// Builds arguments for `tool` converting `input` to a JPEG at `output`.
pub fn convert_args(tool: ConvertTool, input: &Path, output: &Path) -> Vec<OsString> {
    match tool {
        ConvertTool::Sips => sips_args(input, output),
        ConvertTool::Vips => vips_args(input, output),
    }
}

/// Converts `bytes` (with source `extension`) to JPEG using the current OS's
/// conversion tool via `converter`.
pub fn convert_to_jpeg(
    converter: &dyn JpegConverter,
    bytes: &[u8],
    extension: &str,
) -> Result<Vec<u8>, ConvertError> {
    let tool = ConvertTool::for_current_os().ok_or(ConvertError::UnsupportedPlatform)?;
    convert_to_jpeg_with_tool(converter, tool, bytes, extension)
}

/// Converts `bytes` to JPEG using an explicit `tool` via `converter`.
pub fn convert_to_jpeg_with_tool(
    converter: &dyn JpegConverter,
    tool: ConvertTool,
    bytes: &[u8],
    extension: &str,
) -> Result<Vec<u8>, ConvertError> {
    let dir = TempDir::new()?;
    let safe_ext = sanitize_extension(extension);
    let input_path = dir.path().join(format!("input.{safe_ext}"));
    let output_path = dir.path().join("output.jpeg");
    fs::write(&input_path, bytes)?;

    let args = convert_args(tool, &input_path, &output_path);
    if let Err(error) = converter.run(tool, &args) {
        return Err(match error.kind() {
            io::ErrorKind::NotFound => ConvertError::ToolUnavailable(tool),
            io::ErrorKind::StorageFull => ConvertError::Io(error),
            _ => ConvertError::Failed {
                tool,
                message: error.to_string(),
            },
        });
    }

    let jpeg = fs::read(&output_path).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            ConvertError::Failed {
                tool,
                message: "converter did not write an output file".to_owned(),
            }
        } else {
            ConvertError::Io(error)
        }
    })?;
    if jpeg.is_empty() {
        return Err(ConvertError::Failed {
            tool,
            message: "converter wrote an empty file".to_owned(),
        });
    }
    Ok(jpeg)
}

fn sanitize_extension(extension: &str) -> String {
    let ext = extension.strip_prefix('.').unwrap_or(extension);
    if !ext.is_empty() && ext.len() <= 16 && ext.bytes().all(|b| b.is_ascii_alphanumeric()) {
        ext.to_ascii_lowercase()
    } else {
        "img".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    fn as_strings(args: &[OsString]) -> Vec<&str> {
        args.iter().map(|arg| arg.to_str().unwrap()).collect()
    }

    #[test]
    fn matches_desktop_extension_list_case_insensitively() {
        assert_eq!(NEEDS_JPEG_CONVERSION_EXTENSIONS.len(), 16);
        for ext in NEEDS_JPEG_CONVERSION_EXTENSIONS {
            assert!(needs_jpeg_conversion(ext), "{ext}");
            assert!(needs_jpeg_conversion(&ext.to_ascii_uppercase()), "{ext}");
            assert!(needs_jpeg_conversion(&format!(".{ext}")), "{ext}");
        }
        for other in ["jpg", "jpeg", "png", "webp", "avif", "mp4", ""] {
            assert!(!needs_jpeg_conversion(other), "{other}");
        }
    }

    #[test]
    fn builds_sips_and_vips_arguments() {
        let input = Path::new("/tmp/in.cr2");
        let output = Path::new("/tmp/out.jpeg");
        assert_eq!(
            as_strings(&convert_args(ConvertTool::Sips, input, output)),
            ["-s", "format", "jpeg", "/tmp/in.cr2", "-o", "/tmp/out.jpeg"]
        );
        assert_eq!(
            as_strings(&convert_args(ConvertTool::Vips, input, output)),
            ["copy", "/tmp/in.cr2", "/tmp/out.jpeg"]
        );
        assert_eq!(ConvertTool::for_os("macos"), Some(ConvertTool::Sips));
        assert_eq!(ConvertTool::for_os("linux"), Some(ConvertTool::Vips));
        assert_eq!(ConvertTool::for_os("windows"), Some(ConvertTool::Vips));
        assert_eq!(ConvertTool::for_os("freebsd"), None);
    }

    struct StubConverter {
        recorded: Mutex<Vec<(ConvertTool, Vec<OsString>)>>,
        action: fn(ConvertTool, &[OsString]) -> io::Result<()>,
    }

    impl JpegConverter for StubConverter {
        fn run(&self, tool: ConvertTool, args: &[OsString]) -> io::Result<()> {
            self.recorded.lock().unwrap().push((tool, args.to_vec()));
            (self.action)(tool, args)
        }
    }

    #[test]
    fn convert_to_jpeg_writes_temp_files_reads_output_and_maps_errors() {
        let ok = StubConverter {
            recorded: Mutex::new(Vec::new()),
            action: |tool, args| {
                let (input, output) = match tool {
                    ConvertTool::Sips => (Path::new(&args[3]), Path::new(&args[5])),
                    ConvertTool::Vips => (Path::new(&args[1]), Path::new(&args[2])),
                };
                assert!(
                    input
                        .file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .ends_with(".cr2")
                );
                assert_eq!(fs::read(input)?, b"raw-bytes");
                fs::write(output, b"converted-jpeg")
            },
        };
        let out = convert_to_jpeg_with_tool(&ok, ConvertTool::Vips, b"raw-bytes", "CR2").unwrap();
        assert_eq!(out, b"converted-jpeg");

        let missing = StubConverter {
            recorded: Mutex::new(Vec::new()),
            action: |_, _| Err(io::Error::new(io::ErrorKind::NotFound, "missing")),
        };
        assert!(matches!(
            convert_to_jpeg_with_tool(&missing, ConvertTool::Vips, b"raw", "dng"),
            Err(ConvertError::ToolUnavailable(ConvertTool::Vips))
        ));

        let failed = StubConverter {
            recorded: Mutex::new(Vec::new()),
            action: |_, _| Err(io::Error::other("exit status 1")),
        };
        assert!(matches!(
            convert_to_jpeg_with_tool(&failed, ConvertTool::Sips, b"raw", "heic"),
            Err(ConvertError::Failed {
                tool: ConvertTool::Sips,
                ..
            })
        ));
    }
}
