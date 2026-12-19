//! What a file is, judged by its extension.

/// The kind of media file an upload item is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaKind {
    Image,
    Video,
}

/// How an upload treats a file it finds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Classification {
    /// A photo or video to upload.
    Media(MediaKind),
    /// A JSON sidecar (Google Takeout metadata), read but not uploaded.
    Sidecar,
    /// A known non-media file that is skipped without being reported.
    NonMedia,
    /// Anything else, skipped and reported as unsupported.
    Unsupported,
}

const IMAGE_EXTENSIONS: &[&str] = &[
    "arw", "avif", "bmp", "cr2", "cr3", "crw", "dng", "gif", "heic", "heif", "jfif", "jpe", "jpeg",
    "jpg", "nef", "nrw", "orf", "pef", "png", "raf", "rw2", "srw", "tif", "tiff", "webp",
];

const VIDEO_EXTENSIONS: &[&str] = &[
    "3g2", "3gp", "avi", "dv", "flv", "hevc", "m2ts", "m4v", "mkv", "mod", "mov", "mp", "mp4",
    "mpeg", "mpg", "mts", "ogv", "webm", "wmv",
];

const SIDECAR_EXTENSIONS: &[&str] = &["json"];

const NON_MEDIA_EXTENSIONS: &[&str] = &["html", "txt", "xmp"];

/// Classifies a file by its extension, ignoring case.
pub fn classify(file_name: &str) -> Classification {
    let Some(extension) = name_and_extension(file_name).1 else {
        return Classification::Unsupported;
    };
    let extension = extension.to_ascii_lowercase();
    let is = |list: &[&str]| list.contains(&extension.as_str());
    if is(IMAGE_EXTENSIONS) {
        Classification::Media(MediaKind::Image)
    } else if is(VIDEO_EXTENSIONS) {
        Classification::Media(MediaKind::Video)
    } else if is(SIDECAR_EXTENSIONS) {
        Classification::Sidecar
    } else if is(NON_MEDIA_EXTENSIONS) {
        Classification::NonMedia
    } else {
        Classification::Unsupported
    }
}

/// Splits a file name at its last dot. A leading dot is part of the name, not
/// an extension separator.
pub fn name_and_extension(file_name: &str) -> (&str, Option<&str>) {
    match file_name.rfind('.') {
        None | Some(0) => (file_name, None),
        Some(index) => (&file_name[..index], Some(&file_name[index + 1..])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_by_extension_ignoring_case() {
        use Classification::*;
        for (name, expected) in [
            ("IMG_0001.JPG", Media(MediaKind::Image)),
            ("photo.jpeg", Media(MediaKind::Image)),
            ("photo.HeIc", Media(MediaKind::Image)),
            ("raw.dng", Media(MediaKind::Image)),
            ("clip.MOV", Media(MediaKind::Video)),
            ("clip.mp4", Media(MediaKind::Video)),
            ("photo.jpg.json", Sidecar),
            ("metadata.json", Sidecar),
            ("photo.XMP", NonMedia),
            ("index.html", NonMedia),
            ("notes.txt", NonMedia),
            ("document.pdf", Unsupported),
            ("archive.zip", Unsupported),
            ("README", Unsupported),
            (".jpg", Unsupported),
            ("trailing.", Unsupported),
        ] {
            assert_eq!(classify(name), expected, "{name}");
        }
    }

    #[test]
    fn splits_at_the_last_dot() {
        assert_eq!(name_and_extension("a.b.jpg"), ("a.b", Some("jpg")));
        assert_eq!(name_and_extension("noext"), ("noext", None));
        assert_eq!(name_and_extension(".hidden"), (".hidden", None));
        assert_eq!(name_and_extension("trailing."), ("trailing", Some("")));
    }
}
