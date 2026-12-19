//! Uploading folders of photos and videos, as Ente Desktop does for drag and
//! drop: file kinds, album planning, Google Takeout and immich-go sidecars,
//! dates from file names, Live Photo pairing, Favorites, the index of files
//! already uploaded, content hashes, metadata, thumbnails, encryption and the
//! upload itself.
//! [`upload::upload_item`] takes one photo, video or Live Photo all the way.

pub mod albums;
pub mod date;
mod encrypt;
pub mod error;
pub mod existing;
pub mod favorites;
pub mod kind;
pub mod live;
pub mod metadata;
mod object;
pub mod plan;
pub mod takeout;
#[cfg(test)]
mod test_session;
pub mod thumbnail;
pub mod upload;
pub mod video;

use std::path::Path;

/// A geographic location in decimal degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Location {
    pub latitude: f64,
    pub longitude: f64,
}

/// Name of the folder an Ente export writes per-file metadata into. Files in
/// it belong to the parent folder.
pub const EXPORT_METADATA_FOLDER: &str = "metadata";

/// The folder a file belongs to for album planning and sidecar matching: its
/// parent, or the parent's parent when the parent is an export `metadata`
/// folder.
pub fn owning_folder(path: &Path) -> &Path {
    let folder = path.parent().unwrap_or(Path::new(""));
    if folder
        .file_name()
        .is_some_and(|name| name == EXPORT_METADATA_FOLDER)
    {
        folder.parent().unwrap_or(Path::new(""))
    } else {
        folder
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owning_folder_skips_export_metadata_folders() {
        assert_eq!(owning_folder(Path::new("/a/b/c.jpg")), Path::new("/a/b"));
        assert_eq!(
            owning_folder(Path::new("/a/b/metadata/c.jpg.json")),
            Path::new("/a/b")
        );
        assert_eq!(
            owning_folder(Path::new("/a/metadata.d/c.jpg")),
            Path::new("/a/metadata.d")
        );
    }
}
