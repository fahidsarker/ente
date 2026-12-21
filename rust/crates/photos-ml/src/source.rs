//! Downloading and extracting indexable image bytes for Ente files.

use std::io::{self, Cursor, Write};
use std::time::Duration;

use ente_core::Session;
use ente_core::http::{self, Http};
use ente_live_photo::{Component, extract};
use ente_photos::files::{self, DownloadOptions, Kind};

use crate::select::IndexableFile;

/// Maximum original file size (in bytes) eligible for indexing non-video files,
/// matching desktop's `maxIndexableFileSize`.
pub const MAX_INDEXABLE_FILE_SIZE: u64 = 100_000_000;

/// Maximum time a download may go without making progress before stalling.
pub const DOWNLOAD_NO_PROGRESS_TIMEOUT: Duration = Duration::from_secs(120);

/// Encoded image bytes ready for `ente_ml::indexing::analyze_image`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub bytes: Vec<u8>,
    /// Lowercase extension without a leading dot, when known.
    pub extension: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum SourceError {
    #[error("file kind is not indexable")]
    UnsupportedKind,
    #[error("file is too large to index ({size} bytes, limit {limit})")]
    TooLarge { size: u64, limit: u64 },
    #[error("video file {0} has no thumbnail header")]
    MissingThumbnail(i64),
    #[error(transparent)]
    Download(#[from] files::Error),
    #[error(transparent)]
    LivePhoto(#[from] ente_live_photo::Error),
}

/// Creates an [`Http`] client without the 30 s read timeout, suitable for slow
/// downloads bounded instead by [`DOWNLOAD_NO_PROGRESS_TIMEOUT`].
pub fn download_http() -> Result<Http, http::Error> {
    Http::for_uploads()
}

/// Fetches the indexable image bytes for `file`.
///
/// - Videos download their thumbnail (`/files/preview/v2/{id}`); original
///   video size is ignored.
/// - Live Photos download the original archive and extract the image
///   component.
/// - Images download the original file.
/// - Non-video files exceeding [`MAX_INDEXABLE_FILE_SIZE`] fail with
///   [`SourceError::TooLarge`].
pub async fn fetch_source(
    session: &Session,
    http: &Http,
    file: &IndexableFile,
) -> Result<Source, SourceError> {
    let options = DownloadOptions {
        http: Some(http),
        no_progress_timeout: Some(DOWNLOAD_NO_PROGRESS_TIMEOUT),
    };
    fetch_source_with_options(session, file, options, MAX_INDEXABLE_FILE_SIZE).await
}

async fn fetch_source_with_options(
    session: &Session,
    file: &IndexableFile,
    options: DownloadOptions<'_>,
    max_file_size: u64,
) -> Result<Source, SourceError> {
    match file.kind {
        Kind::Unknown => Err(SourceError::UnsupportedKind),
        Kind::Video => {
            let header = file
                .thumbnail_header
                .ok_or(SourceError::MissingThumbnail(file.id))?;
            let bytes =
                files::download_thumbnail(session, file.id, &file.key, &header, options, || {
                    Ok(Vec::new())
                })
                .await?;
            Ok(Source {
                bytes,
                extension: Some("jpg".to_owned()),
            })
        }
        Kind::Image | Kind::LivePhoto => {
            if let Some(size) = file.size
                && size > max_file_size
            {
                return Err(SourceError::TooLarge {
                    size,
                    limit: max_file_size,
                });
            }
            let bytes = files::download_with_options(
                session,
                file.id,
                &file.key,
                &file.header,
                options,
                || Ok(BoundedVec::new(max_file_size)),
            )
            .await
            .map_err(map_bounded_download_error)?
            .into_inner();
            if file.kind == Kind::LivePhoto {
                extract_live_photo_image(&bytes, file, max_file_size)
            } else {
                Ok(Source {
                    bytes,
                    extension: file.extension(),
                })
            }
        }
    }
}

fn extract_live_photo_image(
    archive: &[u8],
    file: &IndexableFile,
    max_file_size: u64,
) -> Result<Source, SourceError> {
    let [image, _video] = extract(Cursor::new(archive), |component, _| {
        Ok(match component {
            Component::Image => LivePhotoWriter::Image(BoundedVec::new(max_file_size)),
            Component::Video => LivePhotoWriter::Discard(io::sink()),
        })
    })
    .map_err(map_bounded_live_photo_error)?;
    let bytes = match image.writer {
        LivePhotoWriter::Image(bytes) => bytes.into_inner(),
        LivePhotoWriter::Discard(_) => Vec::new(),
    };
    let extension = image
        .extension
        .strip_prefix('.')
        .filter(|ext| !ext.is_empty())
        .map(str::to_ascii_lowercase)
        .or_else(|| file.extension());
    Ok(Source { bytes, extension })
}

enum LivePhotoWriter {
    Image(BoundedVec),
    Discard(io::Sink),
}

impl Write for LivePhotoWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Image(bytes) => bytes.write(buf),
            Self::Discard(sink) => sink.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Debug)]
struct TooLargeMarker {
    size: u64,
    limit: u64,
}

impl std::fmt::Display for TooLargeMarker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "file exceeds {} bytes", self.limit)
    }
}

impl std::error::Error for TooLargeMarker {}

struct BoundedVec {
    bytes: Vec<u8>,
    limit: u64,
}

impl BoundedVec {
    fn new(limit: u64) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
        }
    }

    fn into_inner(self) -> Vec<u8> {
        self.bytes
    }
}

impl Write for BoundedVec {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let next = (self.bytes.len() as u64).saturating_add(buf.len() as u64);
        if next > self.limit {
            return Err(io::Error::other(TooLargeMarker {
                size: next,
                limit: self.limit,
            }));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn map_bounded_download_error(error: files::Error) -> SourceError {
    let io_error = match &error {
        files::Error::Io(io_error) => Some(io_error),
        files::Error::Crypto(ente_core::crypto::Error::Io(io_error)) => Some(io_error),
        _ => None,
    };
    if let Some(marker) = too_large_marker(io_error) {
        return SourceError::TooLarge {
            size: marker.size,
            limit: marker.limit,
        };
    }
    SourceError::Download(error)
}

fn map_bounded_live_photo_error(error: ente_live_photo::Error) -> SourceError {
    let io_error = match &error {
        ente_live_photo::Error::Io(io_error) => Some(io_error),
        _ => None,
    };
    if let Some(marker) = too_large_marker(io_error) {
        return SourceError::TooLarge {
            size: marker.size,
            limit: marker.limit,
        };
    }
    SourceError::LivePhoto(error)
}

fn too_large_marker(io_error: Option<&io::Error>) -> Option<&TooLargeMarker> {
    io_error
        .and_then(io::Error::get_ref)
        .and_then(|inner| inner.downcast_ref::<TooLargeMarker>())
}

#[cfg(test)]
mod tests {
    use ente_core::crypto::{Header, Key, blob};
    use mockito::Server;
    use serde_json::json;

    use super::*;
    use crate::test_session as session;

    fn make_file(
        id: i64,
        kind: Kind,
        name: &str,
        size: Option<u64>,
        key: Key,
        header: Header,
        thumbnail_header: Option<Header>,
    ) -> IndexableFile {
        IndexableFile {
            id,
            owner_id: 7,
            kind,
            name: name.to_owned(),
            size,
            key,
            header,
            thumbnail_header,
        }
    }

    #[tokio::test]
    async fn fetches_image_video_thumbnail_and_live_photo_image() {
        let mut api = Server::new_async().await;
        let mut storage = Server::new_async().await;
        let session = session(api.url());
        let http = download_http().unwrap();

        // Image downloads original.
        let img_key = Key::generate();
        let img_enc = blob::encrypt(b"jpeg-bytes", &img_key).unwrap();
        let m_img_url = api
            .mock("GET", "/files/download/v3/1")
            .with_body(json!({"url": format!("{}/img", storage.url())}).to_string())
            .expect(1)
            .create_async()
            .await;
        let m_img_obj = storage
            .mock("GET", "/img")
            .with_body(img_enc.encrypted_data)
            .expect(1)
            .create_async()
            .await;
        let img_file = make_file(
            1,
            Kind::Image,
            "photo.CR2",
            Some(10),
            img_key,
            img_enc.decryption_header,
            None,
        );
        let src = fetch_source(&session, &http, &img_file).await.unwrap();
        assert_eq!(src.bytes, b"jpeg-bytes");
        assert_eq!(src.extension.as_deref(), Some("cr2"));
        m_img_url.assert_async().await;
        m_img_obj.assert_async().await;

        // Video downloads thumbnail even when original size exceeds 100 MB.
        let vid_key = Key::generate();
        let vid_enc = blob::encrypt(b"thumb-jpeg", &vid_key).unwrap();
        let m_vid_url = api
            .mock("GET", "/files/preview/v2/2")
            .with_body(json!({"url": format!("{}/thumb", storage.url())}).to_string())
            .expect(1)
            .create_async()
            .await;
        let m_vid_obj = storage
            .mock("GET", "/thumb")
            .with_body(vid_enc.encrypted_data)
            .expect(1)
            .create_async()
            .await;
        let vid_file = make_file(
            2,
            Kind::Video,
            "movie.mov",
            Some(MAX_INDEXABLE_FILE_SIZE + 1),
            vid_key,
            Header::from_bytes([0u8; Header::BYTES]),
            Some(vid_enc.decryption_header),
        );
        let src = fetch_source(&session, &http, &vid_file).await.unwrap();
        assert_eq!(src.bytes, b"thumb-jpeg");
        assert_eq!(src.extension.as_deref(), Some("jpg"));
        m_vid_url.assert_async().await;
        m_vid_obj.assert_async().await;

        // Live Photo downloads original archive and extracts the image component only.
        let lp_key = Key::generate();
        let archive =
            ente_live_photo::encode("IMG_1.HEIC", b"heic-image", "IMG_1.MOV", b"mov-video")
                .unwrap();
        let lp_enc = blob::encrypt(&archive, &lp_key).unwrap();
        let m_lp_url = api
            .mock("GET", "/files/download/v3/3")
            .with_body(json!({"url": format!("{}/lp", storage.url())}).to_string())
            .expect(1)
            .create_async()
            .await;
        let m_lp_obj = storage
            .mock("GET", "/lp")
            .with_body(lp_enc.encrypted_data)
            .expect(1)
            .create_async()
            .await;
        let lp_file = make_file(
            3,
            Kind::LivePhoto,
            "IMG_1.zip",
            Some(archive.len() as u64),
            lp_key,
            lp_enc.decryption_header,
            None,
        );
        let src = fetch_source(&session, &http, &lp_file).await.unwrap();
        assert_eq!(src.bytes, b"heic-image");
        assert_eq!(src.extension.as_deref(), Some("heic"));
        m_lp_url.assert_async().await;
        m_lp_obj.assert_async().await;
    }

    #[tokio::test]
    async fn rejects_oversized_non_videos_missing_thumbnail_and_unknown_kind() {
        let mut api = Server::new_async().await;
        let mut storage = Server::new_async().await;
        let session = session(api.url());
        let http = download_http().unwrap();

        let huge_image = make_file(
            10,
            Kind::Image,
            "huge.tif",
            Some(MAX_INDEXABLE_FILE_SIZE + 1),
            Key::generate(),
            Header::from_bytes([1u8; Header::BYTES]),
            None,
        );
        assert!(matches!(
            fetch_source(&session, &http, &huge_image).await,
            Err(SourceError::TooLarge {
                size,
                limit: MAX_INDEXABLE_FILE_SIZE
            }) if size == MAX_INDEXABLE_FILE_SIZE + 1
        ));

        let no_thumb_video = make_file(
            11,
            Kind::Video,
            "v.mp4",
            Some(500),
            Key::generate(),
            Header::from_bytes([1u8; Header::BYTES]),
            None,
        );
        assert!(matches!(
            fetch_source(&session, &http, &no_thumb_video).await,
            Err(SourceError::MissingThumbnail(11))
        ));

        let unknown = make_file(
            12,
            Kind::Unknown,
            "x.bin",
            Some(10),
            Key::generate(),
            Header::from_bytes([1u8; Header::BYTES]),
            None,
        );
        assert!(matches!(
            fetch_source(&session, &http, &unknown).await,
            Err(SourceError::UnsupportedKind)
        ));

        // Even when metadata omits `size`, the stream limit rejects oversized bodies.
        let key = Key::generate();
        let enc = blob::encrypt(&[7u8; 64], &key).unwrap();
        let m_url = api
            .mock("GET", "/files/download/v3/13")
            .with_body(json!({"url": format!("{}/big", storage.url())}).to_string())
            .expect(1)
            .create_async()
            .await;
        let m_obj = storage
            .mock("GET", "/big")
            .with_body(enc.encrypted_data)
            .expect(1)
            .create_async()
            .await;
        let unknown_size = make_file(
            13,
            Kind::Image,
            "unsized.jpg",
            None,
            key,
            enc.decryption_header,
            None,
        );
        let options = DownloadOptions {
            http: Some(&http),
            no_progress_timeout: Some(Duration::from_secs(5)),
        };
        assert!(matches!(
            fetch_source_with_options(&session, &unknown_size, options, 32).await,
            Err(SourceError::TooLarge { limit: 32, .. })
        ));
        m_url.assert_async().await;
        m_obj.assert_async().await;

        // A compressed Live Photo archive below the size limit whose extracted
        // image exceeds the limit must still fail with TooLarge.
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let deflated = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        zip.start_file("image.heic", deflated).unwrap();
        zip.write_all(&[0u8; 2048]).unwrap();
        zip.start_file("video.mov", deflated).unwrap();
        zip.write_all(b"mov").unwrap();
        let compressed_archive = zip.finish().unwrap().into_inner();
        assert!(compressed_archive.len() < 512);

        let lp_key = Key::generate();
        let lp_enc = blob::encrypt(&compressed_archive, &lp_key).unwrap();
        let m_lp_url = api
            .mock("GET", "/files/download/v3/14")
            .with_body(json!({"url": format!("{}/lp-big", storage.url())}).to_string())
            .expect(1)
            .create_async()
            .await;
        let m_lp_obj = storage
            .mock("GET", "/lp-big")
            .with_body(lp_enc.encrypted_data)
            .expect(1)
            .create_async()
            .await;
        let compressed_lp = make_file(
            14,
            Kind::LivePhoto,
            "IMG_14.zip",
            Some(compressed_archive.len() as u64),
            lp_key,
            lp_enc.decryption_header,
            None,
        );
        assert!(matches!(
            fetch_source_with_options(&session, &compressed_lp, options, 512).await,
            Err(SourceError::TooLarge { limit: 512, .. })
        ));
        m_lp_url.assert_async().await;
        m_lp_obj.assert_async().await;
    }
}
