//! Face crop generation for clusters without requiring ONNX Runtime.

use std::collections::HashSet;
use std::sync::Arc;

use ente_core::Session;
use ente_core::http::Http;
use ente_ml::error::MlError;
use ente_ml::face::thumbnail::{FaceBox as ThumbnailFaceBox, generate_face_thumbnails_from_bytes};
use ente_photos::ml_db::{self, FaceBox, FaceDetection, try_file_id_from_face_id};
use ente_photos::ml_store::MlStore;

use crate::convert::{ConvertError, JpegConverter, convert_to_jpeg, needs_jpeg_conversion};
use crate::select::IndexableFile;
use crate::source::{Source, SourceError, fetch_source};

/// Highest-scoring usable face selected for a cluster crop.
#[derive(Clone, Debug, PartialEq)]
pub struct BestFace {
    pub face_id: String,
    pub file_id: i64,
    pub score: f64,
    pub bounds: FaceBox,
}

#[derive(Debug, thiserror::Error)]
pub enum CropError {
    #[error("cluster {0} has no face available to crop")]
    NoFace(String),
    #[error(
        "best face for cluster {cluster_id} belongs to file {expected_file_id}, got {actual_file_id}"
    )]
    FileMismatch {
        cluster_id: String,
        expected_file_id: i64,
        actual_file_id: i64,
    },
    #[error("invalid face bounding box")]
    InvalidBounds,
    #[error(transparent)]
    Db(#[from] ml_db::Error),
    #[error(transparent)]
    Source(#[from] SourceError),
    #[error(transparent)]
    Convert(#[from] ConvertError),
    #[error(transparent)]
    Ml(#[from] MlError),
    #[error("crop task failed: {0}")]
    Task(String),
}

/// Picks the highest-scoring face in `cluster_id` with a valid positive-sized
/// bounding box.
pub fn best_face_for_cluster(store: &MlStore, cluster_id: &str) -> Result<BestFace, CropError> {
    best_face_for_cluster_where(store, cluster_id, |_, _| true)
}

/// Picks the highest-scoring usable face in `cluster_id` whose file ID is in
/// `available_file_ids`.
pub fn best_face_for_cluster_in_files(
    store: &MlStore,
    cluster_id: &str,
    available_file_ids: &HashSet<i64>,
) -> Result<BestFace, CropError> {
    best_face_for_cluster_where(store, cluster_id, |_, file_id| {
        available_file_ids.contains(&file_id)
    })
}

/// Picks the highest-scoring usable face in `cluster_id` for which `keep`
/// (given the face ID and its file ID) returns true.
pub fn best_face_for_cluster_where(
    store: &MlStore,
    cluster_id: &str,
    keep: impl Fn(&str, i64) -> bool,
) -> Result<BestFace, CropError> {
    let face_ids = store
        .db()
        .get_face_ids_for_cluster_ordered_by_score(cluster_id, i64::MAX)?;
    for face_id in face_ids {
        let Some(file_id) = try_file_id_from_face_id(&face_id) else {
            continue;
        };
        if !keep(&face_id, file_id) {
            continue;
        }
        let faces = store.db().get_faces_for_given_file_id(file_id)?;
        let Some(face) = faces.into_iter().find(|row| row.face_id == face_id) else {
            continue;
        };
        if face.score <= 0.0 {
            continue;
        }
        let Ok(detection) = serde_json::from_str::<FaceDetection>(&face.detection_json) else {
            continue;
        };
        if to_thumbnail_box(detection.bounds).is_none() {
            continue;
        }
        return Ok(BestFace {
            face_id,
            file_id,
            score: face.score,
            bounds: detection.bounds,
        });
    }
    Err(CropError::NoFace(cluster_id.to_owned()))
}

/// Decodes `source` in pure Rust (no ONNX Runtime) and crops `bounds` to a
/// JPEG thumbnail. Falls back once to `converter` on decode errors for
/// conversion-list extensions.
pub fn crop_face_bytes(
    source: &Source,
    bounds: FaceBox,
    converter: Option<&dyn JpegConverter>,
) -> Result<Vec<u8>, CropError> {
    let face_box = to_thumbnail_box(bounds).ok_or(CropError::InvalidBounds)?;
    let result =
        generate_face_thumbnails_from_bytes(&source.bytes, std::slice::from_ref(&face_box));
    let mut crops = match result {
        Ok(crops) => crops,
        Err(MlError::Decode(_))
            if let Some(ext) = source
                .extension
                .as_deref()
                .filter(|ext| needs_jpeg_conversion(ext))
                && let Some(converter) = converter =>
        {
            let converted = convert_to_jpeg(converter, &source.bytes, ext)?;
            generate_face_thumbnails_from_bytes(&converted, std::slice::from_ref(&face_box))?
        }
        Err(error) => return Err(CropError::Ml(error)),
    };
    crops.pop().ok_or(CropError::InvalidBounds)
}

/// Fetches the source bytes for `file` and crops the best-scoring face in
/// `cluster_id` to JPEG.
///
/// Requires `file.id` to match the file of `cluster_id`'s best-scoring face
/// (discoverable beforehand via [`best_face_for_cluster`]). Does not require
/// ONNX Runtime.
pub async fn best_face_crop(
    session: &Session,
    http: &Http,
    store: &MlStore,
    file: &IndexableFile,
    cluster_id: &str,
) -> Result<Vec<u8>, CropError> {
    best_face_crop_with_converter(session, http, store, file, cluster_id, None).await
}

/// Same as [`best_face_crop`], with an optional JPEG conversion fallback for
/// RAW/HEIC/PSD sources.
pub async fn best_face_crop_with_converter(
    session: &Session,
    http: &Http,
    store: &MlStore,
    file: &IndexableFile,
    cluster_id: &str,
    converter: Option<Arc<dyn JpegConverter>>,
) -> Result<Vec<u8>, CropError> {
    let best = best_face_for_cluster(store, cluster_id)?;
    if best.file_id != file.id {
        return Err(CropError::FileMismatch {
            cluster_id: cluster_id.to_owned(),
            expected_file_id: best.file_id,
            actual_file_id: file.id,
        });
    }
    crop_face(session, http, file, &best, converter).await
}

/// Fetches `file`'s source bytes and crops `face` to JPEG without re-querying
/// `store`. Does not require ONNX Runtime.
pub async fn crop_face(
    session: &Session,
    http: &Http,
    file: &IndexableFile,
    face: &BestFace,
    converter: Option<Arc<dyn JpegConverter>>,
) -> Result<Vec<u8>, CropError> {
    if face.file_id != file.id {
        return Err(CropError::FileMismatch {
            cluster_id: face.face_id.clone(),
            expected_file_id: face.file_id,
            actual_file_id: file.id,
        });
    }
    let source = fetch_source(session, http, file).await?;
    let bounds = face.bounds;
    tokio::task::spawn_blocking(move || crop_face_bytes(&source, bounds, converter.as_deref()))
        .await
        .map_err(|error| CropError::Task(error.to_string()))?
}

fn to_thumbnail_box(bounds: FaceBox) -> Option<ThumbnailFaceBox> {
    if !(bounds.x.is_finite()
        && bounds.y.is_finite()
        && bounds.width.is_finite()
        && bounds.height.is_finite()
        && bounds.width > 0.0
        && bounds.height > 0.0)
    {
        return None;
    }
    Some(ThumbnailFaceBox {
        x: bounds.x as f32,
        y: bounds.y as f32,
        width: bounds.width as f32,
        height: bounds.height as f32,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::ffi::OsString;
    use std::fs;
    use std::io::{self, Cursor};
    use std::path::Path;

    use ente_core::crypto::{Key, blob};
    use ente_photos::files::Kind;
    use ente_photos::ml_db::{FACE_EMBEDDING_DIMENSIONS, FACE_ML_VERSION, FaceRow};
    use image::ImageFormat;
    use mockito::Server;
    use serde_json::json;
    use tempfile::TempDir;

    use super::*;
    use crate::convert::ConvertTool;
    use crate::source::download_http;
    use crate::test_session;

    fn open_store() -> (TempDir, MlStore) {
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        (dir, store)
    }

    fn face_row(file_id: i64, suffix: &str, score: f64, detection_json: &str) -> FaceRow {
        FaceRow {
            file_id,
            face_id: format!("{file_id}_{suffix}"),
            detection_json: detection_json.to_owned(),
            embedding: vec![0.0; FACE_EMBEDDING_DIMENSIONS],
            score,
            blur: 500.0,
            is_sideways: false,
            image_height: 200,
            image_width: 200,
            ml_version: FACE_ML_VERSION,
        }
    }

    fn encoded_png(width: u32, height: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn picks_highest_scoring_usable_face_and_respects_available_files() {
        let (_dir, store) = open_store();
        let valid = r#"{"box":{"x":0.2,"y":0.2,"width":0.4,"height":0.4},"landmarks":[]}"#;
        let zero_box = r#"{"box":{"x":0.1,"y":0.1,"width":0.0,"height":0.4},"landmarks":[]}"#;
        store
            .bulk_insert_faces(&[
                face_row(1, "0", 0.99, zero_box),
                face_row(2, "0", 0.95, valid),
                face_row(3, "0", 0.88, valid),
            ])
            .unwrap();
        store
            .db()
            .update_face_id_to_cluster_id(&HashMap::from([
                ("1_0".to_owned(), "c1".to_owned()),
                ("2_0".to_owned(), "c1".to_owned()),
                ("3_0".to_owned(), "c1".to_owned()),
            ]))
            .unwrap();

        let best = best_face_for_cluster(&store, "c1").unwrap();
        assert_eq!(best.face_id, "2_0");
        assert_eq!(best.file_id, 2);

        let allowed = HashSet::from([1, 3]);
        let filtered = best_face_for_cluster_in_files(&store, "c1", &allowed).unwrap();
        assert_eq!(filtered.face_id, "3_0");
        assert_eq!(filtered.file_id, 3);
        let filtered =
            best_face_for_cluster_where(&store, "c1", |face_id, _| face_id != "2_0").unwrap();
        assert_eq!(filtered.face_id, "3_0");

        assert!(matches!(
            best_face_for_cluster(&store, "missing"),
            Err(CropError::NoFace(_))
        ));
    }

    #[tokio::test]
    async fn best_face_crop_fetches_source_and_returns_valid_jpeg_without_ort() {
        let (_dir, store) = open_store();
        let valid = r#"{"box":{"x":0.25,"y":0.25,"width":0.5,"height":0.5},"landmarks":[]}"#;
        store
            .bulk_insert_faces(&[
                face_row(10, "0", 0.82, valid),
                face_row(11, "0", 0.96, valid),
            ])
            .unwrap();
        store
            .db()
            .update_face_id_to_cluster_id(&HashMap::from([
                ("10_0".to_owned(), "c_crop".to_owned()),
                ("11_0".to_owned(), "c_crop".to_owned()),
            ]))
            .unwrap();

        let mut api = Server::new_async().await;
        let mut storage = Server::new_async().await;
        let session = test_session(api.url());
        let http = download_http().unwrap();

        let key = Key::generate();
        let png = encoded_png(160, 120);
        let encrypted = blob::encrypt(&png, &key).unwrap();
        let m_url = api
            .mock("GET", "/files/download/v3/11")
            .with_body(json!({"url": format!("{}/img", storage.url())}).to_string())
            .expect(1)
            .create_async()
            .await;
        let m_obj = storage
            .mock("GET", "/img")
            .with_body(encrypted.encrypted_data)
            .expect(1)
            .create_async()
            .await;

        let wrong_file = IndexableFile {
            id: 10,
            owner_id: 7,
            kind: Kind::Image,
            name: "other.png".to_owned(),
            size: Some(png.len() as u64),
            key: Key::try_from_slice(key.as_bytes()).unwrap(),
            header: encrypted.decryption_header,
            thumbnail_header: None,
        };
        assert!(matches!(
            best_face_crop(&session, &http, &store, &wrong_file, "c_crop").await,
            Err(CropError::FileMismatch {
                expected_file_id: 11,
                actual_file_id: 10,
                ..
            })
        ));

        let best_file = IndexableFile {
            id: 11,
            name: "best.png".to_owned(),
            ..wrong_file
        };
        let jpeg = best_face_crop(&session, &http, &store, &best_file, "c_crop")
            .await
            .unwrap();
        let decoded = image::load_from_memory_with_format(&jpeg, ImageFormat::Jpeg).unwrap();
        assert_eq!(decoded.width().min(decoded.height()), 512);
        m_url.assert_async().await;
        m_obj.assert_async().await;
    }

    #[test]
    fn crop_face_bytes_falls_back_to_converter_for_raw_extensions() {
        struct FakeConverter(Vec<u8>);
        impl JpegConverter for FakeConverter {
            fn run(&self, tool: ConvertTool, args: &[OsString]) -> io::Result<()> {
                let output = match tool {
                    ConvertTool::Sips => Path::new(&args[5]),
                    ConvertTool::Vips => Path::new(&args[2]),
                };
                fs::write(output, &self.0)
            }
        }

        let mut jpeg_buf = Cursor::new(Vec::new());
        let img = image::RgbImage::from_fn(100, 100, |x, y| image::Rgb([x as u8, y as u8, 200]));
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut jpeg_buf, ImageFormat::Jpeg)
            .unwrap();
        let converter = FakeConverter(jpeg_buf.into_inner());

        let source = Source {
            bytes: b"not-a-decodable-raw".to_vec(),
            extension: Some("cr2".to_owned()),
        };
        let bounds = FaceBox {
            x: 0.2,
            y: 0.2,
            width: 0.5,
            height: 0.5,
        };

        assert!(matches!(
            crop_face_bytes(&source, bounds, None),
            Err(CropError::Ml(MlError::Decode(_)))
        ));
        let crop = crop_face_bytes(&source, bounds, Some(&converter)).unwrap();
        let decoded = image::load_from_memory_with_format(&crop, ImageFormat::Jpeg).unwrap();
        assert!(decoded.width() >= 512 && decoded.height() >= 512);
    }
}
