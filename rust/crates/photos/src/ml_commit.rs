use std::collections::BTreeMap;

use ente_core::Session;
use ente_core::crypto::Key;
use serde::Deserialize;
use serde_json::value::{RawValue, to_raw_value};
use serde_json::{Map, Value, json};

use crate::ml_data::{self, CLI_ENHANCE, FACES_MARKER_VERSION, MlData, OCR_MARKER_VERSION};
use crate::ml_db::{CLIP_ML_VERSION, FACE_ML_VERSION};
use crate::ml_store::{self, MlStore};

pub(crate) const FACE: &str = "face";
pub(crate) const CLIP: &str = "clip";

pub struct Indexed {
    pub file_id: i64,
    pub width: i64,
    pub height: i64,
    pub faces: Option<Vec<IndexedFace>>,
    pub clip: Option<Vec<f32>>,
}

pub struct IndexedFace {
    pub face_id: String,
    pub box_xyxy: [f32; 4],
    pub landmarks: Vec<[f32; 2]>,
    pub score: f32,
    pub blur: f32,
    pub embedding: Vec<f32>,
}

pub struct Upload<'a> {
    pub key: &'a Key,
    pub existing: Option<&'a [u8]>,
    pub client: &'a str,
    pub flags: i64,
    pub last_updated_at: Option<i64>,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("the ML result has a number that is not finite")]
    NotFinite,
    #[error("the ML data has no {0} part")]
    Missing(&'static str),
    #[error("the {0} part of the ML data would not be read back")]
    Unreadable(&'static str),
    #[error("the {0} part of the ML data would have more values than the apps read")]
    TooManyValues(&'static str),
    #[error("the face ID {0} does not start with a file ID")]
    FaceId(String),
    #[error("the stored detection of face {0} is not readable")]
    Detection(String),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Data(#[from] ml_data::Error),
    #[error(transparent)]
    Store(#[from] ml_store::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

pub async fn commit(
    session: &Session,
    store: &MlStore,
    indexed: &Indexed,
    upload: &Upload<'_>,
) -> Result<()> {
    let json = indexed.remote_json(upload)?;
    put_and_store(session, store, indexed, upload, json).await
}

/// What the CLI records in `cliEnhance` with a write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Markers<'a> {
    /// The detector that looked for the file's faces.
    pub faces: Option<&'a str>,
    /// The CLI read the text in the photo, and whether the text went into
    /// the caption.
    pub ocr: Option<bool>,
}

impl<'a> Markers<'a> {
    /// Marks the faces as looked for by `detector`.
    pub const fn faces_by(detector: &'a str) -> Self {
        Self {
            faces: Some(detector),
            ocr: None,
        }
    }

    pub const fn is_empty(&self) -> bool {
        self.faces.is_none() && self.ocr.is_none()
    }

    /// Sets these markers in `json`, keeping every other key.
    pub fn apply(&self, json: &[u8]) -> Result<Vec<u8>> {
        let mut json = json.to_vec();
        if let Some(detector) = self.faces {
            json = with_faces_marker(&json, detector)?;
        }
        if let Some(captioned) = self.ocr {
            json = with_ocr_marker(&json, captioned)?;
        }
        Ok(json)
    }
}

/// Like [`commit`], and also records `markers`.
pub async fn commit_marked(
    session: &Session,
    store: &MlStore,
    indexed: &Indexed,
    upload: &Upload<'_>,
    markers: &Markers<'_>,
) -> Result<()> {
    let json = markers.apply(&indexed.remote_json(upload)?)?;
    put_and_store(session, store, indexed, upload, json).await
}

/// Records `markers` in the existing `mldata` of file `file_id`
/// (`upload.existing`), changing nothing else.
pub async fn commit_markers(
    session: &Session,
    file_id: i64,
    upload: &Upload<'_>,
    markers: &Markers<'_>,
) -> Result<()> {
    let existing = upload.existing.ok_or(Error::Missing(FACE))?;
    let json = markers.apply(existing)?;
    ml_data::put(session, file_id, upload.key, &json, upload.last_updated_at).await?;
    Ok(())
}

/// Adds `added` to the faces in the existing `mldata` (`upload.existing`),
/// leaving every face already there as it was, and records `markers`. The
/// "no face" entry goes when faces are added. A CLIP result in `indexed` is
/// written as [`commit`] does; its faces are ignored. Returns the faces
/// stored.
pub async fn commit_added_faces(
    session: &Session,
    store: &MlStore,
    indexed: &Indexed,
    added: &[IndexedFace],
    upload: &Upload<'_>,
    markers: &Markers<'_>,
) -> Result<usize> {
    let json = added_faces_json(indexed, added, upload, markers)?;
    let data = read_back(indexed.file_id, &json, true, indexed.clip.is_some())?;
    ml_data::put(
        session,
        indexed.file_id,
        upload.key,
        &json,
        upload.last_updated_at,
    )
    .await?;
    let faces = data.faces.as_ref().map_or(0, Vec::len);
    store.put_ml_data(&[data])?;
    Ok(faces)
}

/// The `mldata` JSON [`commit_added_faces`] writes.
pub fn added_faces_json(
    indexed: &Indexed,
    added: &[IndexedFace],
    upload: &Upload<'_>,
    markers: &Markers<'_>,
) -> Result<Vec<u8>> {
    let existing = upload.existing.ok_or(Error::Missing(FACE))?;
    let mut data: BTreeMap<String, Box<RawValue>> = serde_json::from_slice(existing)?;
    if !added.is_empty() {
        let part = data.get(FACE).ok_or(Error::Missing(FACE))?;
        let mut part: BTreeMap<String, Box<RawValue>> = serde_json::from_str(part.get())?;
        let faces = part.get("faces").ok_or(Error::Missing(FACE))?;
        let mut faces: Vec<Box<RawValue>> = serde_json::from_str(faces.get())?;
        faces.retain(|face| !is_no_face(indexed.file_id, face));
        for face in added {
            faces.push(to_raw_value(&face.json()?)?);
        }
        part.insert("faces".to_owned(), to_raw_value(&faces)?);
        data.insert(FACE.to_owned(), to_raw_value(&part)?);
    }
    let mut parts = Vec::new();
    if let Some(clip) = &indexed.clip {
        parts.push((
            CLIP,
            json!({"embedding": numbers(clip)?, "version": CLIP_ML_VERSION}),
        ));
    }
    let json = merged(
        Some(&serde_json::to_vec(&data)?),
        parts,
        upload.client,
        upload.flags,
    )?;
    // Each upgrade with another detector can add faces, up to what the apps
    // read of a part.
    if ml_data::part_has_too_many_values(&json, FACE) {
        return Err(Error::TooManyValues(FACE));
    }
    markers.apply(&json)
}

/// Whether a stored face is the entry the apps write for a file without
/// faces.
fn is_no_face(file_id: i64, face: &RawValue) -> bool {
    #[derive(Deserialize)]
    struct Face {
        #[serde(rename = "faceID")]
        face_id: Option<String>,
        embedding: Option<Vec<serde::de::IgnoredAny>>,
    }
    serde_json::from_str::<Face>(face.get()).is_ok_and(|face| {
        face.face_id.as_deref() == Some(format!("{file_id}_0_0_0_0").as_str())
            || face.embedding.is_some_and(|embedding| embedding.is_empty())
    })
}

/// Sets `cliEnhance.faces`, keeping every other key, `cliEnhance` sub-keys
/// included.
pub fn with_faces_marker(json: &[u8], detector: &str) -> Result<Vec<u8>> {
    with_marker(
        json,
        "faces",
        json!({"version": FACES_MARKER_VERSION, "detector": detector}),
    )
}

/// Sets `cliEnhance.ocr`, keeping every other key, `cliEnhance` sub-keys
/// included.
pub fn with_ocr_marker(json: &[u8], captioned: bool) -> Result<Vec<u8>> {
    with_marker(
        json,
        "ocr",
        json!({"version": OCR_MARKER_VERSION, "captioned": captioned}),
    )
}

fn with_marker(json: &[u8], name: &str, marker: Value) -> Result<Vec<u8>> {
    let mut data: BTreeMap<String, Box<RawValue>> = serde_json::from_slice(json)?;
    let mut markers = match data.get(CLI_ENHANCE) {
        Some(existing) => match serde_json::from_str(existing.get())? {
            Value::Object(markers) => markers,
            _ => Map::new(),
        },
        None => Map::new(),
    };
    markers.insert(name.to_owned(), marker);
    data.insert(CLI_ENHANCE.to_owned(), to_raw_value(&markers)?);
    Ok(serde_json::to_vec(&data)?)
}

async fn put_and_store(
    session: &Session,
    store: &MlStore,
    indexed: &Indexed,
    upload: &Upload<'_>,
    json: Vec<u8>,
) -> Result<()> {
    let data = indexed.read_back(&json)?;
    ml_data::put(
        session,
        indexed.file_id,
        upload.key,
        &json,
        upload.last_updated_at,
    )
    .await?;
    store.put_ml_data(&[data])?;
    Ok(())
}

pub fn store_locally(store: &MlStore, indexed: &Indexed) -> Result<()> {
    let parts: BTreeMap<&str, Value> = indexed.parts()?.into_iter().collect();
    let data = indexed.read_back(&serde_json::to_vec(&parts)?)?;
    store.put_ml_data(&[data])?;
    Ok(())
}

impl Indexed {
    fn parts(&self) -> Result<Vec<(&'static str, Value)>> {
        let mut parts = Vec::new();
        if let Some(faces) = &self.faces {
            parts.push((FACE, self.face_part(faces)?));
        }
        if let Some(clip) = &self.clip {
            parts.push((
                CLIP,
                json!({"embedding": numbers(clip)?, "version": CLIP_ML_VERSION}),
            ));
        }
        Ok(parts)
    }

    fn face_part(&self, faces: &[IndexedFace]) -> Result<Value> {
        let faces = if faces.is_empty() {
            vec![self.no_face()]
        } else {
            faces.iter().map(IndexedFace::json).collect::<Result<_>>()?
        };
        Ok(json!({
            "faces": faces,
            "version": FACE_ML_VERSION,
            "height": self.height,
            "width": self.width,
        }))
    }

    fn no_face(&self) -> Value {
        json!({
            "faceID": format!("{}_0_0_0_0", self.file_id),
            "embedding": [],
            "detection": {
                "box": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0},
                "landmarks": [],
            },
            "score": 0.0,
            "blur": 0.0,
        })
    }

    fn remote_json(&self, upload: &Upload<'_>) -> Result<Vec<u8>> {
        merged(upload.existing, self.parts()?, upload.client, upload.flags)
    }

    fn read_back(&self, json: &[u8]) -> Result<MlData> {
        read_back(
            self.file_id,
            json,
            self.faces.is_some(),
            self.clip.is_some(),
        )
    }
}

pub(crate) fn merged(
    existing: Option<&[u8]>,
    parts: Vec<(&'static str, Value)>,
    client: &str,
    flags: i64,
) -> Result<Vec<u8>> {
    let mut data: BTreeMap<String, Box<RawValue>> = match existing {
        Some(existing) => serde_json::from_slice(existing)?,
        None => BTreeMap::new(),
    };
    for (name, mut part) in parts {
        part["client"] = client.into();
        if flags != 0 {
            part["flags"] = flags.into();
        }
        data.insert(name.to_owned(), to_raw_value(&part)?);
    }
    for name in [FACE, CLIP] {
        if data.get(name).is_none_or(|part| part.get() == "null") {
            return Err(Error::Missing(name));
        }
    }
    Ok(serde_json::to_vec(&data)?)
}

pub(crate) fn read_back(file_id: i64, json: &[u8], faces: bool, clip: bool) -> Result<MlData> {
    let data = MlData::from_json(file_id, json)?;
    Ok(MlData {
        file_id,
        faces: faces
            .then(|| data.faces.ok_or(Error::Unreadable(FACE)))
            .transpose()?,
        clip: clip
            .then(|| data.clip.ok_or(Error::Unreadable(CLIP)))
            .transpose()?,
    })
}

impl IndexedFace {
    fn json(&self) -> Result<Value> {
        let [x_min, y_min, x_max, y_max] = self.box_xyxy.map(unit);
        let landmarks: Vec<Value> = self
            .landmarks
            .iter()
            .map(|[x, y]| json!({"x": unit(*x), "y": unit(*y)}))
            .collect();
        Ok(json!({
            "faceID": self.face_id,
            "embedding": numbers(&self.embedding)?,
            "detection": {
                "box": {"x": x_min, "y": y_min, "width": x_max - x_min, "height": y_max - y_min},
                "landmarks": landmarks,
            },
            "score": number(self.score)?,
            "blur": number(self.blur)?,
        }))
    }
}

fn unit(value: f32) -> f64 {
    if value.is_nan() || value > 1.0 {
        1.0
    } else if value > 0.0 {
        f64::from(value)
    } else {
        0.0
    }
}

fn number(value: f32) -> Result<f64> {
    if value.is_finite() {
        Ok(f64::from(value))
    } else {
        Err(Error::NotFinite)
    }
}

fn numbers(values: &[f32]) -> Result<Vec<f64>> {
    values.iter().copied().map(number).collect()
}

#[cfg(test)]
mod tests {
    use mockito::Server;

    use super::*;
    use crate::ml_data::MAX_DATA_BYTES;
    use crate::ml_data::tests::{mock_put, session, temporary_store, uploaded};
    use crate::ml_db::{CLIP_EMBEDDING_DIMENSIONS, ClipEmbedding, FaceRow};

    const CLIENT: &str = "io.ente.photos/1.2.3";

    fn face(face_id: &str) -> IndexedFace {
        IndexedFace {
            face_id: face_id.to_owned(),
            box_xyxy: [0.1, 0.2, 0.4, 0.7],
            landmarks: vec![
                [0.2, 0.3],
                [0.3, 0.3],
                [0.25, 0.4],
                [0.21, 0.5],
                [0.29, 0.5],
            ],
            score: 0.81,
            blur: 123.4,
            embedding: vec![0.1, -0.2, 0.3],
        }
    }

    fn clip() -> Vec<f32> {
        [0.1, -0.3].repeat(CLIP_EMBEDDING_DIMENSIONS / 2)
    }

    fn indexed(faces: Option<Vec<IndexedFace>>, clip: Option<Vec<f32>>) -> Indexed {
        Indexed {
            file_id: 7,
            width: 4032,
            height: 3024,
            faces,
            clip,
        }
    }

    fn upload<'a>(key: &'a Key, existing: Option<&'a [u8]>) -> Upload<'a> {
        Upload {
            key,
            existing,
            client: CLIENT,
            flags: 3,
            last_updated_at: None,
        }
    }

    fn wide(values: &[f32]) -> Vec<f64> {
        values.iter().copied().map(f64::from).collect()
    }

    fn remote(indexed: &Indexed, existing: Option<&[u8]>) -> Result<Value> {
        let key = Key::generate();
        Ok(serde_json::from_slice(
            &indexed.remote_json(&upload(&key, existing))?,
        )?)
    }

    fn stored(store: &MlStore) -> (Vec<FaceRow>, Vec<ClipEmbedding>) {
        (
            store
                .db()
                .get_faces_for_file_ids(&[7], FACE_ML_VERSION)
                .unwrap(),
            store
                .db()
                .get_clip_embeddings_for_file_ids(&[7], CLIP_ML_VERSION)
                .unwrap(),
        )
    }

    #[test]
    fn faces_and_clip_are_written_with_the_numbers_mobile_writes() {
        let wide_one = |value: f32| f64::from(value);

        let written = remote(&indexed(Some(vec![face("7_a")]), Some(clip())), None).unwrap();

        assert_eq!(
            written,
            json!({
                "face": {
                    "faces": [{
                        "faceID": "7_a",
                        "embedding": wide(&[0.1, -0.2, 0.3]),
                        "detection": {
                            "box": {
                                "x": wide_one(0.1),
                                "y": wide_one(0.2),
                                "width": wide_one(0.4) - wide_one(0.1),
                                "height": wide_one(0.7) - wide_one(0.2),
                            },
                            "landmarks": [
                                {"x": wide_one(0.2), "y": wide_one(0.3)},
                                {"x": wide_one(0.3), "y": wide_one(0.3)},
                                {"x": wide_one(0.25), "y": wide_one(0.4)},
                                {"x": wide_one(0.21), "y": wide_one(0.5)},
                                {"x": wide_one(0.29), "y": wide_one(0.5)},
                            ],
                        },
                        "score": wide_one(0.81),
                        "blur": wide_one(123.4),
                    }],
                    "version": 1,
                    "client": CLIENT,
                    "height": 3024,
                    "width": 4032,
                    "flags": 3,
                },
                "clip": {
                    "embedding": wide(&clip()),
                    "version": 1,
                    "client": CLIENT,
                    "flags": 3,
                },
            })
        );
    }

    #[test]
    fn a_face_run_without_faces_writes_the_no_face_entry() {
        let written = remote(&indexed(Some(Vec::new()), Some(clip())), None).unwrap();

        assert_eq!(
            written["face"]["faces"],
            json!([{
                "faceID": "7_0_0_0_0",
                "embedding": [],
                "detection": {
                    "box": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0},
                    "landmarks": [],
                },
                "score": 0.0,
                "blur": 0.0,
            }])
        );
    }

    #[test]
    fn box_and_landmarks_are_clamped_to_the_image_like_mobile() {
        let mut outside = face("7_a");
        outside.box_xyxy = [-0.05, f32::NAN, 1.25, -0.0];
        outside.landmarks[0] = [f32::INFINITY, f32::NEG_INFINITY];
        outside.landmarks[1] = [-0.0, 1.0];

        let key = Key::generate();
        let json = indexed(Some(vec![outside]), Some(clip()))
            .remote_json(&upload(&key, None))
            .unwrap();
        let written: Value = serde_json::from_slice(&json).unwrap();

        let detection = &written["face"]["faces"][0]["detection"];
        assert_eq!(
            detection["box"],
            json!({"x": 0.0, "y": 1.0, "width": 1.0, "height": -1.0})
        );
        assert_eq!(detection["landmarks"][0], json!({"x": 1.0, "y": 0.0}));
        assert_eq!(detection["landmarks"][1], json!({"x": 0.0, "y": 1.0}));
        assert!(!String::from_utf8(json).unwrap().contains("-0.0"));
    }

    #[test]
    fn numbers_that_mobile_cannot_encode_are_refused() {
        let mut bad_score = face("7_a");
        bad_score.score = f32::NAN;
        let mut bad_blur = face("7_a");
        bad_blur.blur = f32::INFINITY;
        let mut bad_embedding = face("7_a");
        bad_embedding.embedding[1] = f32::NAN;
        let mut bad_clip = clip();
        bad_clip[3] = f32::NEG_INFINITY;

        for indexed in [
            indexed(Some(vec![bad_score]), Some(clip())),
            indexed(Some(vec![bad_blur]), Some(clip())),
            indexed(Some(vec![bad_embedding]), Some(clip())),
            indexed(Some(vec![face("7_a")]), Some(bad_clip)),
        ] {
            assert!(matches!(remote(&indexed, None), Err(Error::NotFinite)));
        }
    }

    #[test]
    fn integers_stay_integers_and_zero_flags_are_left_out() {
        let key = Key::generate();
        let upload = Upload {
            flags: 0,
            ..upload(&key, None)
        };

        let json = indexed(Some(vec![face("7_a")]), Some(clip()))
            .remote_json(&upload)
            .unwrap();

        let text = String::from_utf8(json).unwrap();
        let written: Value = serde_json::from_str(&text).unwrap();
        assert!(written["face"].get("flags").is_none());
        assert!(written["clip"].get("flags").is_none());
        assert!(text.contains(r#""height":3024,"#));
        assert!(text.contains(r#""version":1"#));
        assert!(!text.contains(r#""version":1.0"#));
    }

    #[test]
    fn a_run_replaces_only_its_own_parts_and_keeps_the_rest_byte_for_byte() {
        let other_face =
            r#"{"version":1,"client":"web","width":10,"height":20,"faces":[], "x" : 1.50}"#;
        let unknown = r#"{"a" : [1, 2.50e0]}"#;
        let existing =
            format!(r#"{{"face": {other_face}, "unknown":{unknown}, "clip":{{"version":0}}}}"#);
        let key = Key::generate();

        let json = indexed(None, Some(clip()))
            .remote_json(&upload(&key, Some(existing.as_bytes())))
            .unwrap();

        let text = String::from_utf8(json).unwrap();
        assert!(text.contains(&format!(r#""face":{other_face}"#)));
        assert!(text.contains(&format!(r#""unknown":{unknown}"#)));
        let written: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(written["clip"]["embedding"], json!(wide(&clip())));
        assert_eq!(written["clip"]["client"], CLIENT);
    }

    #[test]
    fn the_uploaded_data_needs_both_a_face_and_a_clip_part() {
        let faces_only = indexed(Some(vec![face("7_a")]), None);
        let clip_only = indexed(None, Some(clip()));

        assert!(matches!(
            remote(&faces_only, None),
            Err(Error::Missing("clip"))
        ));
        assert!(matches!(
            remote(&faces_only, Some(br#"{"clip":null}"#)),
            Err(Error::Missing("clip"))
        ));
        assert!(matches!(
            remote(&clip_only, Some(br#"{"face": null}"#)),
            Err(Error::Missing("face"))
        ));
        assert!(matches!(
            remote(&clip_only, Some(b"[]")),
            Err(Error::Json(_))
        ));
        assert!(remote(&faces_only, Some(br#"{"clip":{"version":1}}"#)).is_ok());
    }

    #[test]
    fn a_part_that_would_not_be_read_back_is_refused() {
        let mut placeholder_landmarks = face("7_a");
        placeholder_landmarks.landmarks = vec![[0.5, 0.5]; 5];
        let key = Key::generate();

        for (indexed, part) in [
            (
                indexed(Some(vec![placeholder_landmarks]), Some(clip())),
                FACE,
            ),
            (indexed(Some(vec![face("8_a")]), Some(clip())), FACE),
            (indexed(Some(vec![face("7_a")]), Some(vec![0.5; 3])), CLIP),
        ] {
            let json = indexed.remote_json(&upload(&key, None)).unwrap();
            assert!(matches!(
                indexed.read_back(&json),
                Err(Error::Unreadable(name)) if name == part
            ));
        }
    }

    #[test]
    fn local_results_are_stored_as_hydration_reads_them() {
        let (_directory, store) = temporary_store();
        let indexed = indexed(Some(vec![face("7_a"), face("7_b")]), Some(clip()));
        let key = Key::generate();
        let remote = indexed.remote_json(&upload(&key, None)).unwrap();

        store_locally(&store, &indexed).unwrap();

        let expected = MlData::from_json(7, &remote).unwrap();
        let (faces, clips) = stored(&store);
        assert_eq!(Some(faces), expected.faces);
        assert_eq!(clips, Vec::from_iter(expected.clip));
    }

    #[test]
    fn a_faceless_local_result_is_stored_with_the_image_size() {
        let (_directory, store) = temporary_store();

        store_locally(&store, &indexed(Some(Vec::new()), None)).unwrap();

        let (faces, clips) = stored(&store);
        let [no_face] = faces.as_slice() else {
            panic!("expected one face row, got {}", faces.len());
        };
        assert_eq!(no_face.face_id, "7_0_0_0_0");
        assert!(no_face.embedding.is_empty());
        assert_eq!((no_face.image_width, no_face.image_height), (4032, 3024));
        assert!(clips.is_empty());
    }

    #[tokio::test]
    async fn commit_uploads_once_then_stores_what_the_upload_holds() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let (_directory, store) = temporary_store();
        let key = Key::generate();
        let (put, body) = mock_put(&mut server, 7, 1).await;
        let existing = br#"{"face":{"version":1},"other":true}"#;
        let indexed = indexed(Some(vec![face("7_a")]), Some(clip()));

        commit(&session, &store, &indexed, &upload(&key, Some(existing)))
            .await
            .unwrap();

        put.assert_async().await;
        let uploaded = uploaded(&body).open_json(&key).unwrap();
        assert_eq!(
            uploaded,
            indexed.remote_json(&upload(&key, Some(existing))).unwrap()
        );
        let hydrated = MlData::from_json(7, &uploaded).unwrap();
        let (faces, clips) = stored(&store);
        assert_eq!(Some(faces), hydrated.faces);
        assert_eq!(clips, Vec::from_iter(hydrated.clip));
    }

    #[tokio::test]
    async fn commit_refuses_a_merge_that_hydration_would_reject_as_too_large() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let (_directory, store) = temporary_store();
        let key = Key::generate();
        let (put, _) = mock_put(&mut server, 7, 0).await;
        let face = r#"{"version":1,"client":"web","width":10,"height":20,"faces":[]}"#;
        let shell = format!(r#"{{"face":{face},"unknown":[]}}"#);
        let padding = " ".repeat(MAX_DATA_BYTES - shell.len());
        let existing = format!(r#"{{"face":{face},"unknown":[{padding}]}}"#);
        assert_eq!(existing.len(), MAX_DATA_BYTES);

        let refused = commit(
            &session,
            &store,
            &indexed(None, Some(clip())),
            &upload(&key, Some(existing.as_bytes())),
        )
        .await;

        assert!(matches!(
            refused,
            Err(Error::Data(ml_data::Error::TooLarge))
        ));
        put.assert_async().await;
        assert_eq!(stored(&store), (Vec::new(), Vec::new()));
    }

    #[tokio::test]
    async fn commit_stores_nothing_when_the_upload_fails_or_is_refused() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let (_directory, store) = temporary_store();
        let key = Key::generate();
        let put = server
            .mock("PUT", "/files/data")
            .with_status(500)
            .expect(1)
            .create_async()
            .await;

        let failed = commit(
            &session,
            &store,
            &indexed(Some(vec![face("7_a")]), Some(clip())),
            &upload(&key, None),
        )
        .await;
        let incomplete = commit(
            &session,
            &store,
            &indexed(Some(vec![face("7_a")]), None),
            &upload(&key, None),
        )
        .await;

        assert!(matches!(
            failed,
            Err(Error::Data(ml_data::Error::Http(error))) if error.status_code() == Some(500)
        ));
        assert!(matches!(incomplete, Err(Error::Missing("clip"))));
        put.assert_async().await;
        assert_eq!(stored(&store), (Vec::new(), Vec::new()));
    }

    const PHONE_FACES: &str = r#"[{"faceID":"7_1","embedding":[0.25, -0.5],"detection":{"box":{"x":0.1,"y":0.2,"width":0.2,"height":0.3},"landmarks":[{"x":0.15,"y":0.3},{"x":0.25,"y":0.3},{"x":0.2,"y":0.35},{"x":0.16,"y":0.42},{"x":0.24,"y":0.42}]},"score":0.9,"blur":120.50},{"faceID":"7_2","embedding":[1.25e-1,2.0],"detection":{"box":{"x":0.5,"y":0.2,"width":0.2,"height":0.3},"landmarks":[{"x":0.55,"y":0.3},{"x":0.65,"y":0.3},{"x":0.6,"y":0.35},{"x":0.56,"y":0.42},{"x":0.64,"y":0.42}]},"score":0.8,"blur":99}]"#;
    const NO_FACE: &str = r#"{"faceID":"7_0_0_0_0","embedding":[],"detection":{"box":{"x":0.0,"y":0.0,"width":0.0,"height":0.0},"landmarks":[]},"score":0.0,"blur":0.0}"#;

    fn phone_data(faces: &str, extra: &str) -> String {
        format!(
            r#"{{"face":{{"version":1,"client":"io.ente.photos/1.2","flags":5,"width":4032,"height":3024,"faces":{faces}}},"clip":{{"version":1,"client":"io.ente.photos/1.2","embedding":[0.5]}}{extra}}}"#
        )
    }

    fn added(face_id: &str, x: f32) -> IndexedFace {
        IndexedFace {
            box_xyxy: [x, 0.6, x + 0.05, 0.7],
            ..face(face_id)
        }
    }

    #[test]
    fn the_faces_marker_is_set_keeping_other_keys_and_other_markers() {
        let existing = phone_data(
            PHONE_FACES,
            r#","cliEnhance":{"ocr":{"version":1,"captioned":true},"faces":{"version":1,"detector":"old"}},"futureKey" : [1, 2.50e0]"#,
        );

        let json = with_faces_marker(existing.as_bytes(), "tiled-v1").unwrap();

        let text = String::from_utf8(json.clone()).unwrap();
        assert!(text.contains(r#""futureKey":[1, 2.50e0]"#), "{text}");
        assert!(text.contains(PHONE_FACES), "{text}");
        let written: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            written["cliEnhance"],
            json!({
                "ocr": {"version": 1, "captioned": true},
                "faces": {"version": 1, "detector": "tiled-v1"},
            })
        );
        assert_eq!(
            ml_data::CliEnhance::from_json(&json).faces,
            Some(ml_data::FacesMarker {
                version: 1,
                detector: "tiled-v1".into()
            })
        );
        // A marker that is not an object is replaced.
        let json = with_faces_marker(br#"{"cliEnhance":7}"#, "tiled-v1").unwrap();
        let written: Value = serde_json::from_slice(&json).unwrap();
        assert_eq!(
            written["cliEnhance"],
            json!({"faces": {"version": 1, "detector": "tiled-v1"}})
        );
    }

    #[test]
    fn added_faces_follow_the_existing_ones_which_stay_byte_for_byte() {
        let key = Key::generate();
        let existing = phone_data(PHONE_FACES, r#","futureKey":{"kept":true}"#);
        let upload = upload(&key, Some(existing.as_bytes()));

        let json = added_faces_json(
            &indexed(None, None),
            &[added("7_new_a", 0.8), added("7_new_b", 0.9)],
            &upload,
            &Markers::faces_by("tiled-v1"),
        )
        .unwrap();

        let text = String::from_utf8(json).unwrap();
        let existing_faces = &PHONE_FACES[..PHONE_FACES.len() - 1];
        assert!(text.contains(existing_faces), "{text}");
        let written: Value = serde_json::from_str(&text).unwrap();
        let face_part = &written["face"];
        assert_eq!(face_part["client"], "io.ente.photos/1.2");
        assert_eq!(face_part["flags"], 5);
        assert_eq!(
            (face_part["width"].clone(), face_part["height"].clone()),
            (json!(4032), json!(3024))
        );
        let ids: Vec<&str> = face_part["faces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|face| face["faceID"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["7_1", "7_2", "7_new_a", "7_new_b"]);
        assert_eq!(written["clip"]["client"], "io.ente.photos/1.2");
        assert_eq!(written["futureKey"], json!({"kept": true}));
        assert_eq!(
            written["cliEnhance"],
            json!({"faces": {"version": 1, "detector": "tiled-v1"}})
        );
        let read = MlData::from_json(7, text.as_bytes()).unwrap();
        assert_eq!(read.faces.unwrap().len(), 4);
    }

    #[test]
    fn the_no_face_entry_goes_only_when_faces_are_added() {
        let key = Key::generate();
        let existing = phone_data(&format!("[{NO_FACE}]"), "");
        let upload = upload(&key, Some(existing.as_bytes()));

        let none_found = added_faces_json(
            &indexed(None, None),
            &[],
            &upload,
            &Markers::faces_by("tiled-v1"),
        )
        .unwrap();
        let text = String::from_utf8(none_found).unwrap();
        assert!(text.contains(NO_FACE), "{text}");
        let written: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(written["cliEnhance"]["faces"]["detector"], "tiled-v1");

        let found = added_faces_json(
            &indexed(None, None),
            &[added("7_new", 0.5)],
            &upload,
            &Markers::faces_by("tiled-v1"),
        )
        .unwrap();
        let written: Value = serde_json::from_slice(&found).unwrap();
        let faces = written["face"]["faces"].as_array().unwrap();
        assert_eq!(faces.len(), 1);
        assert_eq!(faces[0]["faceID"], "7_new");
    }

    #[test]
    fn adding_faces_needs_existing_faces_and_writes_a_new_clip_part() {
        let key = Key::generate();
        assert!(matches!(
            added_faces_json(
                &indexed(None, None),
                &[],
                &upload(&key, None),
                &Markers::faces_by("tiled-v1")
            ),
            Err(Error::Missing("face"))
        ));
        let faces_only = format!(
            r#"{{"face":{{"version":1,"client":"web","width":4032,"height":3024,"faces":{PHONE_FACES}}}}}"#
        );
        let json = added_faces_json(
            &indexed(None, Some(clip())),
            &[],
            &upload(&key, Some(faces_only.as_bytes())),
            &Markers::faces_by("tiled-v1"),
        )
        .unwrap();
        let written: Value = serde_json::from_slice(&json).unwrap();
        assert_eq!(written["clip"]["client"], CLIENT);
        assert_eq!(written["face"]["client"], "web");
    }

    #[test]
    fn faces_are_not_added_past_what_the_apps_read() {
        let key = Key::generate();
        let phone_face = |index: usize| {
            json!({
                "faceID": format!("7_{index}"),
                "embedding": vec![0.5; 192],
                "detection": {
                    "box": {"x": 0.1, "y": 0.2, "width": 0.2, "height": 0.3},
                    "landmarks": [{"x": 0.15, "y": 0.3}, {"x": 0.25, "y": 0.3}, {"x": 0.2, "y": 0.35}, {"x": 0.16, "y": 0.42}, {"x": 0.24, "y": 0.42}],
                },
                "score": 0.9,
                "blur": 120.0,
            })
        };
        // 450 faces, as successive upgrades with several detectors could
        // leave: about 98,600 values, which the apps still read.
        let faces: Vec<Value> = (0..450).map(phone_face).collect();
        let existing = phone_data(&serde_json::to_string(&faces).unwrap(), "");
        assert_eq!(
            MlData::from_json(7, existing.as_bytes())
                .unwrap()
                .faces
                .map(|faces| faces.len()),
            Some(450)
        );
        let upload = upload(&key, Some(existing.as_bytes()));
        let more: Vec<IndexedFace> = (0..100)
            .map(|index| added(&format!("7_new_{index}"), 0.5))
            .collect();

        assert!(matches!(
            added_faces_json(
                &indexed(None, None),
                &more,
                &upload,
                &Markers::faces_by("custom:0123456789ab")
            ),
            Err(Error::TooManyValues("face"))
        ));
        assert!(
            added_faces_json(
                &indexed(None, None),
                &more[..10],
                &upload,
                &Markers::faces_by("tiled-v1")
            )
            .is_ok()
        );
    }

    #[tokio::test]
    async fn commit_added_faces_uploads_with_last_updated_at_then_stores_every_face() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let (_directory, store) = temporary_store();
        let key = Key::generate();
        let (put, body) = mock_put(&mut server, 7, 1).await;
        let existing = phone_data(PHONE_FACES, "");
        let upload = Upload {
            last_updated_at: Some(42),
            ..upload(&key, Some(existing.as_bytes()))
        };

        let stored_faces = commit_added_faces(
            &session,
            &store,
            &indexed(None, None),
            &[added("7_new", 0.8)],
            &upload,
            &Markers {
                faces: Some("tiled-v1"),
                ocr: Some(true),
            },
        )
        .await
        .unwrap();

        put.assert_async().await;
        assert_eq!(stored_faces, 3);
        let sent: Value = serde_json::from_slice(&body.lock().unwrap()).unwrap();
        assert_eq!(sent["lastUpdatedAt"], 42);
        let uploaded = uploaded(&body).open_json(&key).unwrap();
        let (faces, _) = stored(&store);
        assert_eq!(Some(faces), MlData::from_json(7, &uploaded).unwrap().faces);
        let markers = ml_data::CliEnhance::from_json(&uploaded);
        assert_eq!(markers.faces.unwrap().detector, "tiled-v1");
        assert_eq!(
            markers.ocr,
            Some(ml_data::OcrMarker {
                version: 1,
                captioned: true
            })
        );
    }

    #[tokio::test]
    async fn commit_marked_marks_a_new_result() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let (_directory, store) = temporary_store();
        let key = Key::generate();
        let (put, body) = mock_put(&mut server, 7, 1).await;

        commit_marked(
            &session,
            &store,
            &indexed(Some(vec![face("7_a")]), Some(clip())),
            &upload(&key, None),
            &Markers::faces_by("custom:0123456789ab"),
        )
        .await
        .unwrap();

        put.assert_async().await;
        let uploaded = uploaded(&body).open_json(&key).unwrap();
        assert_eq!(
            ml_data::CliEnhance::from_json(&uploaded)
                .faces
                .unwrap()
                .detector,
            "custom:0123456789ab"
        );
        assert_eq!(stored(&store).0.len(), 1);
    }

    #[test]
    fn the_ocr_marker_is_set_next_to_the_faces_marker() {
        let existing = phone_data(
            PHONE_FACES,
            r#","cliEnhance":{"faces":{"version":1,"detector":"tiled-v1"},"future":1}"#,
        );

        let json = with_ocr_marker(existing.as_bytes(), false).unwrap();

        let text = String::from_utf8(json).unwrap();
        assert!(text.contains(PHONE_FACES), "{text}");
        let written: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            written["cliEnhance"],
            json!({
                "faces": {"version": 1, "detector": "tiled-v1"},
                "future": 1,
                "ocr": {"version": 1, "captioned": false},
            })
        );
        assert!(Markers::default().is_empty());
        assert_eq!(
            Markers::default().apply(existing.as_bytes()).unwrap(),
            existing.as_bytes()
        );
    }

    #[tokio::test]
    async fn commit_markers_changes_only_the_markers() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let key = Key::generate();
        let (put, body) = mock_put(&mut server, 7, 1).await;
        let existing = phone_data(PHONE_FACES, r#","futureKey":{"kept":true}"#);
        let marked = Upload {
            last_updated_at: Some(42),
            ..upload(&key, Some(existing.as_bytes()))
        };

        commit_markers(
            &session,
            7,
            &marked,
            &Markers {
                faces: None,
                ocr: Some(true),
            },
        )
        .await
        .unwrap();

        put.assert_async().await;
        let sent: Value = serde_json::from_slice(&body.lock().unwrap()).unwrap();
        assert_eq!(sent["lastUpdatedAt"], 42);
        let mut expected: Value = serde_json::from_str(&existing).unwrap();
        expected["cliEnhance"] = json!({"ocr": {"version": 1, "captioned": true}});
        let uploaded: Value =
            serde_json::from_slice(&uploaded(&body).open_json(&key).unwrap()).unwrap();
        assert_eq!(uploaded, expected);
        assert!(matches!(
            commit_markers(&session, 7, &upload(&key, None), &Markers::default()).await,
            Err(Error::Missing("face"))
        ));
    }

    #[tokio::test]
    async fn commit_forwards_last_updated_at_and_does_not_store_on_conflict() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let (_directory, store) = temporary_store();
        let key = Key::generate();
        let conflict = server
            .mock("PUT", "/files/data")
            .match_body(mockito::Matcher::PartialJson(
                json!({"fileID": 7, "type": "mldata", "lastUpdatedAt": 99}),
            ))
            .with_status(409)
            .with_header("content-type", "application/json")
            .with_body(r#"{"code":"INVALID_VERSION"}"#)
            .expect(1)
            .create_async()
            .await;

        let upload = Upload {
            last_updated_at: Some(99),
            ..upload(&key, None)
        };
        let error = commit(
            &session,
            &store,
            &indexed(Some(vec![face("7_a")]), Some(clip())),
            &upload,
        )
        .await
        .unwrap_err();

        assert!(matches!(error, Error::Data(ml_data::Error::Conflict(7))));
        conflict.assert_async().await;
        assert_eq!(stored(&store), (Vec::new(), Vec::new()));
    }
}
