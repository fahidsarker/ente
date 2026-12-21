//! Selection and batching of owned files that still need ML indexing.

use std::cmp::Reverse;
use std::collections::HashSet;

use ente_core::crypto::{Header, Key};
use ente_photos::files;
use ente_photos::ml_data::FETCH_LIMIT;
use ente_photos::ml_store::{self, MlStore};

/// Minimal file metadata and decryption keys needed to index one Ente file.
#[derive(Debug)]
pub struct IndexableFile {
    pub id: i64,
    pub owner_id: i64,
    pub kind: files::Kind,
    pub name: String,
    pub size: Option<u64>,
    pub key: Key,
    pub header: Header,
    pub thumbnail_header: Option<Header>,
}

impl IndexableFile {
    /// Lowercase file extension without the leading dot, matching desktop's
    /// `lowercaseExtension` (dotfiles like `.hidden` and trailing dots return
    /// `None`).
    pub fn extension(&self) -> Option<String> {
        lowercase_extension(&self.name)
    }
}

impl From<files::File> for IndexableFile {
    fn from(file: files::File) -> Self {
        Self {
            id: file.id,
            owner_id: file.owner_id,
            kind: file.kind,
            name: file.name,
            size: file.size,
            key: file.key,
            header: file.header,
            thumbnail_header: file.thumbnail_header,
        }
    }
}

/// Extracts the lowercase extension without its leading dot from a file name.
pub(crate) fn lowercase_extension(name: &str) -> Option<String> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let (stem, ext) = base.rsplit_once('.')?;
    if stem.is_empty() || ext.is_empty() {
        return None;
    }
    Some(ext.to_ascii_lowercase())
}

/// Returns whether a file kind can be indexed by ML (images, Live Photos and
/// video thumbnails).
pub const fn is_eligible_kind(kind: files::Kind) -> bool {
    matches!(
        kind,
        files::Kind::Image | files::Kind::LivePhoto | files::Kind::Video
    )
}

/// Returns owned, eligible files deduplicated by file ID and ordered newest
/// file ID first.
pub fn eligible_owned(
    files: impl IntoIterator<Item = IndexableFile>,
    user_id: i64,
) -> Vec<IndexableFile> {
    let mut seen = HashSet::new();
    let mut selected: Vec<IndexableFile> = files
        .into_iter()
        .filter(|file| {
            file.owner_id == user_id && is_eligible_kind(file.kind) && seen.insert(file.id)
        })
        .collect();
    selected.sort_by_key(|file| Reverse(file.id));
    selected
}

/// Selects owned, eligible files not yet covered by `covered` and not in
/// `failed`, deduplicated by file ID and ordered newest file ID first.
pub fn select_files(
    files: impl IntoIterator<Item = IndexableFile>,
    user_id: i64,
    covered: &HashSet<i64>,
    failed: &HashSet<i64>,
) -> Vec<IndexableFile> {
    let mut selected = eligible_owned(files, user_id);
    selected.retain(|file| !covered.contains(&file.id) && !failed.contains(&file.id));
    selected
}

/// Selects owned, eligible files that are not fully indexed in `store` at the
/// current face/CLIP (and, when `include_pets`, pet) ML versions and are not
/// in `failed`.
pub fn select_for_store(
    store: &MlStore,
    files: impl IntoIterator<Item = IndexableFile>,
    user_id: i64,
    include_pets: bool,
    failed: &HashSet<i64>,
) -> ml_store::Result<Vec<IndexableFile>> {
    let covered = store.db().get_fully_indexed_file_ids(include_pets)?;
    Ok(select_files(files, user_id, &covered, failed))
}

/// Splits selected files into remote-fetch batches of at most `FETCH_LIMIT`
/// (200) files.
pub fn batches(files: &[IndexableFile]) -> std::slice::Chunks<'_, IndexableFile> {
    files.chunks(FETCH_LIMIT)
}

#[cfg(test)]
mod tests {
    use ente_photos::ml_data::MlData;
    use ente_photos::ml_db::{
        CLIP_EMBEDDING_DIMENSIONS, CLIP_ML_VERSION, ClipEmbedding, FACE_ML_VERSION, FaceRow,
        PET_ML_VERSION, PetFaceRow,
    };
    use tempfile::TempDir;

    use super::*;

    fn candidate(id: i64, owner_id: i64, kind: files::Kind, name: &str) -> IndexableFile {
        IndexableFile {
            id,
            owner_id,
            kind,
            name: name.to_owned(),
            size: Some(1024),
            key: Key::generate(),
            header: Header::from_bytes([1u8; Header::BYTES]),
            thumbnail_header: (kind == files::Kind::Video)
                .then_some(Header::from_bytes([2u8; Header::BYTES])),
        }
    }

    fn face_row(file_id: i64, version: i64) -> FaceRow {
        FaceRow {
            file_id,
            face_id: format!("{file_id}_0_0_0_0"),
            detection_json: r#"{"box":{"x":0.0,"y":0.0,"width":0.0,"height":0.0},"landmarks":[]}"#
                .to_owned(),
            embedding: Vec::new(),
            score: 0.0,
            blur: 0.0,
            is_sideways: false,
            image_height: 0,
            image_width: 0,
            ml_version: version,
        }
    }

    fn clip_row(file_id: i64, version: i64) -> ClipEmbedding {
        ClipEmbedding {
            file_id,
            embedding: vec![0.25; CLIP_EMBEDDING_DIMENSIONS],
            version,
        }
    }

    #[test]
    fn filters_dedups_orders_newest_first_and_excludes_covered_and_failed() {
        let user_id = 42;
        let files = vec![
            candidate(10, user_id, files::Kind::Image, "a.jpg"),
            candidate(30, user_id, files::Kind::Video, "b.mp4"),
            candidate(20, user_id, files::Kind::LivePhoto, "c.heic"),
            // Duplicate of 20 from a second album: must appear once.
            candidate(20, user_id, files::Kind::LivePhoto, "c.heic"),
            // Shared with user (different owner): must be excluded.
            candidate(40, 99, files::Kind::Image, "shared.jpg"),
            // Unknown kind: must be excluded.
            candidate(50, user_id, files::Kind::Unknown, "doc.bin"),
            // Already covered and failed: must be excluded.
            candidate(25, user_id, files::Kind::Image, "done.jpg"),
            candidate(15, user_id, files::Kind::Image, "broken.jpg"),
        ];

        let covered = HashSet::from([25]);
        let failed = HashSet::from([15]);
        let selected = select_files(files, user_id, &covered, &failed);
        let ids: Vec<i64> = selected.iter().map(|file| file.id).collect();
        assert_eq!(ids, vec![30, 20, 10]);
    }

    #[test]
    fn select_for_store_respects_face_clip_and_pet_versions() {
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();

        // 1: face + clip at current versions, no pets.
        // 2: face + clip + pets at current versions.
        // 3: only face (missing clip).
        // 4: old face version (0) + current clip.
        // 5: completely unindexed.
        store
            .put_ml_data(&[
                MlData {
                    file_id: 1,
                    faces: Some(vec![face_row(1, FACE_ML_VERSION)]),
                    clip: Some(clip_row(1, CLIP_ML_VERSION)),
                },
                MlData {
                    file_id: 2,
                    faces: Some(vec![face_row(2, FACE_ML_VERSION)]),
                    clip: Some(clip_row(2, CLIP_ML_VERSION)),
                },
                MlData {
                    file_id: 3,
                    faces: Some(vec![face_row(3, FACE_ML_VERSION)]),
                    clip: None,
                },
                MlData {
                    file_id: 4,
                    faces: Some(vec![face_row(4, 0)]),
                    clip: Some(clip_row(4, CLIP_ML_VERSION)),
                },
            ])
            .unwrap();
        store
            .put_pets(
                2,
                &[PetFaceRow {
                    file_id: 2,
                    pet_face_id: "2_a".to_owned(),
                    detection_json:
                        r#"{"box":{"x":0.1,"y":0.1,"width":0.2,"height":0.2},"landmarks":[]}"#
                            .to_owned(),
                    species: 0,
                    score: 0.9,
                    image_height: 100,
                    image_width: 100,
                    ml_version: PET_ML_VERSION,
                }],
                &[],
            )
            .unwrap();

        let make = || {
            (1..=5)
                .map(|id| candidate(id, 7, files::Kind::Image, "img.jpg"))
                .collect::<Vec<_>>()
        };

        let without_pets: Vec<i64> = select_for_store(&store, make(), 7, false, &HashSet::new())
            .unwrap()
            .into_iter()
            .map(|file| file.id)
            .collect();
        assert_eq!(without_pets, vec![5, 4, 3]);

        let with_pets: Vec<i64> = select_for_store(&store, make(), 7, true, &HashSet::new())
            .unwrap()
            .into_iter()
            .map(|file| file.id)
            .collect();
        assert_eq!(with_pets, vec![5, 4, 3, 1]);
    }

    #[test]
    fn batches_chunks_by_fetch_limit_and_parses_extensions() {
        let files: Vec<IndexableFile> = (0..(FETCH_LIMIT as i64 * 2 + 3))
            .map(|id| candidate(id, 1, files::Kind::Image, "IMG.CR2"))
            .collect();
        let lengths: Vec<usize> = batches(&files).map(<[IndexableFile]>::len).collect();
        assert_eq!(lengths, vec![FETCH_LIMIT, FETCH_LIMIT, 3]);

        assert_eq!(lowercase_extension("photo.CR2").as_deref(), Some("cr2"));
        assert_eq!(
            lowercase_extension("a/b/x.tar.TIFF").as_deref(),
            Some("tiff")
        );
        assert_eq!(lowercase_extension(".hidden"), None);
        assert_eq!(lowercase_extension("trailing."), None);
        assert_eq!(lowercase_extension("plain"), None);
    }
}
