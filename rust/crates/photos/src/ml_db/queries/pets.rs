use std::collections::HashMap;

use super::helpers::{MAX_SQL_BIND_PARAMS_PER_QUERY, bind_placeholders, pair};
use crate::db::{self, Row, params_from_iter};
use crate::ml_db::{Error, MlDb, Result};

pub const PET_ML_VERSION: i64 = 1;

const NO_PET_FACE_DETECTION: &str =
    r#"{"box":{"x":0.0,"y":0.0,"width":0.0,"height":0.0},"landmarks":[]}"#;

#[derive(Clone, Debug, PartialEq)]
pub struct PetFaceRow {
    pub file_id: i64,
    pub pet_face_id: String,
    pub detection_json: String,
    pub species: i64,
    pub score: f64,
    pub image_height: i64,
    pub image_width: i64,
    pub ml_version: i64,
}

impl PetFaceRow {
    pub fn is_detected(&self) -> bool {
        self.score > 0.0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PetBodyRow {
    pub file_id: i64,
    pub pet_body_id: String,
    pub detection_json: String,
    pub species: i64,
    pub score: f64,
    pub image_height: i64,
    pub image_width: i64,
    pub ml_version: i64,
}

impl PetBodyRow {
    pub fn is_detected(&self) -> bool {
        self.score > 0.0
    }
}

const UPSERT_PET_FACE: &str = "
    INSERT INTO pet_faces (file_id, pet_face_id, detection, face_vector_id, species, score, height, width, ml_version)
    VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?)
    ON CONFLICT (file_id, pet_face_id) DO UPDATE SET
        detection = excluded.detection, face_vector_id = NULL, species = excluded.species,
        score = excluded.score, height = excluded.height, width = excluded.width,
        ml_version = excluded.ml_version
";

const UPSERT_PET_BODY: &str = "
    INSERT INTO pet_bodies (file_id, pet_body_id, detection, body_vector_id, species, score, height, width, ml_version)
    VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?)
    ON CONFLICT (file_id, pet_body_id) DO UPDATE SET
        detection = excluded.detection, body_vector_id = NULL, species = excluded.species,
        score = excluded.score, height = excluded.height, width = excluded.width,
        ml_version = excluded.ml_version
";

impl MlDb {
    pub fn pet_indexed_file_ids(&self, minimum_ml_version: i64) -> Result<HashMap<i64, i64>> {
        self.read_all(
            "SELECT DISTINCT file_id, ml_version FROM pet_faces WHERE ml_version >= ?",
            [minimum_ml_version],
            pair,
        )
    }

    pub fn count_pet_indexed_files(&self, minimum_ml_version: i64) -> Result<i64> {
        self.read_value(
            "SELECT COUNT(DISTINCT file_id) FROM pet_faces WHERE ml_version >= ?",
            [minimum_ml_version],
        )
    }

    /// Replaces local pet detections for `file_id` (leaving vector IDs `NULL`).
    ///
    /// When `faces` is empty (body-only or zero-detection scans), writes a
    /// `score = 0.0` sentinel row into `pet_faces` (`{file_id}_0_0_0_0`,
    /// mirroring `faces`) so `pet_indexed_file_ids`, `count_pet_indexed_files`,
    /// and `get_fully_indexed_file_ids(true)` agree on completion.
    pub fn replace_pets_for_file(
        &self,
        file_id: i64,
        faces: &[PetFaceRow],
        bodies: &[PetBodyRow],
    ) -> Result<()> {
        if faces.iter().any(|face| face.file_id != file_id)
            || bodies.iter().any(|body| body.file_id != file_id)
        {
            return Err(Error::Invalid(format!(
                "pet rows for file {file_id} include another file ID"
            )));
        }
        let sentinel = faces.is_empty().then(|| {
            let ml_version = bodies
                .iter()
                .map(|body| body.ml_version)
                .max()
                .unwrap_or(PET_ML_VERSION);
            no_pet_face(file_id, ml_version)
        });
        let faces_to_write = sentinel.as_slice().iter().chain(faces);
        self.write_transaction(|transaction| {
            transaction
                .prepare_cached("DELETE FROM pet_faces WHERE file_id = ?")?
                .execute([file_id])?;
            transaction
                .prepare_cached("DELETE FROM pet_bodies WHERE file_id = ?")?
                .execute([file_id])?;

            let mut insert_face = transaction.prepare_cached(UPSERT_PET_FACE)?;
            for face in faces_to_write {
                insert_face.execute((
                    face.file_id,
                    &face.pet_face_id,
                    &face.detection_json,
                    face.species,
                    face.score,
                    face.image_height,
                    face.image_width,
                    face.ml_version,
                ))?;
            }

            let mut insert_body = transaction.prepare_cached(UPSERT_PET_BODY)?;
            for body in bodies {
                insert_body.execute((
                    body.file_id,
                    &body.pet_body_id,
                    &body.detection_json,
                    body.species,
                    body.score,
                    body.image_height,
                    body.image_width,
                    body.ml_version,
                ))?;
            }
            Ok(())
        })
    }

    pub fn get_pet_faces_for_file_ids(
        &self,
        file_ids: &[i64],
        minimum_ml_version: i64,
    ) -> Result<Vec<PetFaceRow>> {
        let mut faces = Vec::new();
        for chunk in file_ids.chunks(MAX_SQL_BIND_PARAMS_PER_QUERY - 1) {
            let sql = format!(
                r#"
                SELECT file_id, pet_face_id, detection, species, score, height, width, ml_version
                FROM pet_faces
                WHERE file_id IN ({})
                    AND ml_version >= ?
                ORDER BY file_id, pet_face_id
                "#,
                bind_placeholders(chunk.len())
            );
            let rows: Vec<PetFaceRow> = self.read_all(
                &sql,
                params_from_iter(chunk.iter().chain([&minimum_ml_version])),
                read_pet_face_row,
            )?;
            faces.extend(rows);
        }
        Ok(faces)
    }

    pub fn get_pet_bodies_for_file_ids(
        &self,
        file_ids: &[i64],
        minimum_ml_version: i64,
    ) -> Result<Vec<PetBodyRow>> {
        let mut bodies = Vec::new();
        for chunk in file_ids.chunks(MAX_SQL_BIND_PARAMS_PER_QUERY - 1) {
            let sql = format!(
                r#"
                SELECT file_id, pet_body_id, detection, species, score, height, width, ml_version
                FROM pet_bodies
                WHERE file_id IN ({})
                    AND ml_version >= ?
                ORDER BY file_id, pet_body_id
                "#,
                bind_placeholders(chunk.len())
            );
            let rows: Vec<PetBodyRow> = self.read_all(
                &sql,
                params_from_iter(chunk.iter().chain([&minimum_ml_version])),
                read_pet_body_row,
            )?;
            bodies.extend(rows);
        }
        Ok(bodies)
    }
}

fn no_pet_face(file_id: i64, ml_version: i64) -> PetFaceRow {
    PetFaceRow {
        file_id,
        pet_face_id: format!("{file_id}_0_0_0_0"),
        detection_json: NO_PET_FACE_DETECTION.to_owned(),
        species: 0,
        score: 0.0,
        image_height: 0,
        image_width: 0,
        ml_version,
    }
}

fn read_pet_face_row(row: &Row<'_>) -> db::Result<PetFaceRow> {
    Ok(PetFaceRow {
        file_id: row.get(0)?,
        pet_face_id: row.get(1)?,
        detection_json: row.get(2)?,
        species: row.get(3)?,
        score: row.get(4)?,
        image_height: row.get(5)?,
        image_width: row.get(6)?,
        ml_version: row.get(7)?,
    })
}

fn read_pet_body_row(row: &Row<'_>) -> db::Result<PetBodyRow> {
    Ok(PetBodyRow {
        file_id: row.get(0)?,
        pet_body_id: row.get(1)?,
        detection_json: row.get(2)?,
        species: row.get(3)?,
        score: row.get(4)?,
        image_height: row.get(5)?,
        image_width: row.get(6)?,
        ml_version: row.get(7)?,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use crate::ml_db::tests::open;
    use crate::ml_db::{CLIP_ML_VERSION, ClipEmbedding, FACE_ML_VERSION, FaceRow};

    fn pet_face(file_id: i64, suffix: &str, species: i64, score: f64) -> PetFaceRow {
        PetFaceRow {
            file_id,
            pet_face_id: format!("{file_id}_{suffix}"),
            detection_json: r#"{"box":{"x":0.1,"y":0.2,"width":0.3,"height":0.4},"landmarks":[]}"#
                .to_owned(),
            species,
            score,
            image_height: 1080,
            image_width: 1920,
            ml_version: PET_ML_VERSION,
        }
    }

    fn pet_body(file_id: i64, suffix: &str, species: i64, score: f64) -> PetBodyRow {
        PetBodyRow {
            file_id,
            pet_body_id: format!("{file_id}_body_{suffix}"),
            detection_json: r#"{"box":{"x":0.1,"y":0.2,"width":0.5,"height":0.6}}"#.to_owned(),
            species,
            score,
            image_height: 1080,
            image_width: 1920,
            ml_version: PET_ML_VERSION,
        }
    }

    fn mark_face_and_clip_indexed(db: &MlDb, file_ids: &[i64]) {
        let faces: Vec<FaceRow> = file_ids
            .iter()
            .map(|&file_id| FaceRow {
                file_id,
                face_id: format!("{file_id}_0_0_0_0"),
                detection_json: NO_PET_FACE_DETECTION.to_owned(),
                embedding: Vec::new(),
                score: 0.0,
                blur: 0.0,
                is_sideways: false,
                image_height: 0,
                image_width: 0,
                ml_version: FACE_ML_VERSION,
            })
            .collect();
        let clips: Vec<ClipEmbedding> = file_ids
            .iter()
            .map(|&file_id| ClipEmbedding {
                file_id,
                embedding: vec![0.0; 4],
                version: CLIP_ML_VERSION,
            })
            .collect();
        db.replace_faces_for_files(file_ids, &faces).unwrap();
        db.insert_clip_rows(&clips).unwrap();
    }

    #[test]
    fn replaces_reads_and_counts_pet_rows_with_consistent_completion() {
        let (_directory, db) = open();
        mark_face_and_clip_indexed(&db, &[1, 2, 3, 4, 5]);
        assert_eq!(db.count_pet_indexed_files(PET_ML_VERSION).unwrap(), 0);
        assert!(
            db.get_pet_faces_for_file_ids(&[], PET_ML_VERSION)
                .unwrap()
                .is_empty()
        );
        assert!(
            db.get_pet_bodies_for_file_ids(&[], PET_ML_VERSION)
                .unwrap()
                .is_empty()
        );

        let f1_a = pet_face(1, "a", 0, 0.91);
        let f1_b = pet_face(1, "b", 1, 0.82);
        let b1_a = pet_body(1, "a", 16, 0.88);
        db.replace_pets_for_file(
            1,
            &[f1_a.clone(), f1_b.clone()],
            std::slice::from_ref(&b1_a),
        )
        .unwrap();
        let b2_a = pet_body(2, "a", 15, 0.77);
        db.replace_pets_for_file(2, &[], std::slice::from_ref(&b2_a))
            .unwrap();
        db.replace_pets_for_file(3, &[], &[]).unwrap();
        let old_body = PetBodyRow {
            ml_version: 0,
            ..pet_body(4, "old", 16, 0.5)
        };
        db.replace_pets_for_file(4, &[], &[old_body]).unwrap();

        assert_eq!(db.count_pet_indexed_files(PET_ML_VERSION).unwrap(), 3);
        assert_eq!(
            db.pet_indexed_file_ids(PET_ML_VERSION).unwrap(),
            HashMap::from([
                (1, PET_ML_VERSION),
                (2, PET_ML_VERSION),
                (3, PET_ML_VERSION),
            ])
        );
        assert_eq!(
            db.get_fully_indexed_file_ids(true).unwrap(),
            HashSet::from([1, 2, 3])
        );
        assert!(
            db.get_file_ids_with_error_results(&[1, 2, 3, 4])
                .unwrap()
                .is_empty()
        );

        let faces = db
            .get_pet_faces_for_file_ids(&[1, 2, 3, 4], PET_ML_VERSION)
            .unwrap();
        assert_eq!(
            faces,
            vec![
                f1_a,
                f1_b,
                no_pet_face(2, PET_ML_VERSION),
                no_pet_face(3, PET_ML_VERSION),
            ]
        );
        let detected_face_ids: Vec<&str> = faces
            .iter()
            .filter(|face| face.is_detected())
            .map(|face| face.pet_face_id.as_str())
            .collect();
        assert_eq!(detected_face_ids, vec!["1_a", "1_b"]);
        assert_eq!(
            db.get_pet_bodies_for_file_ids(&[1, 2, 3, 4], PET_ML_VERSION)
                .unwrap(),
            vec![b1_a, b2_a]
        );

        let f3_new = pet_face(3, "c", 1, 0.95);
        db.replace_pets_for_file(3, std::slice::from_ref(&f3_new), &[])
            .unwrap();
        assert_eq!(
            db.get_pet_faces_for_file_ids(&[3], PET_ML_VERSION).unwrap(),
            vec![f3_new]
        );
        db.replace_pets_for_file(1, &[], &[]).unwrap();
        assert_eq!(
            db.get_pet_faces_for_file_ids(&[1], PET_ML_VERSION).unwrap(),
            vec![no_pet_face(1, PET_ML_VERSION)]
        );
        assert!(
            db.get_pet_bodies_for_file_ids(&[1], PET_ML_VERSION)
                .unwrap()
                .is_empty()
        );

        let non_null_vectors: i64 = db
            .read_value(
                "SELECT (SELECT COUNT(*) FROM pet_faces WHERE face_vector_id IS NOT NULL)
                    + (SELECT COUNT(*) FROM pet_bodies WHERE body_vector_id IS NOT NULL)",
                (),
            )
            .unwrap();
        assert_eq!(non_null_vectors, 0);
    }

    #[test]
    fn rejects_pet_rows_for_another_file() {
        let (_directory, db) = open();
        assert!(matches!(
            db.replace_pets_for_file(1, &[pet_face(2, "a", 0, 0.9)], &[]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            db.replace_pets_for_file(1, &[], &[pet_body(2, "a", 16, 0.9)]),
            Err(Error::Invalid(_))
        ));
        assert_eq!(db.count_pet_indexed_files(PET_ML_VERSION).unwrap(), 0);
    }
}
