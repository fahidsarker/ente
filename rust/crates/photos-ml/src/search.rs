//! Local CLIP text search against the account's ML store.

use ente_ml::error::MlError;
use ente_ml::indexing::{self, RunClipTextRequest};
use ente_photos::ml_store::{self, MlStore};

pub use ente_photos::ml_store::ClipSimilarity;

use crate::runtime::ClipTextRuntime;

/// Minimum cosine similarity for CLIP text search matches, matching desktop's
/// `web/packages/new/photos/services/ml/clip.ts`.
pub const DEFAULT_MIN_SIMILARITY: f64 = 0.175;

#[derive(Debug, thiserror::Error)]
pub enum SearchError {
    #[error("search query cannot be empty")]
    EmptyQuery,
    #[error("CLIP text model path is not valid UTF-8")]
    InvalidModelPath,
    #[error(transparent)]
    Ml(#[from] MlError),
    #[error(transparent)]
    Store(#[from] ml_store::Error),
}

/// Computes the normalized CLIP text embedding for `text`.
pub fn embed_text(runtime: &ClipTextRuntime, text: &str) -> Result<Vec<f32>, SearchError> {
    let trimmed = normalize_query(text)?;
    let model_path = runtime
        .model_path()
        .to_str()
        .ok_or(SearchError::InvalidModelPath)?;
    let vocab_path = runtime
        .vocab_path()
        .to_str()
        .ok_or(SearchError::InvalidModelPath)?;

    let result = indexing::run_clip_text(RunClipTextRequest {
        text: trimmed.to_owned(),
        model_path: model_path.to_owned(),
        vocab_path: vocab_path.to_owned(),
    })?;
    Ok(result.embedding)
}

fn normalize_query(text: &str) -> Result<&str, SearchError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(SearchError::EmptyQuery);
    }
    Ok(trimmed)
}

/// Scans `store`'s local CLIP embeddings for matches with cosine similarity
/// `>= min_similarity`, sorted best first.
pub fn search_embedding(
    store: &MlStore,
    embedding: &[f32],
    min_similarity: f64,
) -> Result<Vec<ClipSimilarity>, SearchError> {
    if !min_similarity.is_finite() {
        return Err(SearchError::Store(ml_store::Error::InvalidArgument(
            format!("CLIP minimum similarity {min_similarity} is not finite"),
        )));
    }
    Ok(store.search_clip(embedding, min_similarity)?)
}

/// Embeds `text` with `runtime` and matches it against `store` at
/// [`DEFAULT_MIN_SIMILARITY`], sorted best first.
pub fn search(
    store: &MlStore,
    runtime: &ClipTextRuntime,
    text: &str,
) -> Result<Vec<ClipSimilarity>, SearchError> {
    search_with_threshold(store, runtime, text, DEFAULT_MIN_SIMILARITY)
}

/// Embeds `text` with `runtime` and matches it against `store` at
/// `min_similarity`, sorted best first.
pub fn search_with_threshold(
    store: &MlStore,
    runtime: &ClipTextRuntime,
    text: &str,
    min_similarity: f64,
) -> Result<Vec<ClipSimilarity>, SearchError> {
    let embedding = embed_text(runtime, text)?;
    search_embedding(store, &embedding, min_similarity)
}

#[cfg(test)]
mod tests {
    use ente_photos::ml_db::{CLIP_EMBEDDING_DIMENSIONS, CLIP_ML_VERSION, ClipEmbedding};
    use tempfile::TempDir;

    use super::*;

    fn open_store() -> (TempDir, MlStore) {
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        (dir, store)
    }

    fn clip_row(file_id: i64, score: f64) -> ClipEmbedding {
        let mut embedding = vec![0.0; CLIP_EMBEDDING_DIMENSIONS];
        embedding[0] = score;
        ClipEmbedding {
            file_id,
            embedding,
            version: CLIP_ML_VERSION,
        }
    }

    fn unit_query() -> Vec<f32> {
        let mut embedding = vec![0.0; CLIP_EMBEDDING_DIMENSIONS];
        embedding[0] = 1.0;
        embedding
    }

    #[test]
    fn filters_at_default_threshold_and_sorts_best_first() {
        let (_dir, store) = open_store();
        // 0.175_f32 rounds down slightly below 0.175_f64, so test strictly
        // below (0.174) and just above (0.176) at the default threshold, plus
        // an exact binary32 boundary (0.25) below.
        store
            .db()
            .insert_clip_rows(&[
                clip_row(1, 0.174),
                clip_row(2, 0.176),
                clip_row(3, 0.42),
                clip_row(4, 0.91),
                clip_row(5, 0.42),
                clip_row(6, -0.5),
            ])
            .unwrap();

        let matches = search_embedding(&store, &unit_query(), DEFAULT_MIN_SIMILARITY).unwrap();
        let ids: Vec<i64> = matches.iter().map(|m| m.file_id).collect();
        assert_eq!(ids, vec![4, 5, 3, 2]);
        assert!((matches[0].similarity - 0.91).abs() < 1e-6);
        assert!((matches[3].similarity - 0.176).abs() < 1e-6);

        let exact = search_embedding(&store, &unit_query(), 0.42_f32 as f64).unwrap();
        let exact_ids: Vec<i64> = exact.iter().map(|m| m.file_id).collect();
        assert_eq!(exact_ids, vec![4, 5, 3]);
    }

    #[test]
    fn rejects_empty_queries_non_finite_threshold_and_wrong_embedding_length() {
        assert!(matches!(normalize_query(""), Err(SearchError::EmptyQuery)));
        assert!(matches!(
            normalize_query("   \t\n "),
            Err(SearchError::EmptyQuery)
        ));
        assert_eq!(normalize_query("  sunset beach  ").unwrap(), "sunset beach");

        let (_dir, store) = open_store();
        assert!(matches!(
            search_embedding(&store, &unit_query(), f64::NAN),
            Err(SearchError::Store(ml_store::Error::InvalidArgument(_)))
        ));
        assert!(matches!(
            search_embedding(&store, &[1.0; 4], DEFAULT_MIN_SIMILARITY),
            Err(SearchError::Store(ml_store::Error::InvalidArgument(_)))
        ));
    }
}
