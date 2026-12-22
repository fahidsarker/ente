//! Batch fetching of existing remote `mldata` (raw JSON + `updatedAt`).

use std::collections::{HashMap, HashSet};

use ente_core::Session;
use ente_photos::ml_data::{self, Fetched, MlData};

use crate::select::IndexableFile;

/// Decrypted remote `mldata` for one file.
///
/// When the server holds an entry whose ciphertext, gzip stream or top-level
/// JSON object is corrupt, `raw_json` and `parsed` are `None` while
/// `updated_at` keeps the server's timestamp so a replacement upload can pass
/// the `lastUpdatedAt` version check instead of looping on 409 conflicts.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteMlData {
    pub raw_json: Option<Vec<u8>>,
    pub parsed: Option<MlData>,
    pub updated_at: Option<i64>,
}

/// Decoded remote `mldata` for a batch of files.
#[derive(Debug, Default)]
pub struct BatchRemoteData {
    pub found: HashMap<i64, RemoteMlData>,
    pub unavailable: HashSet<i64>,
}

/// Fetches and decrypts existing remote `mldata` for `files` (at most
/// `ml_data::FETCH_LIMIT`). Corrupt payloads are logged and treated as absent
/// (retaining `updated_at`).
pub async fn fetch_batch(
    session: &Session,
    files: &[IndexableFile],
) -> Result<BatchRemoteData, ml_data::Error> {
    if files.is_empty() {
        return Ok(BatchRemoteData::default());
    }
    let file_ids: Vec<i64> = files.iter().map(|file| file.id).collect();
    let fetched = ml_data::fetch(session, &file_ids).await?;
    Ok(decode_fetched(files, fetched))
}

/// Decrypts and parses a `ml_data::Fetched` response against `files`.
pub fn decode_fetched(files: &[IndexableFile], fetched: Fetched) -> BatchRemoteData {
    let by_id: HashMap<i64, &IndexableFile> = files.iter().map(|file| (file.id, file)).collect();
    let mut found = HashMap::with_capacity(fetched.found.len());
    for sealed in fetched.found {
        let Some(file) = by_id.get(&sealed.file_id) else {
            log::warn!(
                "ignoring remote ML data for unexpected file {}",
                sealed.file_id
            );
            continue;
        };
        let entry = match sealed.open_json(&file.key).and_then(|json| {
            let parsed = MlData::from_json(file.id, &json)?;
            Ok((json, parsed))
        }) {
            Ok((raw_json, parsed)) => RemoteMlData {
                raw_json: Some(raw_json),
                parsed: Some(parsed),
                updated_at: sealed.updated_at,
            },
            Err(error) => {
                log::warn!(
                    "ignoring corrupt remote ML data for file {}: {error}",
                    file.id
                );
                RemoteMlData {
                    raw_json: None,
                    parsed: None,
                    updated_at: sealed.updated_at,
                }
            }
        };
        found.insert(file.id, entry);
    }
    BatchRemoteData {
        found,
        unavailable: fetched.failed.into_iter().collect(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write;

    use ente_core::b64;
    use ente_core::crypto::{Header, Key, blob};
    use ente_photos::files::Kind;
    use ente_photos::ml_db::CLIP_EMBEDDING_DIMENSIONS;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use mockito::Server;
    use serde_json::json;

    use super::*;
    use crate::test_session as session;

    fn candidate(id: i64, key: Key) -> IndexableFile {
        IndexableFile {
            id,
            owner_id: 7,
            kind: Kind::Image,
            name: format!("{id}.jpg"),
            size: Some(100),
            key,
            header: Header::from_bytes([1u8; Header::BYTES]),
            thumbnail_header: None,
        }
    }

    pub(crate) fn seal_payload(
        file_id: i64,
        key: &Key,
        payload: &[u8],
        updated_at: i64,
    ) -> serde_json::Value {
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(payload).unwrap();
        let encrypted = blob::encrypt(&gz.finish().unwrap(), key).unwrap();
        json!({
            "fileID": file_id,
            "updatedAt": updated_at,
            "encryptedData": b64::encode(&encrypted.encrypted_data),
            "decryptionHeader": b64::encode(encrypted.decryption_header.as_bytes()),
        })
    }

    #[tokio::test]
    async fn fetches_valid_corrupt_missing_and_unavailable_entries() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let k1 = Key::generate();
        let k2 = Key::generate();
        let k3 = Key::generate();
        let k4 = Key::generate();
        let k5 = Key::generate();
        let wrong_key = Key::generate();

        let valid_json = json!({
            "clip": {"version": 1, "client": "test", "embedding": vec![0.5; CLIP_EMBEDDING_DIMENSIONS]},
            "extra": {"keep": true}
        })
        .to_string();

        let mock = server
            .mock("POST", "/files/data/fetch")
            .with_header("content-type", "application/json")
            .with_body(
                json!({
                    "data": [
                        seal_payload(1, &k1, valid_json.as_bytes(), 111),
                        seal_payload(2, &wrong_key, b"{\"face\":{}}", 222),
                        seal_payload(3, &k3, b"not-json", 333),
                    ],
                    "pendingIndexFileIDs": [5],
                    "errFileIDs": [4]
                })
                .to_string(),
            )
            .expect(1)
            .create_async()
            .await;

        let files = vec![
            candidate(1, k1),
            candidate(2, k2),
            candidate(3, k3),
            candidate(4, k4),
            candidate(5, k5),
        ];
        let batch = fetch_batch(&session, &files).await.unwrap();
        mock.assert_async().await;

        // 1: valid JSON with clip + unknown key preserved.
        let r1 = batch.found.get(&1).unwrap();
        assert_eq!(r1.updated_at, Some(111));
        assert_eq!(r1.raw_json.as_deref(), Some(valid_json.as_bytes()));
        assert!(r1.parsed.as_ref().unwrap().clip.is_some());
        assert!(r1.parsed.as_ref().unwrap().faces.is_none());

        // 2 (wrong key / corrupt decrypt) and 3 (invalid JSON): treated as
        // absent payload while retaining updated_at for replacement PUTs.
        for (id, ts) in [(2, 222), (3, 333)] {
            let entry = batch.found.get(&id).unwrap();
            assert_eq!(entry.updated_at, Some(ts));
            assert!(entry.raw_json.is_none());
            assert!(entry.parsed.is_none());
        }

        // 4: server reported in errFileIDs.
        assert!(batch.unavailable.contains(&4));
        assert!(!batch.found.contains_key(&4));

        // 5: genuinely missing remotely (pendingIndexFileIDs), so neither found
        // nor unavailable and remains eligible for indexing.
        assert!(!batch.found.contains_key(&5));
        assert!(!batch.unavailable.contains(&5));
    }
}
