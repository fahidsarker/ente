//! Changing fields of a file's public magic metadata (its caption, edited
//! name, location and so on), keeping every field other clients wrote.

use ente_collections::client::{self as collections, EncryptedMetadata};
use ente_core::crypto::{self, Key, blob};
use ente_core::{Session, b64, http};
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::files::RemoteFile;

/// Pages of an album's changes [`reload`] reads looking for a file.
const RELOAD_PAGES: usize = 4;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Http(#[from] http::Error),
    /// The metadata changed on the server since it was read.
    #[error("the public metadata of file {0} changed meanwhile")]
    Conflict(i64),
    #[error("the public metadata of file {0} is not a JSON object")]
    NotAnObject(i64),
    #[error("the public metadata of file {0} has no version")]
    NoVersion(i64),
    #[error("the public metadata of file {0} is not decrypted")]
    NotDecrypted(i64),
    #[error(transparent)]
    Crypto(#[from] crypto::Error),
    #[error(transparent)]
    Base64(#[from] b64::DecodeError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Collections(#[from] ente_collections::Error),
}

impl Error {
    /// The server's answer or the network failure, when that is what failed.
    pub fn http(&self) -> Option<&http::Error> {
        match self {
            Self::Http(error) | Self::Collections(ente_collections::Error::Http(error)) => {
                Some(error)
            }
            _ => None,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// The encrypted magic metadata the server stores, as clients send it.
#[derive(Clone, Debug, Serialize)]
pub struct MagicMetadata {
    pub version: i64,
    pub count: usize,
    pub data: String,
    pub header: String,
}

impl MagicMetadata {
    /// Encrypts `fields` with the file `key`, for the server's `version`.
    pub fn seal(
        fields: &Map<String, Value>,
        version: i64,
        key: &Key,
    ) -> std::result::Result<Self, crypto::Error> {
        let encrypted = blob::encrypt_json(fields, key)?;
        Ok(Self {
            version,
            count: fields.len(),
            data: b64::encode(&encrypted.encrypted_data),
            header: b64::encode(encrypted.decryption_header.as_bytes()),
        })
    }
}

/// A file's public metadata as last synced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Current {
    /// An album the file is in, to [`reload`] it from.
    pub collection_id: i64,
    /// When the file last changed in that album.
    pub updated_at: i64,
    /// The server's version, which an update has to name; `None` when the
    /// file has no public metadata yet.
    pub version: Option<i64>,
    pub fields: Map<String, Value>,
}

impl Current {
    /// Reads `remote`'s public metadata from its `decrypted` JSON.
    pub fn read(remote: &RemoteFile, decrypted: Option<&[u8]>) -> Result<Self> {
        let (version, fields) = match (&remote.pub_magic_metadata, decrypted) {
            (None, _) => (None, Map::new()),
            (Some(_), None) => return Err(Error::NotDecrypted(remote.id)),
            (Some(metadata), Some(decrypted)) => {
                let version = version(metadata).ok_or(Error::NoVersion(remote.id))?;
                match serde_json::from_slice(decrypted)? {
                    Value::Object(fields) => (Some(version), fields),
                    _ => return Err(Error::NotAnObject(remote.id)),
                }
            }
        };
        Ok(Self {
            collection_id: remote.collection_id,
            updated_at: remote.updation_time,
            version,
            fields,
        })
    }

    /// Decrypts and reads `remote`'s public metadata with the file `key`.
    pub fn open(remote: &RemoteFile, key: &Key) -> Result<Self> {
        let decrypted = remote
            .pub_magic_metadata
            .as_ref()
            .map(|metadata| metadata.decrypt(key))
            .transpose()?;
        Self::read(remote, decrypted.as_deref())
    }

    /// The caption, also when a client stored it as a number.
    pub fn caption(&self) -> Option<String> {
        match self.fields.get("caption")? {
            Value::String(caption) => Some(caption.clone()),
            Value::Number(number) => Some(number.to_string()),
            _ => None,
        }
    }
}

fn version(metadata: &EncryptedMetadata) -> Option<i64> {
    metadata.extra.get("version")?.as_i64()
}

/// Sets `updates` on top of the `current` fields of file `file_id` and saves
/// them, encrypted with its `key`. [`Error::Conflict`] when another client
/// changed them since `current` was read.
pub async fn update(
    session: &Session,
    file_id: i64,
    key: &Key,
    current: &Current,
    updates: Map<String, Value>,
) -> Result<()> {
    let mut fields = current.fields.clone();
    fields.extend(updates);
    let metadata = MagicMetadata::seal(&fields, current.version.unwrap_or(1), key)?;
    let result = session
        .api
        .put("/files/public-magic-metadata")
        .json(&json!({"metadataList": [{"id": file_id, "magicMetadata": metadata}]}))
        .send()
        .await?
        .error_for_code()
        .await;
    match result {
        Ok(_) => Ok(()),
        Err(error) if error.status_code() == Some(409) => Err(Error::Conflict(file_id)),
        Err(error) => Err(error.into()),
    }
}

/// Reads file `file_id`'s public metadata again from the server, from the
/// album changes after `current`. `None` when it isn't in that album
/// anymore, or changed too far back in a busy album.
pub async fn reload(
    session: &Session,
    file_id: i64,
    key: &Key,
    current: &Current,
) -> Result<Option<Current>> {
    let mut pages = collections::file_pages(session, current.collection_id, current.updated_at);
    let mut latest = None;
    for _ in 0..RELOAD_PAGES {
        let Some(page) = pages.next().await? else {
            break;
        };
        if let Some(file) = page.files.into_iter().rev().find(|file| file.id == file_id) {
            latest = Some(file);
        }
        if !page.has_more {
            break;
        }
    }
    match latest {
        Some(file) if !file.is_deleted() => Current::open(&file, key).map(Some),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use ente_core::crypto::{Header, SecretKey};
    use ente_core::http::{ApiConfig, Auth};
    use mockito::{Matcher, Server};

    use super::*;

    fn session(origin: String) -> Session {
        Session::new(
            ApiConfig {
                origin,
                client_package: Some("io.ente.photos".into()),
                client_version: None,
                user_agent: Some("ente-photos-tests".into()),
                auth: Some(Auth::User("token".into())),
            },
            1,
            Key::generate(),
            Key::generate(),
            SecretKey::generate(),
            None,
        )
        .unwrap()
    }

    fn sealed(fields: &Value, version: i64, key: &Key) -> Value {
        let encrypted = blob::encrypt_json(fields, key).unwrap();
        json!({
            "version": version,
            "count": fields.as_object().unwrap().len(),
            "data": b64::encode(&encrypted.encrypted_data),
            "header": b64::encode(encrypted.decryption_header.as_bytes()),
        })
    }

    fn remote(id: i64, updated_at: i64, metadata: Option<Value>) -> RemoteFile {
        serde_json::from_value(json!({
            "id": id,
            "collectionID": 3,
            "ownerID": 1,
            "encryptedKey": "",
            "keyDecryptionNonce": "",
            "file": {"decryptionHeader": ""},
            "metadata": {"decryptionHeader": ""},
            "isDeleted": false,
            "updationTime": updated_at,
            "pubMagicMetadata": metadata,
        }))
        .unwrap()
    }

    fn opened(sent: &Value, key: &Key) -> Value {
        let metadata = &sent["metadataList"][0]["magicMetadata"];
        let decrypted = blob::decrypt(
            &b64::decode(metadata["data"].as_str().unwrap()).unwrap(),
            &Header::try_from_slice(&b64::decode(metadata["header"].as_str().unwrap()).unwrap())
                .unwrap(),
            key,
        )
        .unwrap();
        serde_json::from_slice(&decrypted).unwrap()
    }

    #[test]
    fn current_reads_the_version_fields_and_caption() {
        let key = Key::generate();
        let fields = json!({"caption": 42, "editedName": "a.jpg", "future": [1]});
        let current = Current::open(&remote(7, 900, Some(sealed(&fields, 4, &key))), &key).unwrap();
        assert_eq!(current.collection_id, 3);
        assert_eq!(current.updated_at, 900);
        assert_eq!(current.version, Some(4));
        assert_eq!(Value::Object(current.fields.clone()), fields);
        assert_eq!(current.caption().as_deref(), Some("42"));

        let empty = Current::open(&remote(7, 900, None), &key).unwrap();
        assert_eq!(empty.version, None);
        assert!(empty.fields.is_empty());
        assert_eq!(empty.caption(), None);

        let not_object = sealed(&json!({}), 2, &key);
        let file = remote(7, 900, Some(not_object));
        assert!(matches!(
            Current::read(&file, Some(b"[1]")),
            Err(Error::NotAnObject(7))
        ));
        assert!(matches!(
            Current::read(&file, None),
            Err(Error::NotDecrypted(7))
        ));
    }

    #[tokio::test]
    async fn update_keeps_every_field_and_names_the_version() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let key = Key::generate();
        let fields = json!({"editedName": "beach.jpg", "lat": 12.5, "long": -3.25, "madeUp": {"x": [1, null]}});
        let current = Current::open(&remote(7, 900, Some(sealed(&fields, 5, &key))), &key).unwrap();
        let body = Arc::new(Mutex::new(Value::Null));
        let captured = Arc::clone(&body);
        let put = server
            .mock("PUT", "/files/public-magic-metadata")
            .match_body(Matcher::PartialJson(
                json!({"metadataList": [{"id": 7, "magicMetadata": {"version": 5, "count": 5}}]}),
            ))
            .with_body_from_request(move |request| {
                *captured.lock().unwrap() =
                    serde_json::from_slice(request.body().unwrap()).unwrap();
                Vec::new()
            })
            .expect(1)
            .create_async()
            .await;

        let mut updates = Map::new();
        updates.insert("caption".into(), "Trip".into());
        update(&session, 7, &key, &current, updates).await.unwrap();

        put.assert_async().await;
        let mut expected = fields;
        expected["caption"] = "Trip".into();
        assert_eq!(opened(&body.lock().unwrap(), &key), expected);
    }

    #[tokio::test]
    async fn update_starts_at_version_one_and_reports_conflicts() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let key = Key::generate();
        let current = Current::open(&remote(7, 900, None), &key).unwrap();
        let first = server
            .mock("PUT", "/files/public-magic-metadata")
            .match_body(Matcher::PartialJson(
                json!({"metadataList": [{"id": 7, "magicMetadata": {"version": 1, "count": 1}}]}),
            ))
            .with_status(409)
            .expect(1)
            .create_async()
            .await;

        let mut updates = Map::new();
        updates.insert("caption".into(), "Trip".into());
        let error = update(&session, 7, &key, &current, updates)
            .await
            .unwrap_err();

        first.assert_async().await;
        assert!(matches!(error, Error::Conflict(7)), "{error}");
    }

    #[tokio::test]
    async fn reload_reads_the_newest_record_after_the_synced_one() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let key = Key::generate();
        let synced = Current::open(&remote(7, 900, None), &key).unwrap();
        let newer = sealed(&json!({"caption": "Edited"}), 2, &key);
        let diff = server
            .mock("GET", "/collections/v2/diff")
            .match_query(Matcher::AllOf(vec![
                Matcher::UrlEncoded("collectionID".into(), "3".into()),
                Matcher::UrlEncoded("sinceTime".into(), "900".into()),
            ]))
            .with_body(
                json!({
                    "diff": [
                        serde_json::to_value(remote(8, 950, None)).unwrap(),
                        serde_json::to_value(remote(7, 960, Some(newer))).unwrap(),
                    ],
                    "hasMore": false,
                })
                .to_string(),
            )
            .expect(1)
            .create_async()
            .await;

        let reloaded = reload(&session, 7, &key, &synced).await.unwrap().unwrap();

        diff.assert_async().await;
        assert_eq!(reloaded.version, Some(2));
        assert_eq!(reloaded.updated_at, 960);
        assert_eq!(reloaded.caption().as_deref(), Some("Edited"));
        assert_eq!(reload(&session, 9, &key, &synced).await.unwrap(), None);
    }
}
