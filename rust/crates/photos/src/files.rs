use std::time::Duration;

use ente_core::Session;
use ente_core::{
    b64,
    crypto::{self, Header, Key, blob},
    http,
};
use serde::Deserialize;

use crate::{
    collections::Visibility,
    source::{self, Documents, MetadataError},
};

pub use ente_collections::client::File as RemoteFile;

#[derive(Debug)]
pub struct File {
    pub id: i64,
    pub owner_id: i64,
    pub updated_at_micros: i64,
    pub name: String,
    pub kind: Kind,
    pub created_at_micros: i64,
    pub modified_at_micros: Option<i64>,
    pub location: Option<Location>,
    pub caption: Option<String>,
    pub edited_name: Option<String>,
    pub edited_time: Option<i64>,
    pub hash: Option<String>,
    pub date_time: Option<String>,
    pub offset_time: Option<String>,
    pub duration_seconds: Option<u64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub size: Option<u64>,
    pub visibility: Option<Visibility>,
    pub key: Key,
    pub header: Header,
    pub thumbnail_header: Option<Header>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Image,
    Video,
    LivePhoto,
    Unknown,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::LivePhoto => "livephoto",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug)]
pub struct Location {
    pub latitude: f64,
    pub longitude: f64,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Http(#[from] http::Error),
    #[error(
        "HTTP 404 at /files/download/v3/{0}\nFile downloads require the v3 API. Update your Ente server or check its proxy configuration."
    )]
    DownloadApiUnavailable(i64),
    #[error("file {0} has no thumbnail decryption header")]
    MissingThumbnailHeader(i64),
    #[error("download for file {id} stalled for {timeout:?}")]
    Stalled { id: i64, timeout: Duration },
    #[error(transparent)]
    Crypto(#[from] crypto::Error),
    #[error(transparent)]
    Base64(#[from] b64::DecodeError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Collections(#[from] ente_collections::Error),
    #[error(transparent)]
    Metadata(#[from] MetadataError),
}

impl Error {
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Http(error) => error.is_retryable(),
            Self::Stalled { .. } => true,
            _ => false,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Default)]
pub struct DownloadOptions<'a> {
    pub http: Option<&'a http::Http>,
    pub no_progress_timeout: Option<Duration>,
}

#[cfg(not(target_arch = "wasm32"))]
pub async fn download<W: std::io::Write>(
    session: &Session,
    id: i64,
    key: &Key,
    header: &Header,
    output: impl FnMut() -> std::io::Result<W>,
) -> Result<W, Error> {
    download_with_options(session, id, key, header, DownloadOptions::default(), output).await
}

#[cfg(not(target_arch = "wasm32"))]
pub async fn download_with_options<W: std::io::Write>(
    session: &Session,
    id: i64,
    key: &Key,
    header: &Header,
    options: DownloadOptions<'_>,
    output: impl FnMut() -> std::io::Result<W>,
) -> Result<W, Error> {
    download_object(
        session,
        DownloadTarget::File,
        id,
        key,
        header,
        options,
        output,
    )
    .await
}

#[cfg(not(target_arch = "wasm32"))]
pub async fn download_thumbnail<W: std::io::Write>(
    session: &Session,
    id: i64,
    key: &Key,
    header: &Header,
    options: DownloadOptions<'_>,
    output: impl FnMut() -> std::io::Result<W>,
) -> Result<W, Error> {
    download_object(
        session,
        DownloadTarget::Thumbnail,
        id,
        key,
        header,
        options,
        output,
    )
    .await
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
enum DownloadTarget {
    File,
    Thumbnail,
}

#[cfg(not(target_arch = "wasm32"))]
async fn download_object<W: std::io::Write>(
    session: &Session,
    target: DownloadTarget,
    id: i64,
    key: &Key,
    header: &Header,
    options: DownloadOptions<'_>,
    mut output: impl FnMut() -> std::io::Result<W>,
) -> Result<W, Error> {
    http::retry_if(
        http::RetryProfile::Background,
        || {
            let output = output();
            async move { download_once(session, target, id, key, header, options, output?).await }
        },
        Error::is_retryable,
    )
    .await
}

#[cfg(not(target_arch = "wasm32"))]
async fn download_once<W: std::io::Write>(
    session: &Session,
    target: DownloadTarget,
    id: i64,
    key: &Key,
    header: &Header,
    options: DownloadOptions<'_>,
    output: W,
) -> Result<W, Error> {
    use ente_core::crypto::stream::DecryptingWriter;
    use futures_util::StreamExt;
    use tokio::time::{Instant, timeout, timeout_at};

    let path = match target {
        DownloadTarget::File => format!("/files/download/v3/{id}"),
        DownloadTarget::Thumbnail => format!("/files/preview/v2/{id}"),
    };
    let lookup = async {
        let response = session.api.get(&path).send().await?;
        if matches!(target, DownloadTarget::File) && response.status() == 404 {
            return Err(Error::DownloadApiUnavailable(id));
        }
        Ok(response
            .error_for_code()
            .await?
            .json::<DownloadUrl>()
            .await?)
    };
    let signed = match options.no_progress_timeout {
        Some(limit) => timeout(limit, lookup)
            .await
            .map_err(|_| Error::Stalled { id, timeout: limit })??,
        None => lookup.await?,
    };
    let request = options
        .http
        .unwrap_or_else(|| session.api.http())
        .get(&signed.url)
        .send();
    let response = match options.no_progress_timeout {
        Some(limit) => timeout(limit, request)
            .await
            .map_err(|_| Error::Stalled { id, timeout: limit })??,
        None => request.await?,
    }
    .error_for_status()?;
    let mut body = std::pin::pin!(response.bytes_stream());
    let mut decryptor = DecryptingWriter::new(header, key, output);
    let mut deadline = options
        .no_progress_timeout
        .map(|limit| Instant::now() + limit);
    loop {
        let next = match (options.no_progress_timeout, deadline) {
            (Some(limit), Some(at)) => timeout_at(at, body.next())
                .await
                .map_err(|_| Error::Stalled { id, timeout: limit })?,
            _ => body.next().await,
        };
        let Some(chunk) = next else { break };
        let chunk = chunk?;
        if !chunk.is_empty() {
            if let Some(limit) = options.no_progress_timeout {
                deadline = Some(Instant::now() + limit);
            }
            decryptor.write(&chunk)?;
        }
    }
    Ok(decryptor.finish()?)
}

pub fn thumbnail_header(remote: &RemoteFile) -> Result<Header, Error> {
    let encoded = remote
        .extra
        .get("thumbnail")
        .and_then(|thumbnail| thumbnail.get("decryptionHeader"))
        .and_then(serde_json::Value::as_str)
        .filter(|encoded| !encoded.is_empty())
        .ok_or(Error::MissingThumbnailHeader(remote.id))?;
    Ok(Header::try_from_slice(&b64::decode(encoded)?)?)
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Deserialize)]
struct DownloadUrl {
    url: String,
}

pub fn decrypt(remote: &RemoteFile, collection_key: &Key) -> Result<(Key, Documents), Error> {
    let key = remote.open_key(collection_key)?;
    let documents = Documents {
        original: blob::decrypt(
            &b64::decode(remote.metadata.encrypted_data.as_deref().unwrap_or(""))?,
            &Header::try_from_slice(&b64::decode(&remote.metadata.decryption_header)?)?,
            &key,
        )?,
        public: remote
            .pub_magic_metadata
            .as_ref()
            .map(|m| m.decrypt(&key))
            .transpose()?,
        private: remote
            .magic_metadata
            .as_ref()
            .map(|m| m.decrypt(&key))
            .transpose()?,
        shared: None,
    };
    Ok((key, documents))
}

pub struct PendingFile {
    pub remote: RemoteFile,
    pub key: Key,
    pub documents: Documents,
    pub metadata: serde_json::Value,
    pub private_metadata: Option<serde_json::Value>,
    pub public_metadata: Option<serde_json::Value>,
}

pub struct PendingFiles {
    pub files: Vec<PendingFile>,
    pub unreadable: Vec<i64>,
}

pub async fn pending(
    session: &Session,
    collection_id: i64,
    collection_key: &Key,
) -> Result<PendingFiles, Error> {
    let remotes = ente_collections::client::pending_files(session, collection_id).await?;
    let mut pending = PendingFiles {
        files: Vec::with_capacity(remotes.len()),
        unreadable: Vec::new(),
    };
    for remote in remotes {
        let id = remote.id;
        match open_pending(remote, collection_key) {
            Ok(file) => pending.files.push(file),
            Err(_) => pending.unreadable.push(id),
        }
    }
    Ok(pending)
}

fn open_pending(remote: RemoteFile, collection_key: &Key) -> Result<PendingFile, Error> {
    let (key, documents) = decrypt(&remote, collection_key)?;
    Ok(PendingFile {
        metadata: source::parse(&documents.original, "invalid original file metadata")?,
        private_metadata: documents
            .private
            .as_deref()
            .map(|bytes| source::parse(bytes, "invalid private file metadata"))
            .transpose()?,
        public_metadata: documents
            .public
            .as_deref()
            .map(|bytes| source::parse(bytes, "invalid public file metadata"))
            .transpose()?,
        remote,
        key,
        documents,
    })
}

pub fn interpret(
    remote: &RemoteFile,
    key: &Key,
    documents: &Documents,
    user_id: i64,
) -> Result<File, Error> {
    let metadata: Metadata = source::parse(&documents.original, "invalid original file metadata")?;
    let public: PublicMetadata =
        source::optional(documents.public.as_deref(), "invalid public file metadata")?;
    let private: PrivateMetadata = source::optional(
        documents.private.as_deref(),
        "invalid private file metadata",
    )?;
    let kind = match metadata.file_type {
        Some(0) => Kind::Image,
        Some(1) => Kind::Video,
        Some(2) => Kind::LivePhoto,
        _ => Kind::Unknown,
    };
    let hash = metadata.hash.filter(|hash| !hash.is_empty()).or_else(|| {
        if kind == Kind::LivePhoto {
            metadata
                .image_hash
                .zip(metadata.video_hash)
                .map(|(image, video)| format!("{image}:{video}"))
        } else {
            None
        }
    });
    let location = public
        .lat
        .zip(public.long)
        .or(metadata.latitude.zip(metadata.longitude))
        .filter(|&(lat, long)| lat != 0.0 || long != 0.0)
        .map(|(latitude, longitude)| Location {
            latitude,
            longitude,
        });
    Ok(File {
        id: remote.id,
        owner_id: remote.owner_id,
        updated_at_micros: remote.updation_time,
        name: public.edited_name.clone().unwrap_or(metadata.title),
        edited_name: public.edited_name,
        edited_time: public.edited_time,
        kind,
        created_at_micros: public.edited_time.unwrap_or(metadata.creation_time),
        modified_at_micros: metadata.modification_time,
        location,
        caption: public.caption.map(|caption| match caption {
            Caption::Text(text) => text,
            Caption::Number(number) => number.to_string(),
        }),
        hash,
        date_time: public.date_time,
        offset_time: public.offset_time,
        duration_seconds: metadata.duration,
        width: public.w,
        height: public.h,
        size: remote
            .extra
            .get("info")
            .and_then(|info| info.get("fileSize"))
            .and_then(serde_json::Value::as_u64),
        visibility: if remote.owner_id == user_id {
            Some(Visibility::from_value(private.visibility)?)
        } else {
            None
        },
        key: Key::from_bytes(*key.as_bytes()),
        header: Header::try_from_slice(&b64::decode(&remote.file.decryption_header)?)?,
        thumbnail_header: thumbnail_header(remote).ok(),
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Metadata {
    title: String,
    file_type: Option<i32>,
    creation_time: i64,
    modification_time: Option<i64>,
    latitude: Option<f64>,
    longitude: Option<f64>,
    hash: Option<String>,
    image_hash: Option<String>,
    video_hash: Option<String>,
    duration: Option<u64>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PublicMetadata {
    edited_name: Option<String>,
    edited_time: Option<i64>,
    date_time: Option<String>,
    offset_time: Option<String>,
    caption: Option<Caption>,
    lat: Option<f64>,
    long: Option<f64>,
    w: Option<u32>,
    h: Option<u32>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Caption {
    Text(String),
    Number(serde_json::Number),
}

#[derive(Default, Deserialize)]
struct PrivateMetadata {
    visibility: Option<u8>,
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    #[cfg(not(target_arch = "wasm32"))]
    use {
        crate::ml_data::tests::session,
        ente_core::http::Http,
        mockito::Server,
        tokio::io::{AsyncReadExt, AsyncWriteExt},
        tokio::net::{TcpListener, TcpStream},
    };

    use super::*;

    fn remote_with_thumbnail(thumbnail: Option<Value>) -> RemoteFile {
        let mut value = json!({
            "id": 42,
            "collectionID": 1,
            "ownerID": 7,
            "encryptedKey": "",
            "keyDecryptionNonce": "",
            "file": { "decryptionHeader": b64::encode(&[1u8; Header::BYTES]) },
            "metadata": { "decryptionHeader": b64::encode(&[2u8; Header::BYTES]) },
            "isDeleted": false,
            "updationTime": 100,
        });
        if let Some(thumbnail) = thumbnail {
            value["thumbnail"] = thumbnail;
        }
        serde_json::from_value(value).unwrap()
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn serve_once<F, Fut>(handler: F) -> (String, tokio::task::JoinHandle<()>)
    where
        F: FnOnce(TcpStream) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = ()> + Send,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/obj", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            handler(socket).await;
        });
        (url, task)
    }

    #[test]
    fn thumbnail_header_extracts_valid_header_and_rejects_missing_or_malformed() {
        let expected = Header::from_bytes([9u8; Header::BYTES]);
        let docs = Documents {
            original: br#"{"title":"clip.mp4","fileType":1,"creationTime":10}"#.to_vec(),
            public: None,
            private: None,
            shared: None,
        };
        let valid = remote_with_thumbnail(Some(
            json!({ "decryptionHeader": b64::encode(expected.as_bytes()) }),
        ));
        assert_eq!(
            thumbnail_header(&valid).unwrap().as_bytes(),
            expected.as_bytes()
        );
        assert_eq!(
            interpret(&valid, &Key::generate(), &docs, 7)
                .unwrap()
                .thumbnail_header
                .unwrap()
                .as_bytes(),
            expected.as_bytes()
        );

        let missing = remote_with_thumbnail(None);
        assert!(matches!(
            thumbnail_header(&missing),
            Err(Error::MissingThumbnailHeader(42))
        ));
        assert!(
            interpret(&missing, &Key::generate(), &docs, 7)
                .unwrap()
                .thumbnail_header
                .is_none()
        );
        assert!(matches!(
            thumbnail_header(&remote_with_thumbnail(Some(
                json!({"decryptionHeader": ""})
            ))),
            Err(Error::MissingThumbnailHeader(42))
        ));
        assert!(matches!(
            thumbnail_header(&remote_with_thumbnail(Some(
                json!({"decryptionHeader": "!!!"})
            ))),
            Err(Error::Base64(_))
        ));
        assert!(matches!(
            thumbnail_header(&remote_with_thumbnail(Some(
                json!({"decryptionHeader": b64::encode(b"short")})
            ))),
            Err(Error::Crypto(_))
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn download_thumbnail_uses_preview_v2_and_decrypts_stream() {
        let mut api = Server::new_async().await;
        let mut storage = Server::new_async().await;
        let key = Key::generate();
        let encrypted = blob::encrypt(b"video thumbnail jpeg bytes", &key).unwrap();
        let signed = api
            .mock("GET", "/files/preview/v2/42")
            .with_header("content-type", "application/json")
            .with_body(json!({ "url": format!("{}/thumb", storage.url()) }).to_string())
            .expect(1)
            .create_async()
            .await;
        let object = storage
            .mock("GET", "/thumb")
            .with_body(encrypted.encrypted_data)
            .expect(1)
            .create_async()
            .await;

        let http = Http::for_uploads().unwrap();
        let bytes = download_thumbnail(
            &session(api.url()),
            42,
            &key,
            &encrypted.decryption_header,
            DownloadOptions {
                http: Some(&http),
                no_progress_timeout: Some(Duration::from_secs(5)),
            },
            || Ok(Vec::new()),
        )
        .await
        .unwrap();

        signed.assert_async().await;
        object.assert_async().await;
        assert_eq!(bytes, b"video thumbnail jpeg bytes");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn download_watchdog_resets_on_progress_and_fails_when_stalled() {
        let mut api = Server::new_async().await;
        let key = Key::generate();
        let plaintext = b"slow but steady stream payload across multiple chunks";
        let encrypted = blob::encrypt(plaintext, &key).unwrap();
        let ciphertext = encrypted.encrypted_data.clone();
        let session = session(api.url());
        let http = Http::for_uploads().unwrap();

        // 4 chunks spaced 35ms apart exceed the 120ms per-chunk limit in total, but never stall.
        let (steady_url, steady_task) = serve_once(move |mut socket| async move {
            let mut buf = [0u8; 512];
            let _ = socket.read(&mut buf).await;
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                ciphertext.len()
            );
            socket.write_all(header.as_bytes()).await.unwrap();
            for chunk in ciphertext.chunks(ciphertext.len().div_ceil(4).max(1)) {
                tokio::time::sleep(Duration::from_millis(35)).await;
                socket.write_all(chunk).await.unwrap();
                socket.flush().await.unwrap();
            }
        })
        .await;
        let m1 = api
            .mock("GET", "/files/download/v3/10")
            .with_body(json!({ "url": steady_url }).to_string())
            .expect(1)
            .create_async()
            .await;
        let got = download_with_options(
            &session,
            10,
            &key,
            &encrypted.decryption_header,
            DownloadOptions {
                http: Some(&http),
                no_progress_timeout: Some(Duration::from_millis(120)),
            },
            || Ok(Vec::new()),
        )
        .await
        .unwrap();
        steady_task.await.unwrap();
        m1.assert_async().await;
        assert_eq!(got, plaintext);

        // Stalling before headers and mid-body both yield retryable Error::Stalled.
        let (hdr_url, hdr_task) = serve_once(|socket| async move {
            let _keep = socket;
            tokio::time::sleep(Duration::from_secs(5)).await;
        })
        .await;
        let (body_url, body_task) = serve_once(|mut socket| async move {
            let mut buf = [0u8; 512];
            let _ = socket.read(&mut buf).await;
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\nX")
                .await;
            let _ = socket.flush().await;
            tokio::time::sleep(Duration::from_secs(5)).await;
            drop(socket);
        })
        .await;
        for (id, target, path, url) in [
            (11, DownloadTarget::File, "/files/download/v3/11", hdr_url),
            (
                12,
                DownloadTarget::Thumbnail,
                "/files/preview/v2/12",
                body_url,
            ),
        ] {
            let mock = api
                .mock("GET", path)
                .with_body(json!({ "url": url }).to_string())
                .expect(1)
                .create_async()
                .await;
            let err = download_once(
                &session,
                target,
                id,
                &key,
                &encrypted.decryption_header,
                DownloadOptions {
                    http: Some(&http),
                    no_progress_timeout: Some(Duration::from_millis(60)),
                },
                Vec::new(),
            )
            .await
            .unwrap_err();
            mock.assert_async().await;
            assert!(matches!(err, Error::Stalled { id: got, .. } if got == id));
            assert!(err.is_retryable());
        }
        hdr_task.abort();
        body_task.abort();

        // Stalling during the signed-URL lookup also yields retryable Error::Stalled.
        let (api_url, api_task) = serve_once(|socket| async move {
            let _keep = socket;
            tokio::time::sleep(Duration::from_secs(5)).await;
        })
        .await;
        let stalled_api_origin = api_url.trim_end_matches("/obj").to_owned();
        let err = download_once(
            &crate::ml_data::tests::session(stalled_api_origin),
            DownloadTarget::File,
            13,
            &key,
            &encrypted.decryption_header,
            DownloadOptions {
                http: Some(&http),
                no_progress_timeout: Some(Duration::from_millis(60)),
            },
            Vec::new(),
        )
        .await
        .unwrap_err();
        api_task.abort();
        assert!(matches!(err, Error::Stalled { id: 13, .. }));
        assert!(err.is_retryable());
    }
}
