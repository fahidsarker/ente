//! Putting encrypted bytes into object storage through presigned URLs: one
//! request for small files, parts of 20 MB for larger ones.

use std::{
    io::{self, Read, Write},
    time::Duration,
};

use ente_core::{
    Session, b64,
    http::{self, Http, RetryProfile},
    io::Md5Writer,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::json;

use crate::{
    encrypt::EncryptingReader,
    error::{Error, blocking},
};

/// Encryption chunks in a multipart upload's part. Files with fewer are
/// uploaded with a single request.
const CHUNKS_PER_PART: u64 = 5;

/// How long object storage gets to answer, not counting the time to send.
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(60);

/// How long object storage gets to assemble a file from its parts.
const COMPLETE_TIMEOUT: Duration = Duration::from_secs(5 * 60);

/// The slowest connection waited for, in bytes per second.
const MIN_SPEED: u64 = 16 * 1024;

/// Told, each time object storage accepts a request for an object, how many of
/// its bytes it holds so far and how many there are in all.
pub type Progress<'a> = &'a (dyn Fn(u64, u64) + Sync);

/// An object as `POST /files` refers to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UploadedObject {
    pub object_key: String,
    pub size: u64,
}

/// Bytes to send, with their `Content-MD5`.
struct Payload {
    bytes: Vec<u8>,
    md5: String,
}

impl Payload {
    fn new(bytes: Vec<u8>) -> io::Result<Self> {
        let mut writer = Md5Writer::new(io::sink());
        writer.write_all(&bytes)?;
        let md5 = b64::encode(&writer.finalize().1);
        Ok(Self { bytes, md5 })
    }
}

/// Uploads a small object, such as a thumbnail.
pub async fn upload_bytes(
    session: &Session,
    storage: &Http,
    bytes: Vec<u8>,
) -> Result<UploadedObject, Error> {
    upload_single(session, storage, Payload::new(bytes)?).await
}

/// Uploads everything `file` yields, holding at most one part of it, and
/// tells `progress` as parts are accepted.
pub async fn upload_file<R: Read + Send + 'static>(
    session: &Session,
    storage: &Http,
    file: EncryptingReader<R>,
    progress: Option<Progress<'_>>,
) -> Result<UploadedObject, Error> {
    if file.chunk_count() < CHUNKS_PER_PART {
        let (_, payload) = next_part(file).await?;
        let uploaded = upload_single(session, storage, payload).await?;
        if let Some(progress) = progress {
            progress(uploaded.size, uploaded.size);
        }
        Ok(uploaded)
    } else {
        upload_multipart(session, storage, file, progress).await
    }
}

async fn upload_single(
    session: &Session,
    storage: &Http,
    payload: Payload,
) -> Result<UploadedObject, Error> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Upload {
        url: String,
        object_key: String,
    }
    let upload: Upload = post(
        session,
        "/files/upload-url",
        &json!({"contentLength": payload.bytes.len(), "contentMD5": payload.md5}),
    )
    .await?;
    put(storage, &upload.url, &payload).await?;
    Ok(UploadedObject {
        object_key: upload.object_key,
        size: payload.bytes.len() as u64,
    })
}

async fn upload_multipart<R: Read + Send + 'static>(
    session: &Session,
    storage: &Http,
    mut file: EncryptingReader<R>,
    progress: Option<Progress<'_>>,
) -> Result<UploadedObject, Error> {
    #[derive(Deserialize)]
    struct Upload {
        #[serde(rename = "objectKey")]
        object_key: String,
        #[serde(rename = "partURLs")]
        part_urls: Vec<String>,
        #[serde(rename = "completeURL")]
        complete_url: String,
    }
    let size = file.encrypted_size();
    let upload: Upload = post(
        session,
        "/files/multipart-upload-url",
        // The parts' checksums aren't known yet, so they're only sent along
        // with each part.
        &json!({"contentLength": size, "partLength": part_length(size)}),
    )
    .await?;
    if upload.part_urls.len() as u64 != file.chunk_count().div_ceil(CHUNKS_PER_PART) {
        return Err(Error::InvalidResponse("unexpected number of part URLs"));
    }
    let mut etags = Vec::with_capacity(upload.part_urls.len());
    let mut sent = 0;
    for url in &upload.part_urls {
        let payload;
        (file, payload) = next_part(file).await?;
        etags.push(
            put(storage, url, &payload)
                .await?
                .ok_or(Error::MissingETag)?,
        );
        sent += payload.bytes.len() as u64;
        if let Some(progress) = progress {
            progress(sent, size);
        }
    }
    complete(storage, &upload.complete_url, &etags).await?;
    Ok(UploadedObject {
        object_key: upload.object_key,
        size,
    })
}

fn part_length(encrypted_size: u64) -> u64 {
    const FULL_PART: u64 =
        CHUNKS_PER_PART * ente_core::crypto::stream::DECRYPTION_CHUNK_SIZE as u64;
    encrypted_size.min(FULL_PART)
}

async fn next_part<R: Read + Send + 'static>(
    mut file: EncryptingReader<R>,
) -> Result<(EncryptingReader<R>, Payload), Error> {
    blocking(move || {
        let payload = Payload::new(file.next_chunks(CHUNKS_PER_PART)?)?;
        Ok((file, payload))
    })
    .await
}

/// Posts to the Ente API, retrying with backoff. Only for requests that are
/// safe to repeat.
pub async fn post<T: DeserializeOwned>(
    session: &Session,
    path: &str,
    body: &impl Serialize,
) -> Result<T, Error> {
    http::retry(|| async {
        session
            .api
            .post(path)
            .json(body)
            .send()
            .await?
            .error_for_code()
            .await?
            .json()
            .await
    })
    .await
    .map_err(Error::from_api)
}

/// Puts `payload` at a presigned URL and returns its `ETag`.
async fn put(storage: &Http, url: &str, payload: &Payload) -> Result<Option<String>, Error> {
    let timeout = RESPONSE_TIMEOUT + Duration::from_secs(payload.bytes.len() as u64 / MIN_SPEED);
    let response = http::retry_if(
        RetryProfile::Interactive,
        || async {
            storage
                .put(url)
                .header("Content-MD5", &payload.md5)
                .body(payload.bytes.clone())
                .timeout(timeout)
                .send()
                .await?
                .error_for_status()
        },
        is_storage_retryable,
    )
    .await
    .map_err(Error::Http)?;
    Ok(response
        .headers()
        .get("etag")
        .and_then(|etag| etag.to_str().ok())
        .map(str::to_owned))
}

/// S3 answers 400 to a body that arrived damaged (`BadDigest`) or stalled on
/// the way (`RequestTimeout`), both worth sending again.
fn is_storage_retryable(error: &http::Error) -> bool {
    error.is_retryable() || error.status_code() == Some(400)
}

/// Assembles the uploaded parts into the object.
async fn complete(storage: &Http, url: &str, etags: &[String]) -> Result<(), Error> {
    let body = complete_request(etags);
    http::retry_if(
        RetryProfile::Interactive,
        || async {
            let response = storage
                .post(url)
                .header("Content-Type", "text/xml")
                .body(body.clone().into_bytes())
                .timeout(COMPLETE_TIMEOUT)
                .send()
                .await
                .and_then(http::Response::error_for_status)
                .map_err(Error::Http)?
                .text()
                .await
                .map_err(Error::Http)?;
            // S3 can send the 200 before it's done, and then fail.
            if response.contains("<Error>") {
                return Err(Error::MultipartIncomplete);
            }
            Ok(())
        },
        |error| match error {
            Error::Http(error) => error.is_retryable(),
            error => matches!(error, Error::MultipartIncomplete),
        },
    )
    .await
}

/// S3's `CompleteMultipartUpload` document. ETags are sent back as received,
/// quotes included.
fn complete_request(etags: &[String]) -> String {
    let parts: Vec<String> = etags
        .iter()
        .zip(1..)
        .map(|(etag, number)| {
            format!("<Part><PartNumber>{number}</PartNumber><ETag>{etag}</ETag></Part>")
        })
        .collect();
    format!(
        "<CompleteMultipartUpload>\n{}\n</CompleteMultipartUpload>",
        parts.join("\n")
    )
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    use ente_core::crypto::{
        Key,
        stream::{DECRYPTION_CHUNK_SIZE, ENCRYPTION_CHUNK_SIZE, decrypt_file_data},
    };
    use mockito::{Matcher, Mock, Request, Server, ServerGuard};

    use super::*;
    use crate::{error::Fatal, test_session::test_session};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Whether a PUT's `Content-MD5` is its body's, and it carries no login.
    fn is_sound_put(request: &Request) -> bool {
        let sent = request
            .body()
            .ok()
            .and_then(|body| Payload::new(body.clone()).ok());
        let header = request.header("content-md5");
        sent.is_some_and(|sent| header == [sent.md5.as_str()])
            && !request.has_header("x-auth-token")
    }

    fn put_mock(server: &mut ServerGuard, path: &str) -> Mock {
        server.mock("PUT", path).match_request(is_sound_put)
    }

    fn single_url_mock(server: &mut ServerGuard) -> Mock {
        let body = json!({"url": format!("{}/bucket/one", server.url()), "objectKey": "1/one"});
        server
            .mock("POST", "/files/upload-url")
            .with_body(body.to_string())
    }

    fn file(size: usize, key: &Key) -> Result<EncryptingReader<io::Cursor<Vec<u8>>>, Error> {
        EncryptingReader::new(io::Cursor::new(vec![7; size]), size as u64, None, key)
    }

    #[tokio::test]
    async fn small_files_take_one_request() -> TestResult {
        let mut server = Server::new_async().await;
        let session = test_session(server.url())?;
        let key = Key::generate();
        let file = file(4 * ENCRYPTION_CHUNK_SIZE, &key)?;
        let size = 4 * DECRYPTION_CHUNK_SIZE;
        let header = file.header();
        let url = single_url_mock(&mut server)
            .match_body(Matcher::PartialJson(json!({"contentLength": size})))
            .create_async()
            .await;
        let put = server
            .mock("PUT", "/bucket/one")
            .match_request(move |request| {
                is_sound_put(request)
                    && request
                        .body()
                        .is_ok_and(|body| decrypt_file_data(body, &header, &key).is_ok())
            })
            .create_async()
            .await;

        let reports = Mutex::new(Vec::new());
        let progress = |sent, of| reports.lock().unwrap().push((sent, of));
        let storage = Http::for_uploads()?;
        let uploaded = upload_file(&session, &storage, file, Some(&progress)).await?;

        assert_eq!(uploaded.object_key, "1/one");
        assert_eq!(uploaded.size, size as u64);
        assert_eq!(*reports.lock().unwrap(), [(size as u64, size as u64)]);
        url.assert_async().await;
        put.assert_async().await;
        Ok(())
    }

    async fn multipart_mocks(server: &mut ServerGuard, parts: usize) -> Mock {
        let origin = server.url();
        let urls: Vec<String> = (1..=parts)
            .map(|part| format!("{origin}/bucket/part{part}"))
            .collect();
        server
            .mock("POST", "/files/multipart-upload-url")
            .match_body(Matcher::Json(json!({
                "contentLength": 5 * DECRYPTION_CHUNK_SIZE + 1 + 17,
                "partLength": 5 * DECRYPTION_CHUNK_SIZE,
            })))
            .with_body(
                json!({
                    "objectKey": "1/many",
                    "partURLs": urls,
                    "completeURL": format!("{origin}/bucket/complete"),
                })
                .to_string(),
            )
            .create_async()
            .await
    }

    #[tokio::test]
    async fn large_files_go_in_parts() -> TestResult {
        let mut server = Server::new_async().await;
        let session = test_session(server.url())?;
        let url = multipart_mocks(&mut server, 2).await;
        let mut puts = Vec::new();
        for (path, etag, size) in [
            ("/bucket/part1", "\"a\"", 5 * DECRYPTION_CHUNK_SIZE),
            ("/bucket/part2", "\"b\"", 18),
        ] {
            puts.push(
                put_mock(&mut server, path)
                    .match_header("content-length", size.to_string().as_str())
                    .with_header("etag", etag)
                    .create_async()
                    .await,
            );
        }
        let complete = server
            .mock("POST", "/bucket/complete")
            .match_body(
                "<CompleteMultipartUpload>\n\
                 <Part><PartNumber>1</PartNumber><ETag>\"a\"</ETag></Part>\n\
                 <Part><PartNumber>2</PartNumber><ETag>\"b\"</ETag></Part>\n\
                 </CompleteMultipartUpload>",
            )
            .create_async()
            .await;

        let file = file(5 * ENCRYPTION_CHUNK_SIZE + 1, &Key::generate())?;
        let reports = Mutex::new(Vec::new());
        let progress = |sent, of| reports.lock().unwrap().push((sent, of));
        let storage = Http::for_uploads()?;
        let uploaded = upload_file(&session, &storage, file, Some(&progress)).await?;

        let size = 5 * DECRYPTION_CHUNK_SIZE as u64 + 18;
        assert_eq!(uploaded.object_key, "1/many");
        assert_eq!(uploaded.size, size);
        let first = 5 * DECRYPTION_CHUNK_SIZE as u64;
        assert_eq!(*reports.lock().unwrap(), [(first, size), (size, size)]);
        url.assert_async().await;
        for put in puts {
            put.assert_async().await;
        }
        complete.assert_async().await;
        Ok(())
    }

    #[tokio::test]
    async fn multipart_needs_etags_and_the_right_parts() -> TestResult {
        let mut server = Server::new_async().await;
        let session = test_session(server.url())?;
        let storage = Http::for_uploads()?;
        let key = Key::generate();
        let file = || file(5 * ENCRYPTION_CHUNK_SIZE + 1, &key);
        let _put = put_mock(&mut server, "/bucket/part1").create_async().await;

        let url = multipart_mocks(&mut server, 2).await;
        let error = upload_file(&session, &storage, file()?, None).await;
        assert!(matches!(error, Err(Error::MissingETag)));
        url.remove_async().await;

        let _url = multipart_mocks(&mut server, 1).await;
        let error = upload_file(&session, &storage, file()?, None).await;
        assert!(matches!(error, Err(Error::InvalidResponse(_))));
        Ok(())
    }

    #[tokio::test]
    async fn account_errors_come_from_the_api_only() -> TestResult {
        let mut server = Server::new_async().await;
        let session = test_session(server.url())?;
        let storage = Http::for_uploads()?;
        for (status, fatal) in [
            (401, Some(Fatal::SessionExpired)),
            (402, Some(Fatal::SubscriptionExpired)),
            (426, Some(Fatal::StorageFull)),
            (413, None),
        ] {
            let url = server
                .mock("POST", "/files/upload-url")
                .with_status(status)
                .expect(1)
                .create_async()
                .await;
            match upload_bytes(&session, &storage, vec![1]).await {
                Err(Error::Fatal(error)) => assert_eq!(Some(error), fatal),
                Err(Error::LargerThanAvailableStorage) => assert_eq!(status, 413),
                other => panic!("{status}: {other:?}"),
            }
            url.assert_async().await;
            url.remove_async().await;
        }

        let _url = single_url_mock(&mut server).create_async().await;
        let _put = put_mock(&mut server, "/bucket/one")
            .with_status(401)
            .create_async()
            .await;
        let error = upload_bytes(&session, &storage, vec![1]).await;
        assert!(matches!(error, Err(Error::Http(_))));
        Ok(())
    }

    #[tokio::test]
    async fn failed_requests_are_retried() -> TestResult {
        let mut server = Server::new_async().await;
        let session = test_session(server.url())?;
        let storage = Http::for_uploads()?;

        let _url = single_url_mock(&mut server).create_async().await;
        let damaged = AtomicUsize::new(0);
        let put = put_mock(&mut server, "/bucket/one")
            .with_status_code_from_request(move |_| match damaged.fetch_add(1, Ordering::SeqCst) {
                0 => 400,
                _ => 200,
            })
            .expect(2)
            .create_async()
            .await;
        let late_failure = AtomicUsize::new(0);
        let complete_mock = server
            .mock("POST", "/bucket/complete")
            .with_body_from_request(move |_| match late_failure.fetch_add(1, Ordering::SeqCst) {
                0 => "<Error><Code>InternalError</Code></Error>".into(),
                _ => "<CompleteMultipartUploadResult/>".into(),
            })
            .expect(2)
            .create_async()
            .await;

        let complete_url = format!("{}/bucket/complete", server.url());
        let etags = ["\"a\"".to_owned()];
        let (uploaded, completed) = tokio::join!(
            upload_bytes(&session, &storage, vec![1]),
            complete(&storage, &complete_url, &etags),
        );

        assert_eq!(uploaded?.size, 1);
        completed?;
        put.assert_async().await;
        complete_mock.assert_async().await;
        Ok(())
    }
}
