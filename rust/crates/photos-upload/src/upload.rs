//! Uploading one photo, video or Live Photo, as Ente Desktop's `upload` does.

use std::{
    fs::{self, File},
    io::{Cursor, Read},
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use chrono::TimeZone;
use ente_collections::client::{self, FileKey};
use ente_core::{
    Session, b64,
    crypto::{Header, Key, blob, secretbox},
    http::{self, Http, RetryProfile},
};
use serde::{Deserialize, Serialize};

use crate::{
    albums::TargetAlbum,
    encrypt::{EncryptingReader, read_unchanged},
    error::{Error, Fatal, blocking},
    existing::{Match, SharedExistingFiles},
    favorites::Favorites,
    kind::{Classification, MediaKind, classify},
    live::MAX_COMPONENT_SIZE,
    metadata::{self, Assembled, FileType, Source},
    object::{self, UploadedObject},
    takeout::Sidecar,
    thumbnail::{self, Thumbnail},
    video::{self, VideoTools},
};

/// Files this large or larger aren't uploaded.
pub const MAX_FILE_SIZE: u64 = 10 * 1024 * 1024 * 1024;

/// The private magic metadata `visibility` of an archived file.
const ARCHIVED: u8 = 1;

/// A file on disk with its Takeout or immich-go sidecar.
#[derive(Clone, Debug)]
pub struct MediaFile {
    pub path: PathBuf,
    pub sidecar: Option<Sidecar>,
}

impl MediaFile {
    /// The file's name on Ente: the sidecar's, else the name on disk.
    pub fn title(&self) -> Result<&str, Error> {
        match self.sidecar.as_ref().and_then(|s| s.title.as_deref()) {
            Some(title) => Ok(title),
            None => file_name(&self.path),
        }
    }

    /// When the photo or video was taken, in epoch microseconds, for pairing
    /// Live Photos: the sidecar's time, then the embedded one (with dates
    /// without an offset read in `zone`).
    pub fn creation_time<Tz: TimeZone>(
        &self,
        tools: Option<&dyn VideoTools>,
        zone: &Tz,
    ) -> Option<i64> {
        if let Some(time) = self.sidecar.as_ref().and_then(|s| s.creation_time) {
            return Some(time);
        }
        let embedded = match classify(self.path.file_name()?.to_str()?) {
            Classification::Media(MediaKind::Image) => {
                metadata::read_image_metadata(&self.path, zone)
            }
            Classification::Media(MediaKind::Video) => {
                video::probe(tools?, &self.path, zone).map(|info| info.embedded)
            }
            _ => None,
        }?;
        embedded
            .creation_date
            .map(|date| date.timestamp)
            .or(embedded.creation_time)
    }
}

/// What becomes one file on Ente.
#[derive(Clone, Debug)]
pub enum Item {
    File(MediaFile),
    /// Two files paired by [`crate::live::cluster_live_photos`].
    LivePhoto {
        image: MediaFile,
        video: MediaFile,
    },
}

/// How an upload ended. The ID is that of the file now in the album.
#[derive(Debug)]
pub enum Outcome {
    Uploaded {
        file_id: i64,
    },
    /// Uploaded with the black placeholder thumbnail.
    UploadedWithStaticThumbnail {
        file_id: i64,
    },
    /// The album already had the file.
    AlreadyUploaded {
        file_id: i64,
    },
    /// Another album had the file, which is now in this one too.
    AddedToAlbum {
        file_id: i64,
    },
    Unsupported,
    ZeroSize,
    /// [`MAX_FILE_SIZE`] or more.
    TooLarge,
    LargerThanAvailableStorage,
    /// Something on the network hides object storage's response headers.
    Blocked,
    Failed(Error),
    /// The file is in the album, but adding it to Favorites failed.
    NotAddedToFavorites {
        file_id: i64,
        error: Error,
    },
}

/// Where an item goes.
#[derive(Clone, Copy)]
pub struct Destination<'a> {
    pub album: &'a TargetAlbum,
    /// Where favourites go too.
    pub favorites: Option<&'a Favorites>,
    /// Told how much of the item's contents object storage holds so far.
    pub progress: Option<object::Progress<'a>>,
}

/// Uploads `item` to the album, unless the account already has it. A new
/// file whose sidecar says archived is uploaded archived. Once the file is in
/// the album, it's added to Favorites if its sidecar says favourited.
///
/// `storage` comes from [`Http::for_uploads`]. Files uploaded or added are
/// recorded in `existing`. Dates without an offset are read in `zone`. Without
/// `tools`, videos get a placeholder thumbnail and no duration.
pub async fn upload_item<Tz>(
    session: &Session,
    storage: &Http,
    item: Item,
    to: Destination<'_>,
    existing: &SharedExistingFiles,
    tools: Option<Arc<dyn VideoTools>>,
    zone: Tz,
) -> Result<Outcome, Fatal>
where
    Tz: TimeZone + Send + 'static,
{
    let favorites = to.favorites.filter(|_| item.favorited());
    let upload = try_upload_item(session, storage, item, to, existing, tools, zone);
    let (outcome, file) = match upload.await {
        Ok(Done::Skipped(outcome)) => return Ok(outcome),
        Ok(Done::InAlbum(outcome, file_id, key)) => (outcome, Some((file_id, key))),
        Err(error) => (Err(error), None),
    };
    let outcome = match (favorites, file) {
        (Some(favorites), Some((file_id, key))) => {
            match favorites.add(session, file_id, &key).await {
                Ok(()) => outcome,
                Err(Error::Fatal(fatal)) => Err(fatal.into()),
                Err(error) => Ok(Outcome::NotAddedToFavorites { file_id, error }),
            }
        }
        _ => outcome,
    };
    match outcome {
        Ok(outcome) => Ok(outcome),
        Err(Error::Fatal(fatal)) => Err(fatal),
        Err(Error::LargerThanAvailableStorage) => Ok(Outcome::LargerThanAvailableStorage),
        Err(Error::MissingETag) => Ok(Outcome::Blocked),
        Err(error) => Ok(Outcome::Failed(error)),
    }
}

/// How [`try_upload_item`] ended.
enum Done {
    /// With the file, and its key, in the album.
    InAlbum(Result<Outcome, Error>, i64, Key),
    Skipped(Outcome),
}

async fn try_upload_item<Tz>(
    session: &Session,
    storage: &Http,
    item: Item,
    to: Destination<'_>,
    existing: &SharedExistingFiles,
    tools: Option<Arc<dyn VideoTools>>,
    zone: Tz,
) -> Result<Done, Error>
where
    Tz: TimeZone + Send + 'static,
{
    let album = to.album;
    let title = item.main().title()?.to_owned();
    let Some(file_type) = item.file_type()? else {
        return Ok(Done::Skipped(Outcome::Unsupported));
    };

    let (item, details) = blocking(move || {
        let details = Details::read(&item)?;
        Ok((item, details))
    })
    .await?;
    match details.size() {
        0 => return Ok(Done::Skipped(Outcome::ZeroSize)),
        MAX_FILE_SIZE.. => return Ok(Done::Skipped(Outcome::TooLarge)),
        _ => {}
    }

    let (item, hashes) = blocking(move || {
        let hashes = Hashes::read(&item)?;
        Ok((item, hashes))
    })
    .await?;
    let hash = hashes.content_hash();
    let kind = file_type.kind();
    // Held until the file is recorded.
    let _claim = existing.claim(&hash).await;
    let copy = |key: &Key| Key::from_bytes(*key.as_bytes());
    let found = match existing.lock().find(&title, kind, &hash, album.id) {
        Match::InAlbum { file_id, key } => Some((file_id, copy(key), true)),
        Match::Elsewhere { file_id, key } => Some((file_id, copy(key), false)),
        Match::New => None,
    };
    if let Some((file_id, key, in_album)) = found {
        if in_album {
            return Ok(Done::InAlbum(
                Ok(Outcome::AlreadyUploaded { file_id }),
                file_id,
                key,
            ));
        }
        add_to_album(session, album, file_id, &key).await?;
        existing
            .lock()
            .record(album.id, file_id, &title, kind, &hash, &key);
        return Ok(Done::InAlbum(
            Ok(Outcome::AddedToAlbum { file_id }),
            file_id,
            key,
        ));
    }

    let (key, prepared) = blocking(move || {
        let key = Key::generate();
        let prepared = Prepared::new(&item, details, hashes, tools.as_deref(), &zone, &key)?;
        Ok((key, prepared))
    })
    .await?;
    let is_static = prepared.assembled.metadata.has_static_thumbnail;
    let file_id = upload_prepared(session, storage, to, &key, prepared).await?;
    existing
        .lock()
        .record(album.id, file_id, &title, kind, &hash, &key);
    let outcome = if is_static {
        Outcome::UploadedWithStaticThumbnail { file_id }
    } else {
        Outcome::Uploaded { file_id }
    };
    Ok(Done::InAlbum(Ok(outcome), file_id, key))
}

pub(crate) async fn add_to_album(
    session: &Session,
    album: &TargetAlbum,
    file_id: i64,
    key: &Key,
) -> Result<(), Error> {
    let files = [FileKey { id: file_id, key }];
    // Adding a file that's already in the album changes nothing, so this is
    // safe to repeat.
    http::retry_if(
        RetryProfile::Interactive,
        || client::add_files(session, album.id, &album.key, &files),
        |error| matches!(error, ente_collections::Error::Http(error) if error.is_retryable()),
    )
    .await
    .map_err(Error::from_collections)
}

impl Item {
    /// The file that names the item: a Live Photo goes by its image.
    pub fn main(&self) -> &MediaFile {
        match self {
            Self::File(file) => file,
            Self::LivePhoto { image, .. } => image,
        }
    }

    /// Whether its sidecar says it's a favourite.
    pub fn favorited(&self) -> bool {
        self.main().sidecar.as_ref().is_some_and(|s| s.favorited)
    }

    /// Whether its sidecar says it's archived, so that it's uploaded
    /// archived.
    pub fn archived(&self) -> bool {
        self.main().sidecar.as_ref().is_some_and(|s| s.archived)
    }

    fn file_type(&self) -> Result<Option<FileType>, Error> {
        Ok(match self {
            Self::LivePhoto { .. } => Some(FileType::LivePhoto),
            Self::File(file) => match classify(file_name(&file.path)?) {
                Classification::Media(MediaKind::Image) => Some(FileType::Image),
                Classification::Media(MediaKind::Video) => Some(FileType::Video),
                Classification::Sidecar
                | Classification::NonMedia
                | Classification::Unsupported => None,
            },
        })
    }
}

fn file_name(path: &Path) -> Result<&str, Error> {
    path.file_name()
        .and_then(|name| name.to_str())
        .ok_or(Error::FileName)
}

/// What the file system says about an item.
struct Details {
    main_size: u64,
    /// The size of a Live Photo's video.
    video_size: u64,
    modified: i64,
    born: Option<i64>,
}

impl Details {
    fn read(item: &Item) -> Result<Self, Error> {
        let main = fs::metadata(&item.main().path)?;
        let video_size = match item {
            Item::File(_) => 0,
            Item::LivePhoto { video, .. } => {
                let video_size = fs::metadata(&video.path)?.len();
                // Larger files aren't paired, since both halves are held in
                // memory, so one of them has grown since.
                if main.len().max(video_size) > MAX_COMPONENT_SIZE {
                    return Err(Error::Changed);
                }
                video_size
            }
        };
        Ok(Self {
            main_size: main.len(),
            video_size,
            modified: epoch_micros(main.modified()?),
            born: main.created().ok().map(epoch_micros),
        })
    }

    fn size(&self) -> u64 {
        self.main_size + self.video_size
    }
}

/// Epoch microseconds, kept to the millisecond as JavaScript does.
fn epoch_micros(time: SystemTime) -> i64 {
    let micros = |millis: u128| i64::try_from(millis * 1000).unwrap_or(i64::MAX);
    match time.duration_since(UNIX_EPOCH) {
        Ok(after) => micros(after.as_millis()),
        Err(error) => -micros(error.duration().as_millis()),
    }
}

struct Hashes {
    main: String,
    video: Option<String>,
}

impl Hashes {
    fn read(item: &Item) -> Result<Self, Error> {
        Ok(Self {
            main: metadata::hash_file(&item.main().path)?,
            video: match item {
                Item::File(_) => None,
                Item::LivePhoto { video, .. } => Some(metadata::hash_file(&video.path)?),
            },
        })
    }

    /// The hash the file has on Ente.
    fn content_hash(&self) -> String {
        match &self.video {
            None => self.main.clone(),
            Some(video) => metadata::live_photo_hash(&self.main, video),
        }
    }
}

/// An item ready to be encrypted and sent.
struct Prepared {
    assembled: Assembled,
    thumbnail: Thumbnail,
    content: EncryptingReader<Box<dyn Read + Send>>,
    archived: bool,
}

impl Prepared {
    fn new<Tz: TimeZone>(
        item: &Item,
        details: Details,
        hashes: Hashes,
        tools: Option<&dyn VideoTools>,
        zone: &Tz,
        key: &Key,
    ) -> Result<Self, Error> {
        let main = item.main();
        let title = main.title()?;
        let is_video = item.file_type()? == Some(FileType::Video);
        let (embedded, duration, thumbnail) = if is_video {
            let info = tools
                .and_then(|tools| video::probe(tools, &main.path, zone))
                .unwrap_or_default();
            let thumbnail = thumbnail::video_thumbnail(tools, &main.path, info.hdr);
            (Some(info.embedded), info.duration, thumbnail)
        } else {
            let embedded = metadata::read_image_metadata(&main.path, zone);
            (embedded, None, thumbnail::image_thumbnail(&main.path))
        };

        let source = Source {
            file_type: if is_video {
                FileType::Video
            } else {
                FileType::Image
            },
            title,
            hash: &hashes.main,
            modified: details.modified,
            born: details.born,
            sidecar: main.sidecar.as_ref(),
            embedded: embedded.as_ref(),
            duration,
        };
        let mut assembled = metadata::assemble(source, zone, SystemTime::now().into());
        assembled.metadata.has_static_thumbnail = thumbnail.is_placeholder;

        let content = match (item, hashes.video) {
            (Item::LivePhoto { image, video }, Some(video_hash)) => {
                let read = |file: &MediaFile, size, hash: &str| {
                    read_unchanged(File::open(&file.path)?, size, hash)
                };
                let zip = ente_live_photo::encode(
                    title,
                    &read(image, details.main_size, &hashes.main)?,
                    video.title()?,
                    &read(video, details.video_size, &video_hash)?,
                )?;
                assembled = assembled.into_live_photo(&video_hash);
                let size = zip.len() as u64;
                let zip: Box<dyn Read + Send> = Box::new(Cursor::new(zip));
                EncryptingReader::new(zip, size, None, key)?
            }
            (Item::File(_) | Item::LivePhoto { .. }, _) => {
                let file: Box<dyn Read + Send> = Box::new(File::open(&main.path)?);
                EncryptingReader::new(file, details.main_size, Some(hashes.main), key)?
            }
        };
        Ok(Self {
            assembled,
            thumbnail,
            content,
            archived: item.archived(),
        })
    }
}

/// Encrypts and uploads the contents and thumbnail, then creates the file.
/// Returns its ID.
async fn upload_prepared(
    session: &Session,
    storage: &Http,
    to: Destination<'_>,
    key: &Key,
    prepared: Prepared,
) -> Result<i64, Error> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Request {
        #[serde(rename = "collectionID")]
        collection_id: i64,
        encrypted_key: String,
        key_decryption_nonce: String,
        file: Object,
        thumbnail: Object,
        metadata: Metadata,
        #[serde(skip_serializing_if = "Option::is_none")]
        magic_metadata: Option<MagicMetadata>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub_magic_metadata: Option<MagicMetadata>,
    }
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Object {
        object_key: String,
        decryption_header: String,
        size: u64,
    }
    impl Object {
        fn new(uploaded: UploadedObject, header: &Header) -> Self {
            Self {
                object_key: uploaded.object_key,
                decryption_header: b64::encode(header.as_bytes()),
                size: uploaded.size,
            }
        }
    }
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Metadata {
        encrypted_data: String,
        decryption_header: String,
    }
    #[derive(Deserialize)]
    struct Response {
        id: i64,
    }

    let Prepared {
        assembled,
        thumbnail,
        content,
        archived,
    } = prepared;
    let metadata = blob::encrypt_json(&assembled.metadata, key)?;
    let private = archived.then(|| serde_json::json!({ "visibility": ARCHIVED }));
    let magic_metadata = MagicMetadata::new(&private, key)?;
    let pub_magic_metadata = MagicMetadata::new(&assembled.public, key)?;
    let thumbnail = blob::encrypt(&thumbnail.jpeg, key)?;
    let album = to.album;
    let wrapped_key = secretbox::encrypt(key.as_bytes(), &album.key);

    let header = content.header();
    let file = object::upload_file(session, storage, content, to.progress).await?;
    let uploaded_thumbnail =
        object::upload_bytes(session, storage, thumbnail.encrypted_data).await?;
    let request = Request {
        collection_id: album.id,
        encrypted_key: b64::encode(&wrapped_key.encrypted_data),
        key_decryption_nonce: b64::encode(wrapped_key.nonce.as_bytes()),
        file: Object::new(file, &header),
        thumbnail: Object::new(uploaded_thumbnail, &thumbnail.decryption_header),
        metadata: Metadata {
            encrypted_data: b64::encode(&metadata.encrypted_data),
            decryption_header: b64::encode(metadata.decryption_header.as_bytes()),
        },
        magic_metadata,
        pub_magic_metadata,
    };
    // Safe to repeat: the server answers the same objects with the same file.
    let created: Response = object::post(session, "/files", &request).await?;
    if created.id <= 0 {
        return Err(Error::InvalidResponse("created file has an invalid ID"));
    }
    Ok(created.id)
}

#[derive(Serialize)]
struct MagicMetadata {
    version: u8,
    count: usize,
    data: String,
    header: String,
}

impl MagicMetadata {
    /// `None` when `fields` serialize to nothing.
    fn new(fields: &impl Serialize, key: &Key) -> Result<Option<Self>, Error> {
        let fields = serde_json::to_value(fields)?;
        let count = fields.as_object().map_or(0, serde_json::Map::len);
        if count == 0 {
            return Ok(None);
        }
        let encrypted = blob::encrypt_json(&fields, key)?;
        Ok(Some(Self {
            version: 1,
            count,
            data: b64::encode(&encrypted.encrypted_data),
            header: b64::encode(encrypted.decryption_header.as_bytes()),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use chrono::Utc;
    use ente_core::crypto::{Nonce, stream::decrypt_file_data};
    use ente_photos::files::Kind;
    use mockito::{Matcher, Mock, Server, ServerGuard};
    use serde_json::{Value, json};

    use super::*;
    use crate::{
        existing::ExistingFiles,
        test_session::{USER, test_session},
    };

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    const ALBUM: i64 = 5;
    const FAVORITES: i64 = 6;

    struct Fixture {
        server: ServerGuard,
        session: Session,
        storage: Http,
        album: TargetAlbum,
        existing: SharedExistingFiles,
        favorites: Favorites,
        folder: tempfile::TempDir,
        /// Bodies of the uploaded objects, by path.
        objects: Arc<Mutex<HashMap<String, Vec<u8>>>>,
        files: Arc<Mutex<Vec<Value>>>,
    }

    impl Fixture {
        async fn new() -> Result<Self, Box<dyn std::error::Error>> {
            let server = Server::new_async().await;
            Ok(Self {
                session: test_session(server.url())?,
                server,
                storage: Http::for_uploads()?,
                album: TargetAlbum {
                    id: ALBUM,
                    key: Key::generate(),
                },
                existing: SharedExistingFiles::new(ExistingFiles::new(USER)),
                favorites: Favorites::new(
                    Some(&ente_photos::collections::Collection {
                        id: FAVORITES,
                        key: Key::from_bytes([6; 32]),
                        name: "Favorites".into(),
                        kind: ente_photos::collections::Kind::Favorites,
                        visibility: ente_photos::collections::Visibility::Visible,
                        owner_id: USER,
                        has_sharees: false,
                        has_public_link: false,
                        updated_at_micros: 0,
                    }),
                    [],
                ),
                folder: tempfile::tempdir()?,
                objects: Arc::default(),
                files: Arc::default(),
            })
        }

        fn write(&self, name: &str, bytes: &[u8]) -> std::io::Result<MediaFile> {
            let path = self.folder.path().join(name);
            fs::write(&path, bytes)?;
            Ok(MediaFile {
                path,
                sidecar: None,
            })
        }

        async fn upload(&self, item: Item) -> Result<Outcome, Fatal> {
            let to = Destination {
                album: &self.album,
                favorites: Some(&self.favorites),
                progress: None,
            };
            let upload = upload_item(
                &self.session,
                &self.storage,
                item,
                to,
                &self.existing,
                None,
                Utc,
            );
            // The CLI runs uploads as tasks.
            fn sendable<T: Send>(future: T) -> T {
                future
            }
            sendable(upload).await
        }

        /// Accepts uploads, numbering objects and files from 1.
        async fn accept_uploads(&mut self) -> [Mock; 3] {
            let origin = self.server.url();
            let next_object = AtomicUsize::new(1);
            let url = self
                .server
                .mock("POST", "/files/upload-url")
                .with_body_from_request(move |_| {
                    let id = next_object.fetch_add(1, Ordering::SeqCst);
                    json!({"url": format!("{origin}/bucket/{id}"), "objectKey": format!("{id}")})
                        .to_string()
                        .into()
                })
                .expect_at_least(0)
                .create_async()
                .await;
            let objects = self.objects.clone();
            let put = self
                .server
                .mock("PUT", Matcher::Regex("^/bucket/".into()))
                .with_body_from_request(move |request| {
                    let body = request.body().cloned().unwrap();
                    let name = request.path().trim_start_matches("/bucket/").to_owned();
                    objects.lock().unwrap().insert(name, body);
                    Vec::new()
                })
                .expect_at_least(0)
                .create_async()
                .await;
            let files = self.files.clone();
            let create = self
                .server
                .mock("POST", "/files")
                .with_body_from_request(move |request| {
                    let mut files = files.lock().unwrap();
                    files.push(serde_json::from_slice(request.body().unwrap()).unwrap());
                    json!({"id": files.len()}).to_string().into()
                })
                .expect_at_least(0)
                .create_async()
                .await;
            [url, put, create]
        }

        /// The file key, contents, thumbnail and metadata of a created file.
        fn open(&self, index: usize) -> Result<Opened, Box<dyn std::error::Error>> {
            let file = self.files.lock().unwrap()[index].clone();
            let bytes = |value: &Value| b64::decode(value.as_str().unwrap_or_default());
            assert_eq!(file["collectionID"], ALBUM);
            let key = Key::try_from_slice(&secretbox::decrypt(
                &bytes(&file["encryptedKey"])?,
                &Nonce::try_from_slice(&bytes(&file["keyDecryptionNonce"])?)?,
                &self.album.key,
            )?)?;
            let object = |object: &Value| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
                let objects = self.objects.lock().unwrap();
                let name = object["objectKey"].as_str().ok_or("missing object key")?;
                let body = objects.get(name).ok_or("object was not uploaded")?;
                assert_eq!(object["size"], body.len());
                let header = Header::try_from_slice(&bytes(&object["decryptionHeader"])?)?;
                Ok(decrypt_file_data(body, &header, &key)?)
            };
            let document = |data: &Value, header: &Value| -> Result<Value, _> {
                let header = Header::try_from_slice(&bytes(header)?)?;
                let json = blob::decrypt(&bytes(data)?, &header, &key)?;
                Ok::<_, Box<dyn std::error::Error>>(serde_json::from_slice(&json)?)
            };
            let metadata = &file["metadata"];
            let public = &file["pubMagicMetadata"];
            let private = &file["magicMetadata"];
            Ok(Opened {
                contents: object(&file["file"])?,
                thumbnail: object(&file["thumbnail"])?,
                metadata: document(&metadata["encryptedData"], &metadata["decryptionHeader"])?,
                public: if public.is_null() {
                    Value::Null
                } else {
                    assert_eq!(public["version"], 1);
                    let fields = document(&public["data"], &public["header"])?;
                    assert_eq!(public["count"], fields.as_object().unwrap().len());
                    fields
                },
                private: if private.is_null() {
                    Value::Null
                } else {
                    assert_eq!(private["version"], 1);
                    let fields = document(&private["data"], &private["header"])?;
                    assert_eq!(private["count"], fields.as_object().unwrap().len());
                    fields
                },
            })
        }
    }

    struct Opened {
        contents: Vec<u8>,
        thumbnail: Vec<u8>,
        metadata: Value,
        public: Value,
        private: Value,
    }

    fn png() -> Result<Vec<u8>, image::ImageError> {
        let mut png = Cursor::new(Vec::new());
        image::RgbImage::from_pixel(8, 4, image::Rgb([200, 30, 30]))
            .write_to(&mut png, image::ImageFormat::Png)?;
        Ok(png.into_inner())
    }

    struct CreationTag;

    impl VideoTools for CreationTag {
        fn run(&self, _: video::Tool, _: &[std::ffi::OsString]) -> std::io::Result<Vec<u8>> {
            let tags = json!({"creation_time": "2019-05-06T07:08:09Z"});
            Ok(json!({"format": {"tags": tags}}).to_string().into_bytes())
        }
    }

    #[test]
    fn creation_time_comes_from_the_sidecar_then_the_file() {
        let mut video = MediaFile {
            path: "/a/clip.mov".into(),
            sidecar: Some(Sidecar::default()),
        };
        assert_eq!(video.creation_time(None, &Utc), None);
        let tagged = video.creation_time(Some(&CreationTag), &Utc);
        assert_eq!(tagged, Some(1_557_126_489_000_000));
        video.sidecar = Some(Sidecar {
            creation_time: Some(5),
            ..Sidecar::default()
        });
        assert_eq!(video.creation_time(Some(&CreationTag), &Utc), Some(5));
    }

    #[tokio::test]
    async fn uploads_an_image_once() -> TestResult {
        let mut fixture = Fixture::new().await?;
        let _mocks = fixture.accept_uploads().await;
        let png = png()?;
        let mut image = fixture.write("IMG_1.png", &png)?;
        image.sidecar = Some(Sidecar {
            creation_time: Some(1_600_000_000_000_000),
            description: Some("Harbour".into()),
            ..Sidecar::default()
        });

        let outcome = fixture.upload(Item::File(image.clone())).await?;
        assert!(matches!(outcome, Outcome::Uploaded { file_id: 1 }));
        let opened = fixture.open(0)?;
        assert_eq!(opened.contents, png);
        assert_eq!(opened.thumbnail[..2], [0xff, 0xd8]);
        let hash = metadata::hash_file(&image.path)?;
        assert_eq!(opened.metadata["title"], "IMG_1.png");
        assert_eq!(opened.metadata["fileType"], 0);
        assert_eq!(opened.metadata["hash"], hash);
        assert_eq!(opened.metadata["creationTime"], 1_600_000_000_000_000_i64);
        assert_eq!(opened.metadata.get("hasStaticThumbnail"), None);
        assert_eq!(opened.public["caption"], "Harbour");
        assert_eq!(opened.private, Value::Null);

        let again = fixture.upload(Item::File(image)).await?;
        assert!(matches!(again, Outcome::AlreadyUploaded { file_id: 1 }));
        assert_eq!(fixture.files.lock().unwrap().len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn uses_the_sidecar_title_archive_and_favorite() -> TestResult {
        let mut fixture = Fixture::new().await?;
        let _mocks = fixture.accept_uploads().await;
        let favorite = fixture
            .server
            .mock("POST", "/collections/add-files")
            .match_body(Matcher::PartialJson(
                json!({"collectionID": FAVORITES, "files": [{"id": 1}]}),
            ))
            .expect(1)
            .create_async()
            .await;
        let mut image = fixture.write("IMG_1~1.png", &png()?)?;
        image.sidecar = Some(Sidecar {
            title: Some("IMG_1.png".into()),
            favorited: true,
            archived: true,
            ..Sidecar::default()
        });

        let outcome = fixture.upload(Item::File(image.clone())).await?;
        assert!(matches!(outcome, Outcome::Uploaded { file_id: 1 }));
        let opened = fixture.open(0)?;
        assert_eq!(opened.metadata["title"], "IMG_1.png");
        assert_eq!(opened.private, json!({"visibility": 1}));
        favorite.assert_async().await;
        assert_eq!(fixture.favorites.added(), 1);

        // Found by its title; already a favourite.
        let again = fixture.upload(Item::File(image)).await?;
        assert!(matches!(again, Outcome::AlreadyUploaded { file_id: 1 }));
        favorite.assert_async().await;
        Ok(())
    }

    #[tokio::test]
    async fn files_already_uploaded_become_favorites() -> TestResult {
        let mut fixture = Fixture::new().await?;
        let mut image = fixture.write("a.jpg", b"bytes")?;
        image.sidecar = Some(Sidecar {
            favorited: true,
            ..Sidecar::default()
        });
        let key = Key::generate();
        let hash = metadata::hash_file(&image.path)?;
        fixture
            .existing
            .lock()
            .record(ALBUM, 77, "a.jpg", Kind::Image, &hash, &key);
        let failing = fixture
            .server
            .mock("POST", "/collections/add-files")
            .with_status(403)
            .expect(1)
            .create_async()
            .await;
        let outcome = fixture.upload(Item::File(image.clone())).await?;
        assert!(matches!(
            outcome,
            Outcome::NotAddedToFavorites { file_id: 77, .. }
        ));
        failing.assert_async().await;
        failing.remove_async().await;

        let sent = Arc::new(Mutex::new(Value::Null));
        let seen = sent.clone();
        let favorite = fixture
            .server
            .mock("POST", "/collections/add-files")
            .match_request(move |request| {
                *seen.lock().unwrap() = serde_json::from_slice(request.body().unwrap()).unwrap();
                true
            })
            .expect(1)
            .create_async()
            .await;
        let outcome = fixture.upload(Item::File(image)).await?;
        assert!(matches!(outcome, Outcome::AlreadyUploaded { file_id: 77 }));
        favorite.assert_async().await;
        // Favorites gets the key from the index.
        let sent = sent.lock().unwrap()["files"][0].clone();
        assert_eq!(sent["id"], 77);
        let wrapped = secretbox::decrypt(
            &b64::decode(sent["encryptedKey"].as_str().unwrap())?,
            &Nonce::try_from_slice(&b64::decode(sent["keyDecryptionNonce"].as_str().unwrap())?)?,
            &Key::from_bytes([6; 32]),
        )?;
        assert_eq!(wrapped, key.as_bytes());
        Ok(())
    }

    #[tokio::test]
    async fn uploads_a_live_photo_as_one_file() -> TestResult {
        let mut fixture = Fixture::new().await?;
        let _mocks = fixture.accept_uploads().await;
        let png = png()?;
        let image = fixture.write("IMG_2.PNG", &png)?;
        let video = fixture.write("IMG_2.MOV", b"moving")?;
        let hash = metadata::live_photo_hash(
            &metadata::hash_file(&image.path)?,
            &metadata::hash_file(&video.path)?,
        );

        let outcome = fixture.upload(Item::LivePhoto { image, video }).await?;

        assert!(matches!(outcome, Outcome::Uploaded { file_id: 1 }));
        let opened = fixture.open(0)?;
        let parts = ente_live_photo::extract(Cursor::new(opened.contents), |_, _| Ok(Vec::new()))?;
        assert_eq!(
            parts.map(|part| (part.extension, part.writer)),
            [(".PNG".into(), png), (".MOV".into(), b"moving".to_vec())]
        );
        assert_eq!(opened.metadata["title"], "IMG_2.PNG");
        assert_eq!(opened.metadata["fileType"], 2);
        assert_eq!(opened.metadata["hash"], hash);
        Ok(())
    }

    #[tokio::test]
    async fn videos_without_tools_get_the_placeholder() -> TestResult {
        let mut fixture = Fixture::new().await?;
        let _mocks = fixture.accept_uploads().await;
        let video = fixture.write("clip.mp4", b"not really a video")?;

        let outcome = fixture.upload(Item::File(video)).await?;

        assert!(matches!(
            outcome,
            Outcome::UploadedWithStaticThumbnail { file_id: 1 }
        ));
        let opened = fixture.open(0)?;
        assert_eq!(opened.thumbnail, Thumbnail::placeholder().jpeg);
        assert_eq!(opened.metadata["fileType"], 1);
        assert_eq!(opened.metadata["hasStaticThumbnail"], true);
        assert_eq!(opened.public, Value::Null);
        Ok(())
    }

    #[tokio::test]
    async fn copies_uploaded_together_become_one_file() -> TestResult {
        let mut fixture = Fixture::new().await?;
        let _mocks = fixture.accept_uploads().await;
        let image = fixture.write("a.png", &png()?)?;

        let (first, second) = tokio::join!(
            fixture.upload(Item::File(image.clone())),
            fixture.upload(Item::File(image)),
        );

        assert_eq!(fixture.files.lock().unwrap().len(), 1);
        let uploaded = |outcome: &Outcome| matches!(outcome, Outcome::Uploaded { file_id: 1 });
        let matched =
            |outcome: &Outcome| matches!(outcome, Outcome::AlreadyUploaded { file_id: 1 });
        let (first, second) = (first?, second?);
        assert!(uploaded(&first) && matched(&second) || matched(&first) && uploaded(&second));
        Ok(())
    }

    #[tokio::test]
    async fn files_in_other_albums_are_added() -> TestResult {
        let mut fixture = Fixture::new().await?;
        let image = fixture.write("a.jpg", b"bytes")?;
        let key = Key::generate();
        let hash = metadata::hash_file(&image.path)?;
        fixture
            .existing
            .lock()
            .record(9, 77, "a.jpg", Kind::Image, &hash, &key);
        let add = fixture
            .server
            .mock("POST", "/collections/add-files")
            .match_body(Matcher::PartialJson(
                json!({"collectionID": ALBUM, "files": [{"id": 77}]}),
            ))
            .expect(1)
            .create_async()
            .await;

        let outcome = fixture.upload(Item::File(image.clone())).await?;
        assert!(matches!(outcome, Outcome::AddedToAlbum { file_id: 77 }));
        let again = fixture.upload(Item::File(image)).await?;
        assert!(matches!(again, Outcome::AlreadyUploaded { file_id: 77 }));
        add.assert_async().await;
        Ok(())
    }

    #[tokio::test]
    async fn skips_what_cannot_be_uploaded() -> TestResult {
        let fixture = Fixture::new().await?;
        let notes = fixture.write("notes.txt", b"text")?;
        let empty = fixture.write("empty.jpg", b"")?;
        let huge = fixture.write("huge.mov", b"")?;
        File::options()
            .write(true)
            .open(&huge.path)?
            .set_len(MAX_FILE_SIZE)?;
        let missing = MediaFile {
            path: fixture.folder.path().join("missing.jpg"),
            sidecar: None,
        };

        let outcome = fixture.upload(Item::File(notes)).await?;
        assert!(matches!(outcome, Outcome::Unsupported));
        let outcome = fixture.upload(Item::File(empty)).await?;
        assert!(matches!(outcome, Outcome::ZeroSize));
        let outcome = fixture.upload(Item::File(huge)).await?;
        assert!(matches!(outcome, Outcome::TooLarge));
        let outcome = fixture.upload(Item::File(missing)).await?;
        assert!(matches!(outcome, Outcome::Failed(Error::Io(_))));

        let image = fixture.write("grown.jpg", b"image")?;
        let video = fixture.write("grown.mov", b"")?;
        File::options()
            .write(true)
            .open(&video.path)?
            .set_len(MAX_COMPONENT_SIZE + 1)?;
        let outcome = fixture.upload(Item::LivePhoto { image, video }).await?;
        assert!(matches!(outcome, Outcome::Failed(Error::Changed)));
        Ok(())
    }

    #[tokio::test]
    async fn account_errors_stop_the_run() -> TestResult {
        let mut fixture = Fixture::new().await?;
        let [_url, _put, create] = fixture.accept_uploads().await;
        create.remove_async().await;
        let image = fixture.write("a.png", &png()?)?;
        for (status, fatal) in [(426, Some(Fatal::StorageFull)), (413, None)] {
            let create = fixture
                .server
                .mock("POST", "/files")
                .with_status(status)
                .create_async()
                .await;
            let result = fixture.upload(Item::File(image.clone())).await;
            match fatal {
                Some(fatal) => assert_eq!(result.unwrap_err(), fatal),
                None => assert!(matches!(result?, Outcome::LargerThanAvailableStorage)),
            }
            create.remove_async().await;
        }
        Ok(())
    }
}
