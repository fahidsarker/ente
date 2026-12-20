#![cfg(feature = "museum")]

use std::{fs, path::Path};

use chrono::Utc;
use ente_collections::client;
use ente_core::{
    Session,
    crypto::{Header, Key},
    http::Http,
};
use ente_photos::files;
use ente_photos_upload::{
    albums,
    existing::{ExistingFiles, SharedExistingFiles},
    upload::{Destination, Item, MediaFile, Outcome, upload_item},
};
use ente_test_support::{Museum, TestResult, account_fixture};

async fn download(session: &Session, album: i64, key: &Key) -> TestResult<Vec<(i64, Vec<u8>)>> {
    let mut downloads = Vec::new();
    for file in client::files_diff(session, album, 0).await?.files {
        let file_key = file.open_key(key)?;
        let header = ente_core::b64::decode(&file.file.decryption_header)?;
        let header = Header::try_from_slice(&header)?;
        let bytes = files::download(session, file.id, &file_key, &header, || Ok(Vec::new()));
        downloads.push((file.id, bytes.await?));
    }
    Ok(downloads)
}

fn media(folder: &Path, name: &str, bytes: &[u8]) -> TestResult<MediaFile> {
    let path = folder.join(name);
    fs::write(&path, bytes)?;
    Ok(MediaFile {
        path,
        sidecar: None,
    })
}

#[test]
fn uploaded_files_download_unchanged() -> TestResult {
    Museum::run(|museum| {
        tokio::runtime::Runtime::new()?.block_on(async move {
            let account = account_fixture::create_account(museum.endpoint(), "upload").await?;
            let session = account.session(museum.endpoint(), "ente-photos-upload-e2e")?;
            let storage = Http::for_uploads()?;
            let existing = SharedExistingFiles::new(ExistingFiles::new(session.user_id));
            let folder = tempfile::tempdir()?;
            let rome = albums::find_or_create(&session, "Rome", []).await?;
            let paris = albums::find_or_create(&session, "Paris", []).await?;
            let upload = async |item, album| {
                let to = Destination {
                    album,
                    favorites: None,
                    progress: None,
                };
                upload_item(&session, &storage, item, to, &existing, None, Utc).await
            };

            let video: Vec<u8> = (0..9_000_000_u32)
                .map(|index| (index % 253) as u8)
                .collect();
            let video = media(folder.path(), "clip.mp4", &video)?;
            let item = Item::File(video.clone());
            let Outcome::UploadedWithStaticThumbnail { file_id } = upload(item, &rome).await?
            else {
                return Err("expected the video to be uploaded".into());
            };
            let downloads = download(&session, rome.id, &rome.key).await?;
            assert!(downloads == [(file_id, fs::read(&video.path)?)]);

            let added = upload(Item::File(video.clone()), &paris).await?;
            assert!(matches!(added, Outcome::AddedToAlbum { file_id: id } if id == file_id));
            let downloads = download(&session, paris.id, &paris.key).await?;
            assert!(downloads == [(file_id, fs::read(&video.path)?)]);
            Ok(())
        })
    })
}
