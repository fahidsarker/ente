//! The user's Favorites, which favourited files from sidecars go into, as on
//! Ente Desktop.

use std::{
    collections::HashSet,
    sync::{Mutex, MutexGuard, PoisonError},
};

use ente_collections::client;
use ente_core::{Session, crypto::Key};
use ente_photos::collections::{Collection, Kind};
use tokio::sync::OnceCell;

use crate::{albums::TargetAlbum, error::Error, upload::add_to_album};

/// Name of a Favorites collection the upload creates, as Ente's apps name it.
pub const FAVORITES_NAME: &str = "Favorites";

/// The user's own Favorites among `collections`, as the Ente apps find it.
pub fn find<'a>(
    collections: impl IntoIterator<Item = &'a Collection>,
    user_id: i64,
) -> Option<&'a Collection> {
    collections
        .into_iter()
        .find(|collection| collection.kind == Kind::Favorites && collection.owner_id == user_id)
}

/// Favorites, shared by the files being uploaded at the same time. A missing
/// one is created when the first file needs it, once.
pub struct Favorites {
    album: OnceCell<TargetAlbum>,
    /// Files in it, including those added since.
    files: Mutex<HashSet<i64>>,
    /// How many files it had to begin with.
    initial: usize,
}

impl Favorites {
    /// `existing` is the user's Favorites from [`find`], holding `files`.
    pub fn new(existing: Option<&Collection>, files: impl IntoIterator<Item = i64>) -> Self {
        let album = existing.map(|collection| TargetAlbum {
            id: collection.id,
            key: Key::from_bytes(*collection.key.as_bytes()),
        });
        let files: HashSet<i64> = files.into_iter().collect();
        Self {
            album: OnceCell::new_with(album),
            initial: files.len(),
            files: Mutex::new(files),
        }
    }

    /// Adds the file to Favorites, unless it's there already.
    pub async fn add(&self, session: &Session, file_id: i64, key: &Key) -> Result<(), Error> {
        if self.lock_files().contains(&file_id) {
            return Ok(());
        }
        let album = self
            .album
            .get_or_try_init(|| async {
                let created = client::create_collection(session, FAVORITES_NAME, "favorites")
                    .await
                    .map_err(Error::from_collections)?;
                Ok::<_, Error>(TargetAlbum {
                    id: created.collection.id,
                    key: created.key,
                })
            })
            .await?;
        add_to_album(session, album, file_id, key).await?;
        self.lock_files().insert(file_id);
        Ok(())
    }

    /// How many files [`add`](Self::add) put into Favorites.
    pub fn added(&self) -> usize {
        self.lock_files().len() - self.initial
    }

    fn lock_files(&self) -> MutexGuard<'_, HashSet<i64>> {
        self.files.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use ente_photos::collections::Visibility;
    use mockito::{Matcher, Server};
    use serde_json::json;

    use super::*;
    use crate::{
        error::Fatal,
        test_session::{USER, test_session},
    };

    fn collection(id: i64, kind: Kind, owner_id: i64) -> Collection {
        Collection {
            id,
            key: Key::from_bytes([id as u8; 32]),
            name: "Favorites".to_owned(),
            kind,
            visibility: Visibility::Visible,
            owner_id,
            has_sharees: false,
            has_public_link: false,
            updated_at_micros: 0,
        }
    }

    #[test]
    fn finds_only_the_users_own_favorites() {
        let collections = [
            collection(1, Kind::Album, USER),
            collection(2, Kind::Favorites, USER + 1),
            collection(3, Kind::Favorites, USER),
        ];
        assert_eq!(find(&collections, USER).map(|found| found.id), Some(3));
        assert!(find(&collections[..2], USER).is_none());
    }

    #[tokio::test]
    async fn adds_files_that_are_not_there_yet() -> Result<(), Box<dyn std::error::Error>> {
        let mut server = Server::new_async().await;
        let session = test_session(server.url())?;
        let favorites = Favorites::new(Some(&collection(3, Kind::Favorites, USER)), [10]);
        let add = server
            .mock("POST", "/collections/add-files")
            .match_body(Matcher::PartialJson(
                json!({"collectionID": 3, "files": [{"id": 11}]}),
            ))
            .expect(1)
            .create_async()
            .await;
        let key = Key::generate();
        for file_id in [10, 11, 11] {
            favorites.add(&session, file_id, &key).await?;
        }
        add.assert_async().await;
        assert_eq!(favorites.added(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn creates_missing_favorites_once() -> Result<(), Box<dyn std::error::Error>> {
        let mut server = Server::new_async().await;
        let session = test_session(server.url())?;
        let favorites = Favorites::new(None, []);
        let create = server
            .mock("POST", "/collections")
            .match_body(Matcher::PartialJson(json!({"type": "favorites"})))
            .with_body(
                json!({"collection": {
                    "id": 9, "owner": {"id": USER}, "type": "favorites", "updationTime": 1
                }})
                .to_string(),
            )
            .expect(1)
            .create_async()
            .await;
        let add = server
            .mock("POST", "/collections/add-files")
            .match_body(Matcher::PartialJson(json!({"collectionID": 9})))
            .expect(2)
            .create_async()
            .await;
        let key = Key::generate();
        let (first, second) = tokio::join!(
            favorites.add(&session, 1, &key),
            favorites.add(&session, 2, &key)
        );
        first?;
        second?;
        create.assert_async().await;
        add.assert_async().await;
        assert_eq!(favorites.added(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn account_errors_stay_fatal() -> Result<(), Box<dyn std::error::Error>> {
        let mut server = Server::new_async().await;
        let session = test_session(server.url())?;
        let _create = server
            .mock("POST", "/collections")
            .with_status(402)
            .create_async()
            .await;
        let result = Favorites::new(None, [])
            .add(&session, 1, &Key::generate())
            .await;
        assert!(matches!(
            result,
            Err(Error::Fatal(Fatal::SubscriptionExpired))
        ));
        Ok(())
    }
}
