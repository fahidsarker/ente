//! The album on Ente that files planned for an album name go into.

use ente_collections::client;
use ente_core::{Session, crypto::Key};
use ente_photos::collections::{Collection, Kind, Visibility};

use crate::error::Error;

/// An album being uploaded to.
#[derive(Debug)]
pub struct TargetAlbum {
    pub id: i64,
    pub key: Key,
}

/// The user's album that files for `name` go into, as Ente Desktop picks it:
/// the first one the user owns with exactly that name that is an album, folder
/// or uncategorized. Hidden albums aren't reused.
pub fn find<'a>(
    name: &str,
    collections: impl IntoIterator<Item = &'a Collection>,
    user_id: i64,
) -> Option<&'a Collection> {
    collections.into_iter().find(|collection| {
        collection.owner_id == user_id
            && collection.name == name
            && matches!(
                collection.kind,
                Kind::Album | Kind::Folder | Kind::Uncategorized
            )
            && !matches!(collection.visibility, Visibility::Hidden)
    })
}

/// The album from [`find`], or a new one named `name`.
pub async fn find_or_create<'a>(
    session: &Session,
    name: &str,
    collections: impl IntoIterator<Item = &'a Collection>,
) -> Result<TargetAlbum, Error> {
    if let Some(collection) = find(name, collections, session.user_id) {
        return Ok(TargetAlbum {
            id: collection.id,
            key: Key::from_bytes(*collection.key.as_bytes()),
        });
    }
    let created = client::create_album(session, name)
        .await
        .map_err(Error::from_collections)?;
    Ok(TargetAlbum {
        id: created.collection.id,
        key: created.key,
    })
}

#[cfg(test)]
mod tests {
    use mockito::Server;
    use serde_json::json;

    use super::*;
    use crate::{
        error::Fatal,
        test_session::{USER, test_session},
    };

    fn collection(id: i64, name: &str, kind: Kind) -> Collection {
        Collection {
            id,
            key: Key::from_bytes([id as u8; 32]),
            name: name.to_owned(),
            kind,
            visibility: Visibility::Visible,
            owner_id: USER,
            has_sharees: false,
            has_public_link: false,
            updated_at_micros: 0,
        }
    }

    #[test]
    fn reuses_only_own_visible_albums_with_the_name() {
        let shared = Collection {
            owner_id: 2,
            ..collection(1, "Rome", Kind::Album)
        };
        let hidden = Collection {
            visibility: Visibility::Hidden,
            ..collection(2, "Rome", Kind::Album)
        };
        let archived = Collection {
            visibility: Visibility::Archived,
            ..collection(5, "Rome", Kind::Folder)
        };
        let collections = [
            shared,
            hidden,
            collection(3, "Rome", Kind::Quicklink),
            collection(4, "rome", Kind::Album),
            archived,
            collection(6, "Rome", Kind::Album),
            collection(7, "Favorites", Kind::Favorites),
            collection(8, "Uncategorized", Kind::Uncategorized),
        ];
        let find = |name| find(name, &collections, USER).map(|found| found.id);
        assert_eq!(find("Rome"), Some(5));
        assert_eq!(find("Uncategorized"), Some(8));
        assert_eq!(find("Favorites"), None);
        assert_eq!(find("Paris"), None);
    }

    #[tokio::test]
    async fn creates_missing_albums() -> Result<(), Box<dyn std::error::Error>> {
        let mut server = Server::new_async().await;
        let session = test_session(server.url())?;
        let album = [collection(3, "Rome", Kind::Album)];
        let found = find_or_create(&session, "Rome", &album).await?;
        assert_eq!((found.id, found.key), (3, Key::from_bytes([3; 32])));

        let create = server
            .mock("POST", "/collections")
            .with_body(
                json!({"collection": {
                    "id": 9, "owner": {"id": USER}, "type": "album", "updationTime": 1
                }})
                .to_string(),
            )
            .expect(1)
            .create_async()
            .await;
        assert_eq!(find_or_create(&session, "Paris", &album).await?.id, 9);
        create.assert_async().await;
        create.remove_async().await;

        let _create = server
            .mock("POST", "/collections")
            .with_status(401)
            .create_async()
            .await;
        let error = find_or_create(&session, "Paris", &album).await;
        assert!(matches!(error, Err(Error::Fatal(Fatal::SessionExpired))));
        Ok(())
    }
}
