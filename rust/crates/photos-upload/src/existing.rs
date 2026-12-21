//! Files already in the account, for skipping re-uploads. As on Ente Desktop,
//! a file is already uploaded when a file the user owns has the same title,
//! type and content hash.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
};

use ente_core::crypto::Key;
use ente_photos::files::{File, Kind};
use tokio::sync::OwnedMutexGuard;

/// Where a file being uploaded already is.
#[derive(Debug, PartialEq, Eq)]
pub enum Match<'a> {
    /// In the album being uploaded to: nothing to do.
    InAlbum { file_id: i64, key: &'a Key },
    /// Only in other albums: add that file to the album instead of uploading.
    Elsewhere { file_id: i64, key: &'a Key },
    /// Not in the account.
    New,
}

struct Entry {
    title: String,
    kind: Kind,
    collection_id: i64,
    file_id: i64,
    key: Key,
}

/// An index of the user's own files by title, type and hash.
pub struct ExistingFiles {
    user_id: i64,
    by_hash: HashMap<String, Vec<Entry>>,
}

impl ExistingFiles {
    pub fn new(user_id: i64) -> Self {
        Self {
            user_id,
            by_hash: HashMap::new(),
        }
    }

    /// Adds `file` as it appears in `collection_id`. Files owned by someone
    /// else, without a hash, or of unknown type are left out.
    pub fn insert(&mut self, collection_id: i64, file: &File) {
        if file.owner_id != self.user_id {
            return;
        }
        let Some(hash) = &file.hash else {
            return;
        };
        self.record(
            collection_id,
            file.id,
            &file.name,
            file.kind,
            hash,
            &file.key,
        );
    }

    /// Adds a file the user owns, such as one just uploaded, so later files
    /// in the same run match it.
    pub fn record(
        &mut self,
        collection_id: i64,
        file_id: i64,
        title: &str,
        kind: Kind,
        hash: &str,
        key: &Key,
    ) {
        if hash.is_empty() || kind == Kind::Unknown {
            return;
        }
        self.by_hash
            .entry(hash.to_owned())
            .or_default()
            .push(Entry {
                title: title.to_owned(),
                kind,
                collection_id,
                file_id,
                key: Key::from_bytes(*key.as_bytes()),
            });
    }

    /// Where a file with this title, type and hash already is, preferring
    /// the album `collection_id`.
    pub fn find(&self, title: &str, kind: Kind, hash: &str, collection_id: i64) -> Match<'_> {
        let mut matches = self
            .by_hash
            .get(hash)
            .into_iter()
            .flatten()
            .filter(|entry| entry.kind == kind && entry.title == title)
            .peekable();
        let Some(first) = matches.peek() else {
            return Match::New;
        };
        let (file_id, key) = (first.file_id, &first.key);
        match matches.find(|entry| entry.collection_id == collection_id) {
            Some(entry) => Match::InAlbum {
                file_id: entry.file_id,
                key: &entry.key,
            },
            None => Match::Elsewhere { file_id, key },
        }
    }
}

/// [`ExistingFiles`] shared by the files being uploaded at the same time.
pub struct SharedExistingFiles {
    files: Mutex<ExistingFiles>,
    claims: Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>,
}

impl SharedExistingFiles {
    pub fn new(files: ExistingFiles) -> Self {
        Self {
            files: Mutex::new(files),
            claims: Mutex::default(),
        }
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, ExistingFiles> {
        self.files.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for other uploads with the same content, so that of two copies
    /// uploaded at the same time the second one matches the first.
    pub(crate) async fn claim(&self, hash: &str) -> OwnedMutexGuard<()> {
        let claim = {
            let mut claims = self.claims.lock().unwrap_or_else(PoisonError::into_inner);
            claims.retain(|_, claim| claim.strong_count() > 0);
            let existing = claims.get(hash).and_then(Weak::upgrade);
            existing.unwrap_or_else(|| {
                let claim = Arc::default();
                claims.insert(hash.to_owned(), Arc::downgrade(&claim));
                claim
            })
        };
        claim.lock_owned().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ente_core::crypto::Header;

    const USER: i64 = 7;

    fn file(id: i64, owner_id: i64, name: &str, kind: Kind, hash: Option<&str>) -> File {
        File {
            id,
            owner_id,
            updated_at_micros: 0,
            name: name.to_owned(),
            kind,
            created_at_micros: 0,
            modified_at_micros: None,
            location: None,
            caption: None,
            edited_name: None,
            edited_time: None,
            hash: hash.map(str::to_owned),
            date_time: None,
            offset_time: None,
            duration_seconds: None,
            width: None,
            height: None,
            size: None,
            visibility: None,
            key: Key::from_bytes([u8::try_from(id).unwrap(); 32]),
            header: Header::from_bytes([0; 24]),
            thumbnail_header: None,
        }
    }

    fn index() -> ExistingFiles {
        let mut index = ExistingFiles::new(USER);
        index.insert(10, &file(1, USER, "a.jpg", Kind::Image, Some("h1")));
        index.insert(20, &file(1, USER, "a.jpg", Kind::Image, Some("h1")));
        index.insert(20, &file(2, USER, "b.mov", Kind::Video, Some("h2")));
        index.insert(30, &file(3, 99, "c.jpg", Kind::Image, Some("h3")));
        index.insert(30, &file(4, USER, "d.jpg", Kind::Image, None));
        index.insert(30, &file(5, USER, "e.jpg", Kind::Unknown, Some("h5")));
        index.insert(
            30,
            &file(6, USER, "live.heic", Kind::LivePhoto, Some("i:v")),
        );
        index
    }

    #[test]
    fn finds_files_in_the_target_album() {
        let index = index();
        let Match::InAlbum { file_id, key } = index.find("a.jpg", Kind::Image, "h1", 20) else {
            panic!("expected a match in the album");
        };
        assert_eq!((file_id, key.as_bytes()), (1, &[1; 32]));
        assert!(matches!(
            index.find("live.heic", Kind::LivePhoto, "i:v", 30),
            Match::InAlbum { file_id: 6, .. }
        ));
    }

    #[test]
    fn finds_files_in_other_albums_with_their_key() {
        let index = index();
        let Match::Elsewhere { file_id, key } = index.find("b.mov", Kind::Video, "h2", 10) else {
            panic!("expected a match elsewhere");
        };
        assert_eq!(file_id, 2);
        assert_eq!(key.as_bytes(), &[2; 32]);
    }

    #[test]
    fn needs_the_same_title_type_and_hash() {
        let index = index();
        assert_eq!(index.find("renamed.jpg", Kind::Image, "h1", 10), Match::New);
        assert_eq!(index.find("a.jpg", Kind::Video, "h1", 10), Match::New);
        assert_eq!(index.find("a.jpg", Kind::Image, "other", 10), Match::New);
    }

    #[test]
    fn leaves_out_files_it_cannot_match() {
        let index = index();
        assert_eq!(index.find("c.jpg", Kind::Image, "h3", 30), Match::New);
        assert_eq!(index.find("e.jpg", Kind::Unknown, "h5", 30), Match::New);
    }

    #[test]
    fn matches_files_recorded_during_a_run() {
        let mut index = index();
        let key = Key::from_bytes([9; 32]);
        index.record(40, 9, "new.png", Kind::Image, "h9", &key);
        assert!(matches!(
            index.find("new.png", Kind::Image, "h9", 40),
            Match::InAlbum { file_id: 9, .. }
        ));
        assert!(matches!(
            index.find("new.png", Kind::Image, "h9", 41),
            Match::Elsewhere { file_id: 9, .. }
        ));
    }
}
