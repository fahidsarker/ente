//! What earlier runs uploaded, so that later ones can skip files that haven't
//! changed without reading them.

use crate::core_db::{Db, OptionalExtension, Result, params};

use super::scan::FoundFile;

pub const SCHEMA: &str = "
    CREATE TABLE photos_uploads (
        path TEXT NOT NULL, size INTEGER NOT NULL, mtime INTEGER NOT NULL,
        collection_id INTEGER NOT NULL, file_id INTEGER NOT NULL, uploaded_at INTEGER NOT NULL,
        UNIQUE(path,size,mtime,collection_id)
    );
";

/// The ID of the file that `file`, unchanged since, became in the album.
pub fn find(db: &Db, file: &FoundFile, collection_id: i64) -> Result<Option<i64>> {
    let Some((path, size, mtime)) = key(file) else {
        return Ok(None);
    };
    db.read(|db| {
        Ok(db
            .prepare_cached(
                "SELECT file_id FROM photos_uploads WHERE path=?1 AND size=?2 AND mtime=?3 AND collection_id=?4",
            )?
            .query_row(params![path, size, mtime, collection_id], |row| row.get(0))
            .optional()?)
    })
}

/// Records that `files` (both halves of a Live Photo together) became
/// `file_id`, replacing what was recorded for earlier versions of them.
pub fn record(
    db: &mut Db,
    files: &[FoundFile],
    collection_id: i64,
    file_id: i64,
    uploaded_at: i64,
) -> Result<()> {
    db.write(|tx| {
        for (path, size, mtime) in files.iter().filter_map(key) {
            tx.prepare_cached("DELETE FROM photos_uploads WHERE path=?1 AND collection_id=?2")?
                .execute(params![path, collection_id])?;
            tx.prepare_cached("INSERT INTO photos_uploads VALUES(?1,?2,?3,?4,?5,?6)")?
                .execute(params![
                    path,
                    size,
                    mtime,
                    collection_id,
                    file_id,
                    uploaded_at
                ])?;
        }
        Ok(())
    })
}

/// `None` for files that can't be recorded: those in folders whose names
/// aren't UTF-8, or without a modification time.
fn key(file: &FoundFile) -> Option<(&str, i64, i64)> {
    Some((
        file.path.to_str()?,
        i64::try_from(file.size).ok()?,
        file.modified?,
    ))
}

#[cfg(test)]
mod tests {
    use ente_photos_upload::kind::MediaKind;

    use super::*;
    use crate::core_db::Connection;

    fn file(path: &str, size: u64, modified: i64) -> FoundFile {
        FoundFile {
            path: path.into(),
            kind: MediaKind::Image,
            size,
            modified: Some(modified),
        }
    }

    #[test]
    fn finds_only_unchanged_files_in_the_same_album() {
        let mut db = Db::new(Connection::open_in_memory().unwrap());
        db.migrate(&[SCHEMA]).unwrap();
        record(
            &mut db,
            &[file("/a.heic", 3, 10), file("/a.mov", 4, 11)],
            1,
            70,
            5,
        )
        .unwrap();

        assert_eq!(find(&db, &file("/a.heic", 3, 10), 1).unwrap(), Some(70));
        assert_eq!(find(&db, &file("/a.mov", 4, 11), 1).unwrap(), Some(70));
        for (changed, album) in [
            (file("/b.heic", 3, 10), 1),
            (file("/a.heic", 4, 10), 1),
            (file("/a.heic", 3, 11), 1),
            (file("/a.heic", 3, 10), 2),
        ] {
            assert_eq!(find(&db, &changed, album).unwrap(), None);
        }

        record(&mut db, &[file("/a.heic", 5, 12)], 1, 71, 6).unwrap();
        record(&mut db, &[file("/a.heic", 5, 12)], 2, 71, 6).unwrap();
        assert_eq!(find(&db, &file("/a.heic", 5, 12), 1).unwrap(), Some(71));
        assert_eq!(find(&db, &file("/a.heic", 5, 12), 2).unwrap(), Some(71));
        assert_eq!(find(&db, &file("/a.heic", 3, 10), 1).unwrap(), None);
    }
}
