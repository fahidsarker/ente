//! Finding the photos, videos and Takeout and immich-go sidecars under the
//! given paths.

use std::{
    collections::{HashMap, HashSet},
    fs::{self, Metadata},
    io::{self, Read},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use ente_photos_upload::{
    kind::{Classification, MediaKind, classify},
    owning_folder,
    takeout::{self, ALBUM_METADATA_FILE_NAME, Sidecars},
    upload::MAX_FILE_SIZE,
};

use crate::output::{SkipReason, UploadFailureView, UploadSkipView};

/// Sidecars are a few KB; anything far larger is some other JSON.
const MAX_SIDECAR_SIZE: u64 = 1024 * 1024;

#[derive(Clone)]
pub struct FoundFile {
    pub path: PathBuf,
    pub kind: MediaKind,
    pub size: u64,
    /// Modification time in epoch nanoseconds, where there is one.
    pub modified: Option<i64>,
}

impl AsRef<Path> for FoundFile {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

#[derive(Default)]
pub struct Scan {
    pub files: Vec<FoundFile>,
    pub sidecars: Sidecars,
    /// Album names from Takeout `metadata.json` files, by folder.
    pub album_names: HashMap<PathBuf, String>,
    /// The folders given that hold immich-go sidecars.
    pub archives: Vec<PathBuf>,
    pub skipped: Vec<UploadSkipView>,
    pub failures: Vec<UploadFailureView>,
    pub hidden: usize,
    pub links: usize,
    seen: HashSet<PathBuf>,
}

/// Looks through `roots`, which are canonical files and folders. Hidden files
/// and folders and symbolic links inside folders are only counted. Media that
/// immich-go says was trashed is skipped.
pub fn scan(roots: &[PathBuf]) -> Scan {
    let mut scan = Scan::default();
    let mut folders = Vec::new();
    for root in roots {
        match fs::metadata(root) {
            Ok(metadata) if metadata.is_dir() => {
                scan.folder(root);
                folders.push(root);
            }
            Ok(metadata) => scan.file(root.clone(), &metadata),
            Err(error) => scan.fail(root, &error),
        }
    }
    // Only now are all sidecars known.
    let (trashed, files) = std::mem::take(&mut scan.files)
        .into_iter()
        .partition(|file| scan.sidecars.find(&file.path).is_some_and(|s| s.trashed));
    scan.files = files;
    for file in trashed {
        scan.skip(&file.path, SkipReason::Trashed);
    }
    scan.archives = folders
        .into_iter()
        .filter(|folder| scan.sidecars.has_immich_go_under(folder))
        .cloned()
        .collect();
    scan
}

impl Scan {
    fn folder(&mut self, root: &Path) {
        let mut folders = vec![root.to_owned()];
        while let Some(folder) = folders.pop() {
            // The same folder can be given twice, or inside another one.
            if !self.seen.insert(folder.clone()) {
                continue;
            }
            let entries = fs::read_dir(&folder).and_then(Iterator::collect::<io::Result<Vec<_>>>);
            let mut entries = match entries {
                Ok(entries) => entries,
                Err(error) => {
                    self.fail(&folder, &error);
                    continue;
                }
            };
            entries.sort_by_key(fs::DirEntry::file_name);
            let mut subfolders = Vec::new();
            for entry in entries {
                let path = entry.path();
                if entry.file_name().as_encoded_bytes().starts_with(b".") {
                    self.hidden += 1;
                    continue;
                }
                // Doesn't follow links.
                match entry.metadata() {
                    Ok(metadata) if metadata.is_symlink() => self.links += 1,
                    Ok(metadata) if metadata.is_dir() => subfolders.push(path),
                    Ok(metadata) => self.file(path, &metadata),
                    Err(error) => self.fail(&path, &error),
                }
            }
            folders.extend(subfolders.into_iter().rev());
        }
    }

    fn file(&mut self, path: PathBuf, metadata: &Metadata) {
        if !metadata.is_file() || !self.seen.insert(path.clone()) {
            return;
        }
        let name = path.file_name().unwrap_or_default();
        let kind = match classify(&name.to_string_lossy()) {
            Classification::Media(kind) => kind,
            Classification::Sidecar => return self.sidecar(&path, metadata.len()),
            Classification::NonMedia => return,
            Classification::Unsupported => return self.skip(&path, SkipReason::Unsupported),
        };
        if name.to_str().is_none() {
            self.failures.push(UploadFailureView {
                path: path.to_string_lossy().into_owned(),
                reason: "the file name is not UTF-8".into(),
            });
            return;
        }
        match metadata.len() {
            0 => self.skip(&path, SkipReason::Empty),
            MAX_FILE_SIZE.. => self.skip(&path, SkipReason::TooLarge),
            size => self.files.push(FoundFile {
                path,
                kind,
                size,
                modified: metadata.modified().ok().and_then(epoch_nanos),
            }),
        }
    }

    fn sidecar(&mut self, path: &Path, size: u64) {
        if size > MAX_SIDECAR_SIZE {
            return;
        }
        let mut bytes = Vec::new();
        let read = fs::File::open(path)
            .and_then(|file| file.take(MAX_SIDECAR_SIZE).read_to_end(&mut bytes));
        // The photo it belongs to is uploaded without its dates and places.
        if let Err(error) = read {
            return self.fail(path, &error);
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return;
        };
        if path
            .file_name()
            .is_some_and(|name| name == ALBUM_METADATA_FILE_NAME)
        {
            if let Some(name) = takeout::parse_album_name(text) {
                self.album_names
                    .insert(owning_folder(path).to_owned(), name);
            }
        } else if let Some(sidecar) = takeout::parse_sidecar(text) {
            self.sidecars.insert(path, sidecar);
        }
    }

    fn skip(&mut self, path: &Path, reason: SkipReason) {
        self.skipped.push(UploadSkipView {
            path: path.to_string_lossy().into_owned(),
            reason,
        });
    }

    fn fail(&mut self, path: &Path, error: &io::Error) {
        self.failures.push(UploadFailureView {
            path: path.to_string_lossy().into_owned(),
            reason: format!("cannot read: {error}"),
        });
    }
}

fn epoch_nanos(time: SystemTime) -> Option<i64> {
    match time.duration_since(UNIX_EPOCH) {
        Ok(after) => i64::try_from(after.as_nanos()).ok(),
        Err(error) => i64::try_from(error.duration().as_nanos())
            .ok()
            .map(|nanos| -nanos),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, name: &str, contents: &[u8]) {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }

    #[test]
    fn finds_media_and_sidecars_once_and_reports_the_rest() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        for (name, contents) in [
            ("b.jpg", "photo"),
            ("a/c.MOV", "video"),
            (
                "a/c.MOV.json",
                r#"{"photoTakenTime":{"timestamp":"1600000000"}}"#,
            ),
            ("a/metadata.json", r#"{"title":"Summer"}"#),
            ("a/notes.txt", "text"),
            ("a/data.bin", "bytes"),
            ("a/empty.jpg", ""),
            (".hidden.jpg", "photo"),
            (".cache/d.jpg", "photo"),
        ] {
            write(&root, name, contents.as_bytes());
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join("a"), root.join("link")).unwrap();
        #[cfg(windows)]
        std::os::windows::fs::symlink_dir(root.join("a"), root.join("link")).unwrap();

        let found = scan(&[root.clone(), root.join("a"), root.join("b.jpg")]);

        let paths: Vec<_> = found.files.iter().map(|file| file.path.clone()).collect();
        assert_eq!(paths, [root.join("b.jpg"), root.join("a/c.MOV")]);
        assert_eq!(found.files[1].kind, MediaKind::Video);
        assert_eq!(found.files[1].size, 5);
        assert!(found.files[1].modified.is_some());
        let sidecar = found.sidecars.find(&root.join("a/c.MOV")).unwrap();
        assert_eq!(sidecar.creation_time, Some(1_600_000_000_000_000));
        assert_eq!(found.album_names[&root.join("a")], "Summer");
        let skipped: Vec<_> = found
            .skipped
            .iter()
            .map(|skip| (Path::new(&skip.path).to_owned(), skip.reason))
            .collect();
        assert_eq!(
            skipped,
            [
                (root.join("a/data.bin"), SkipReason::Unsupported),
                (root.join("a/empty.jpg"), SkipReason::Empty),
            ]
        );
        assert_eq!((found.hidden, found.links), (2, 1));
        assert!(found.failures.is_empty());
    }

    #[test]
    fn skips_media_trashed_in_immich_and_finds_archives() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let immich_go = |fields: &str| format!(r#"{{"software": "immich-go version:1"{fields}}}"#);
        for (name, contents) in [
            ("archive/2023/2023-10/gone.jpg", "photo".to_owned()),
            (
                "archive/2023/2023-10/gone.jpg.JSON",
                immich_go(r#", "trashed": true"#),
            ),
            ("archive/2023/2023-10/kept.jpg", "photo".to_owned()),
            ("archive/2023/2023-10/kept.jpg.JSON", immich_go("")),
            ("takeout/trashed.jpg", "photo".to_owned()),
            (
                "takeout/trashed.jpg.json",
                r#"{"trashed": true}"#.to_owned(),
            ),
        ] {
            write(&root, name, contents.as_bytes());
        }

        let found = scan(&[root.join("archive"), root.join("takeout")]);

        let paths: Vec<_> = found.files.iter().map(|file| file.path.clone()).collect();
        assert_eq!(
            paths,
            [
                root.join("archive/2023/2023-10/kept.jpg"),
                root.join("takeout/trashed.jpg")
            ]
        );
        assert_eq!(found.skipped.len(), 1);
        assert_eq!(
            Path::new(&found.skipped[0].path),
            root.join("archive/2023/2023-10/gone.jpg")
        );
        assert_eq!(found.skipped[0].reason, SkipReason::Trashed);
        assert_eq!(found.archives, [root.join("archive")]);
    }

    #[test]
    fn a_hidden_folder_given_directly_is_read() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        write(&root, ".camera/a.jpg", b"photo");
        assert_eq!(scan(&[root.join(".camera")]).files.len(), 1);
    }
}
