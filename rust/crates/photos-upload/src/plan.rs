//! Which album each file goes into, as Ente Desktop decides for dropped
//! folders.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use crate::owning_folder;

/// The files planned for one album, in the order they were given.
#[derive(Debug, PartialEq, Eq)]
pub struct Album<T> {
    pub name: String,
    pub items: Vec<T>,
}

/// How files map to albums.
#[derive(Clone, Copy, Debug)]
pub enum Mapping<'a> {
    /// One album per folder that directly holds files, named after the
    /// folder, or after the title in the folder's Takeout `metadata.json`
    /// (`album_names`, keyed by folder path). An export's `metadata`
    /// subfolder belongs to its parent. Files given directly, without a
    /// folder, go into the album of the folder that holds them.
    Folders {
        album_names: &'a HashMap<PathBuf, String>,
    },
    /// Every file into one album.
    Single(&'a str),
}

/// Groups `items` (absolute paths) into albums by `mapping`. Albums with the same name merge,
/// and come out in the order their first file was given.
pub fn plan_albums<T: AsRef<Path>>(items: Vec<T>, mapping: Mapping<'_>) -> Vec<Album<T>> {
    let mut albums: Vec<Album<T>> = Vec::new();
    let mut index_by_name: HashMap<String, usize> = HashMap::new();
    for item in items {
        let name = match mapping {
            Mapping::Single(name) => name.to_owned(),
            Mapping::Folders { album_names } => folder_album_name(item.as_ref(), album_names),
        };
        let index = *index_by_name.entry(name).or_insert_with_key(|name| {
            albums.push(Album {
                name: name.clone(),
                items: Vec::new(),
            });
            albums.len() - 1
        });
        albums[index].items.push(item);
    }
    albums
}

fn folder_album_name(path: &Path, album_names: &HashMap<PathBuf, String>) -> String {
    let folder = owning_folder(path);
    if let Some(name) = album_names.get(folder) {
        return name.clone();
    }
    match folder.file_name() {
        Some(name) => name.to_string_lossy().into_owned(),
        // A file at the file system root has no folder name.
        None => folder.to_string_lossy().into_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names<'a>(albums: &'a [Album<&'a str>]) -> Vec<(&'a str, Vec<&'a str>)> {
        albums
            .iter()
            .map(|album| (album.name.as_str(), album.items.clone()))
            .collect()
    }

    fn plan(
        items: &[&'static str],
        album_names: &HashMap<PathBuf, String>,
    ) -> Vec<(String, Vec<&'static str>)> {
        plan_albums(items.to_vec(), Mapping::Folders { album_names })
            .into_iter()
            .map(|album| (album.name, album.items))
            .collect()
    }

    #[test]
    fn makes_one_album_per_folder_holding_files() {
        let albums = plan(
            &[
                "/p/Pictures/root.jpg",
                "/p/Pictures/Trips/Rome/a.jpg",
                "/p/Pictures/Trips/Rome/b.mp4",
                "/p/Pictures/Trips/notes.jpg",
                "/p/Pictures/Family/c.heic",
            ],
            &HashMap::new(),
        );
        assert_eq!(
            albums,
            [
                ("Pictures".to_owned(), vec!["/p/Pictures/root.jpg"]),
                (
                    "Rome".to_owned(),
                    vec![
                        "/p/Pictures/Trips/Rome/a.jpg",
                        "/p/Pictures/Trips/Rome/b.mp4"
                    ]
                ),
                ("Trips".to_owned(), vec!["/p/Pictures/Trips/notes.jpg"]),
                ("Family".to_owned(), vec!["/p/Pictures/Family/c.heic"]),
            ]
        );
    }

    #[test]
    fn merges_same_named_folders() {
        let albums = plan(
            &[
                "/a/2019/Summer/x.jpg",
                "/a/2020/Winter/y.jpg",
                "/a/2020/Summer/z.jpg",
                "/b/Summer/w.jpg",
            ],
            &HashMap::new(),
        );
        assert_eq!(
            albums,
            [
                (
                    "Summer".to_owned(),
                    vec![
                        "/a/2019/Summer/x.jpg",
                        "/a/2020/Summer/z.jpg",
                        "/b/Summer/w.jpg"
                    ]
                ),
                ("Winter".to_owned(), vec!["/a/2020/Winter/y.jpg"]),
            ]
        );
    }

    #[test]
    fn puts_export_metadata_files_with_their_parent() {
        let albums = plan(
            &["/e/Rome/a.jpg", "/e/Rome/metadata/a.jpg.json"],
            &HashMap::new(),
        );
        assert_eq!(
            albums,
            [(
                "Rome".to_owned(),
                vec!["/e/Rome/a.jpg", "/e/Rome/metadata/a.jpg.json"]
            )]
        );
    }

    #[test]
    fn uses_takeout_album_names() {
        let album_names = HashMap::from([
            (PathBuf::from("/t/Photos from 2020"), "2020".to_owned()),
            (PathBuf::from("/t/Untitled(1)"), "Paris".to_owned()),
            (PathBuf::from("/t/Untitled(2)"), "Paris".to_owned()),
        ]);
        let albums = plan(
            &[
                "/t/Photos from 2020/a.jpg",
                "/t/Untitled(1)/b.jpg",
                "/t/Untitled(2)/c.jpg",
                "/t/Other/d.jpg",
            ],
            &album_names,
        );
        assert_eq!(
            albums,
            [
                ("2020".to_owned(), vec!["/t/Photos from 2020/a.jpg"]),
                (
                    "Paris".to_owned(),
                    vec!["/t/Untitled(1)/b.jpg", "/t/Untitled(2)/c.jpg"]
                ),
                ("Other".to_owned(), vec!["/t/Other/d.jpg"]),
            ]
        );
    }

    #[test]
    fn puts_everything_in_one_album() {
        let items = vec!["/p/A/a.jpg", "/p/B/b.jpg", "/q/c.jpg"];
        let albums = plan_albums(items.clone(), Mapping::Single("Everything"));
        assert_eq!(names(&albums), [("Everything", items)]);
    }

    #[test]
    fn names_files_at_the_root_after_the_root() {
        let albums = plan(&["/x.jpg"], &HashMap::new());
        assert_eq!(albums, [("/".to_owned(), vec!["/x.jpg"])]);
    }
}
