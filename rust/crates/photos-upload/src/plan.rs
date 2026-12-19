//! Which album each file goes into, as Ente Desktop decides for dropped
//! folders.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use crate::{
    kind::MediaKind,
    live::{close_in_time, pairing_names},
    owning_folder,
    takeout::{SidecarSource, Sidecars},
};

/// The files planned for one album, in the order they were given.
#[derive(Debug, PartialEq, Eq)]
pub struct Album<T> {
    pub name: String,
    pub items: Vec<T>,
}

/// How files map to albums.
#[derive(Clone, Copy, Debug)]
pub enum Mapping<'a> {
    /// A file whose immich-go sidecar lists albums goes into each of them.
    /// Otherwise, under a folder in `archives` (immich-go archives given as
    /// roots), into one album named after that folder. Otherwise one album
    /// per folder that directly holds files, named after the folder, or after
    /// the title in the folder's Takeout `metadata.json` (`album_names`,
    /// keyed by folder path). An export's `metadata` subfolder belongs to its
    /// parent. Files given directly, without a folder, go into the album of
    /// the folder that holds them.
    ///
    /// In an archive, a Live Photo video without albums goes into those of
    /// the image it pairs with by name in its folder.
    Folders {
        album_names: &'a HashMap<PathBuf, String>,
        sidecars: &'a Sidecars,
        archives: &'a [PathBuf],
    },
    /// Every file into one album.
    Single(&'a str),
}

/// Groups `items` (absolute paths) into albums by `mapping`. A file in several
/// albums is in each of them. Albums with the same name merge, and come out
/// in the order their first file was given.
pub fn plan_albums<T: AsRef<Path> + Clone>(items: Vec<T>, mapping: Mapping<'_>) -> Vec<Album<T>> {
    let names: Vec<Vec<String>> = match mapping {
        Mapping::Single(name) => vec![vec![name.to_owned()]; items.len()],
        Mapping::Folders {
            album_names,
            sidecars,
            archives,
        } => {
            let paths: Vec<&Path> = items.iter().map(AsRef::as_ref).collect();
            album_lists(&paths, album_names, sidecars, archives)
        }
    };
    let mut albums: Vec<Album<T>> = Vec::new();
    let mut index_by_name: HashMap<String, usize> = HashMap::new();
    for (item, names) in items.into_iter().zip(names) {
        for name in names {
            let index = *index_by_name.entry(name).or_insert_with_key(|name| {
                albums.push(Album {
                    name: name.clone(),
                    items: Vec::new(),
                });
                albums.len() - 1
            });
            albums[index].items.push(item.clone());
        }
    }
    albums
}

/// The albums of each of `paths`, by [`Mapping::Folders`].
fn album_lists(
    paths: &[&Path],
    album_names: &HashMap<PathBuf, String>,
    sidecars: &Sidecars,
    archives: &[PathBuf],
) -> Vec<Vec<String>> {
    let found: Vec<_> = paths.iter().map(|path| sidecars.find(path)).collect();
    let mut listed: Vec<&[String]> = found
        .iter()
        .map(|sidecar| sidecar.map_or(&[][..], |s| s.albums.as_slice()))
        .collect();
    let times: Vec<Option<i64>> = found
        .iter()
        .map(|sidecar| sidecar.and_then(|s| s.creation_time))
        .collect();
    fn pairing(path: &Path) -> Option<(MediaKind, Vec<&str>)> {
        pairing_names(path.file_name()?.to_str()?)
    }
    // Images with albums by folder and the names they pair by.
    let mut by_image: HashMap<(&Path, &str), Vec<usize>> = HashMap::new();
    for (index, path) in paths.iter().enumerate() {
        if let Some((MediaKind::Image, names)) = pairing(path).filter(|_| !listed[index].is_empty())
        {
            for name in names {
                by_image
                    .entry((owning_folder(path), name))
                    .or_default()
                    .push(index);
            }
        }
    }
    for (video, path) in paths.iter().enumerate() {
        if !listed[video].is_empty() || archive(path, archives).is_none() {
            continue;
        }
        let Some((MediaKind::Video, names)) = pairing(path) else {
            continue;
        };
        // The images it could pair with. Only immich-go sidecars list albums,
        // so their dates have to be close, as when pairing, unless the video
        // has a Takeout sidecar.
        let takeout = found[video].is_some_and(|s| s.source == SidecarSource::Takeout);
        let images: Vec<usize> = names
            .iter()
            .filter_map(|&name| by_image.get(&(owning_folder(path), name)))
            .flatten()
            .copied()
            .filter(|&image| match (times[image], times[video]) {
                (Some(image), Some(video)) => takeout || close_in_time(image, video),
                _ => true,
            })
            .collect();
        // The image with the same name, else the only album list there is.
        let same_name = images
            .iter()
            .find(|&&image| stem(paths[image]) == stem(path));
        let only = match images.split_first() {
            Some((first, rest)) if rest.iter().all(|&other| listed[other] == listed[*first]) => {
                Some(first)
            }
            _ => None,
        };
        if let Some(&image) = same_name.or(only) {
            listed[video] = listed[image];
        }
    }
    paths
        .iter()
        .zip(listed)
        .map(|(path, albums)| {
            if !albums.is_empty() {
                albums.to_vec()
            } else if let Some(root) = archive(path, archives) {
                vec![folder_name(root)]
            } else {
                vec![folder_album_name(path, album_names)]
            }
        })
        .collect()
}

/// The file name of `path` without its extension.
fn stem(path: &Path) -> &str {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    crate::kind::name_and_extension(file_name).0
}

/// The first of `archives` that holds `path`.
fn archive<'a>(path: &Path, archives: &'a [PathBuf]) -> Option<&'a Path> {
    archives
        .iter()
        .find(|archive| path.starts_with(archive))
        .map(PathBuf::as_path)
}

fn folder_album_name(path: &Path, album_names: &HashMap<PathBuf, String>) -> String {
    let folder = owning_folder(path);
    if let Some(name) = album_names.get(folder) {
        return name.clone();
    }
    folder_name(folder)
}

fn folder_name(folder: &Path) -> String {
    match folder.file_name() {
        Some(name) => name.to_string_lossy().into_owned(),
        // A file at the file system root has no folder name.
        None => folder.to_string_lossy().into_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::takeout::{Sidecar, SidecarSource};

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
        plan_archives(items, album_names, &Sidecars::new(), &[])
    }

    fn plan_archives(
        items: &[&'static str],
        album_names: &HashMap<PathBuf, String>,
        sidecars: &Sidecars,
        archives: &[&str],
    ) -> Vec<(String, Vec<&'static str>)> {
        let archives: Vec<PathBuf> = archives.iter().map(PathBuf::from).collect();
        let mapping = Mapping::Folders {
            album_names,
            sidecars,
            archives: &archives,
        };
        plan_albums(items.to_vec(), mapping)
            .into_iter()
            .map(|album| (album.name, album.items))
            .collect()
    }

    /// immich-go sidecars listing albums for media files.
    fn immich_go(files: &[(&str, &[&str])]) -> Sidecars {
        let mut sidecars = Sidecars::new();
        for (path, albums) in files {
            let sidecar = Sidecar {
                source: SidecarSource::ImmichGo,
                albums: albums.iter().map(|name| (*name).to_owned()).collect(),
                ..Sidecar::default()
            };
            sidecars.insert(Path::new(&format!("{path}.JSON")), sidecar);
        }
        sidecars
    }

    #[test]
    fn puts_files_into_the_albums_their_sidecars_list() {
        let sidecars = immich_go(&[
            ("/x/2023/2023-10/a.jpg", &["Rome", "Best"]),
            ("/x/2023/2023-10/b.jpg", &[]),
            ("/x/2023/2023-11/c.heic", &["Best"]),
        ]);
        let items = [
            "/x/2023/2023-10/a.jpg",
            "/x/2023/2023-10/b.jpg",
            "/x/2023/2023-11/c.heic",
            "/x/2023/2023-11/c.mov",
            "/x/no-date/d.jpg",
            "/y/2020/e.jpg",
        ];
        assert_eq!(
            plan_archives(&items, &HashMap::new(), &sidecars, &["/x"]),
            [
                ("Rome".to_owned(), vec!["/x/2023/2023-10/a.jpg"]),
                (
                    "Best".to_owned(),
                    vec![
                        "/x/2023/2023-10/a.jpg",
                        "/x/2023/2023-11/c.heic",
                        // A Live Photo's video follows its image.
                        "/x/2023/2023-11/c.mov"
                    ]
                ),
                (
                    "x".to_owned(),
                    vec!["/x/2023/2023-10/b.jpg", "/x/no-date/d.jpg"]
                ),
                ("2020".to_owned(), vec!["/y/2020/e.jpg"]),
            ]
        );
        // Without archives, folders are albums, unless a sidecar lists some.
        assert_eq!(
            plan_archives(&items[1..2], &HashMap::new(), &sidecars, &[]),
            [("2023-10".to_owned(), vec!["/x/2023/2023-10/b.jpg"])]
        );
        // A video goes with the image of the same name, and otherwise only
        // where its images agree.
        let sidecars = immich_go(&[
            ("/x/a/IMG_1.jpg", &["A"]),
            ("/x/a/IMG_1_3.jpg", &["B"]),
            ("/x/b/IMG_1.jpg", &["A"]),
            ("/x/b/IMG_1_3.jpg", &["B"]),
        ]);
        let items = [
            "/x/a/IMG_1.jpg",
            "/x/a/IMG_1_3.jpg",
            "/x/a/IMG_1_3.mov",
            "/x/b/IMG_1.jpg",
            "/x/b/IMG_1_3.jpg",
            "/x/b/IMG_1_HVEC.mov",
        ];
        assert_eq!(
            plan_archives(&items, &HashMap::new(), &sidecars, &["/x"]),
            [
                ("A".to_owned(), vec!["/x/a/IMG_1.jpg", "/x/b/IMG_1.jpg"]),
                (
                    "B".to_owned(),
                    vec!["/x/a/IMG_1_3.jpg", "/x/a/IMG_1_3.mov", "/x/b/IMG_1_3.jpg"]
                ),
                ("x".to_owned(), vec!["/x/b/IMG_1_HVEC.mov"]),
            ]
        );

        // Only images whose dates are close enough to pair count.
        const DAY: i64 = 24 * 60 * 60 * 1_000_000;
        let dated = |video: SidecarSource| {
            let mut sidecars = Sidecars::new();
            for (path, source, albums, day) in [
                ("/x/c/IMG_1.jpg.JSON", SidecarSource::ImmichGo, vec!["A"], 1),
                (
                    "/x/c/IMG_1_3.jpg.JSON",
                    SidecarSource::ImmichGo,
                    vec!["B"],
                    3,
                ),
                ("/x/c/IMG_1.mov.JSON", video, Vec::new(), 3),
            ] {
                let sidecar = Sidecar {
                    source,
                    albums: albums.into_iter().map(str::to_owned).collect(),
                    creation_time: Some(day * DAY),
                    ..Sidecar::default()
                };
                sidecars.insert(Path::new(path), sidecar);
            }
            sidecars
        };
        let sidecars = dated(SidecarSource::ImmichGo);
        let items = ["/x/c/IMG_1.jpg", "/x/c/IMG_1_3.jpg", "/x/c/IMG_1.mov"];
        assert_eq!(
            plan_archives(&items, &HashMap::new(), &sidecars, &["/x"]),
            [
                ("A".to_owned(), vec!["/x/c/IMG_1.jpg"]),
                ("B".to_owned(), vec!["/x/c/IMG_1_3.jpg", "/x/c/IMG_1.mov"]),
            ]
        );
        // A Takeout half pairs whatever the dates, as in `live`.
        let sidecars = dated(SidecarSource::Takeout);
        assert_eq!(
            plan_archives(&items, &HashMap::new(), &sidecars, &["/x"])[0],
            ("A".to_owned(), vec!["/x/c/IMG_1.jpg", "/x/c/IMG_1.mov"])
        );

        let items = vec!["/x/2023/2023-10/a.jpg", "/x/no-date/d.jpg"];
        let albums = plan_albums(items.clone(), Mapping::Single("Everything"));
        assert_eq!(names(&albums), [("Everything", items)]);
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
