//! Pairing an image and a video into a Live Photo, as Ente Desktop's
//! `clusterLivePhotos` does.

use std::{cmp::Ordering, collections::HashMap, path::Path};

use crate::{
    kind::{MediaKind, name_and_extension},
    owning_folder,
};

/// The largest image or video that can be half of a Live Photo, since the
/// Live Photo zip is built in memory.
pub const MAX_COMPONENT_SIZE: u64 = 20 * 1024 * 1024;

/// How far apart the creation times of the two halves can be. One half can
/// lack time zone data, which skews it by up to a day.
const MAX_CREATION_SKEW_MICROS: i64 = 24 * 60 * 60 * 1_000_000;

/// A media file that could be half of a Live Photo.
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'a> {
    /// The planned album the file goes into.
    pub album: usize,
    pub path: &'a Path,
    pub size: u64,
    /// Whether a Takeout sidecar matched the file. immich-go writes one for
    /// both halves, so its sidecars don't count.
    pub has_sidecar: bool,
    /// Whether the file was already uploaded on its own. Two such files don't
    /// pair, but one still pairs with a new other half.
    pub uploaded_alone: bool,
}

/// An upload item after pairing. Indices point into the candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cluster {
    Single(usize),
    LivePhoto { image: usize, video: usize },
}

/// Pairs Live Photos among `candidates`. An image and a video pair when
/// they're in the same album and folder, their names match after dropping
/// the extension and Live Photo suffixes (`_3`, `_HVEC`, or Google's
/// `IMG_1.mp4.jpg` for `IMG_1.mp4`), each is at most [`MAX_COMPONENT_SIZE`],
/// and their creation times are within a day of each other, unless exactly
/// one of them has a Takeout sidecar (Takeout omits the video's). Two files
/// that were each uploaded alone don't pair.
///
/// Desktop sorts by name and only compares neighbours, which misses pairs
/// when other names sort between the halves (`IMG_1.jpg`, `IMG_10.jpg`,
/// `IMG_1_3.mov`). Here each image, in name order, takes the first unpaired
/// video it pairs with.
///
/// `creation_time` gives a candidate's creation time in epoch microseconds
/// (sidecar first, then embedded metadata). It's called at most once per
/// candidate, and only for files whose names pair.
pub fn cluster_live_photos(
    candidates: &[Candidate<'_>],
    mut creation_time: impl FnMut(usize) -> Option<i64>,
) -> Vec<Cluster> {
    let keys: Vec<SortKey<'_>> = candidates.iter().map(SortKey::new).collect();
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| keys[a].cmp(&keys[b]));

    // Videos by album, folder and name without Live Photo suffixes, in order.
    let mut videos: HashMap<(usize, &Path, &str), Vec<usize>> = HashMap::new();
    for &index in &order {
        let key = &keys[index];
        if key.kind == Some(MediaKind::Video) {
            let name = remove_live_photo_suffix(key.name, None);
            videos
                .entry((key.album, key.folder, name))
                .or_default()
                .push(index);
        }
    }

    let mut times: Vec<Option<Option<i64>>> = vec![None; candidates.len()];
    let mut time = |index: usize| *times[index].get_or_insert_with(|| creation_time(index));
    let mut partner: Vec<Option<usize>> = vec![None; candidates.len()];
    for &image in &order {
        let key = &keys[image];
        if key.kind != Some(MediaKind::Image) {
            continue;
        }
        let video = video_names(key.name)
            .filter_map(|name| videos.get(&(key.album, key.folder, name)))
            .flatten()
            .copied()
            .find(|&video| {
                partner[video].is_none() && pairs(candidates, &keys, image, video, &mut time)
            });
        if let Some(video) = video {
            partner[image] = Some(video);
            partner[video] = Some(image);
        }
    }

    // One cluster per item, placed where its first half sorts.
    let mut clusters = Vec::with_capacity(candidates.len());
    let mut done = vec![false; candidates.len()];
    for &index in &order {
        if done[index] {
            continue;
        }
        done[index] = true;
        clusters.push(match partner[index] {
            None => Cluster::Single(index),
            Some(other) => {
                done[other] = true;
                let (image, video) = if keys[index].kind == Some(MediaKind::Image) {
                    (index, other)
                } else {
                    (other, index)
                };
                Cluster::LivePhoto { image, video }
            }
        });
    }
    clusters
}

struct SortKey<'a> {
    album: usize,
    folder: &'a Path,
    file_name: &'a str,
    /// The file name without its extension.
    name: &'a str,
    kind: Option<MediaKind>,
}

impl<'a> SortKey<'a> {
    fn new(candidate: &Candidate<'a>) -> Self {
        let file_name = candidate
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        Self {
            album: candidate.album,
            folder: owning_folder(candidate.path),
            file_name,
            name: name_and_extension(file_name).0,
            kind: potential_kind(file_name),
        }
    }

    fn cmp(&self, other: &Self) -> Ordering {
        let rank = |kind: Option<MediaKind>| match kind {
            None => 0,
            Some(MediaKind::Image) => 1,
            Some(MediaKind::Video) => 2,
        };
        self.album
            .cmp(&other.album)
            .then_with(|| self.folder.cmp(other.folder))
            .then_with(|| self.name.cmp(other.name))
            .then_with(|| rank(self.kind).cmp(&rank(other.kind)))
            .then_with(|| self.file_name.cmp(other.file_name))
    }
}

/// Whether two creation times, in epoch microseconds, are close enough for
/// the halves of a Live Photo.
pub(crate) fn close_in_time(image: i64, video: i64) -> bool {
    image.abs_diff(video) < MAX_CREATION_SKEW_MICROS.unsigned_abs()
}

/// For a file that can be half of a Live Photo: its kind, and the names it
/// pairs by. For a video, its name without the extension and Live Photo
/// suffixes; for an image, each such name a video it pairs with can have.
pub(crate) fn pairing_names(file_name: &str) -> Option<(MediaKind, Vec<&str>)> {
    let kind = potential_kind(file_name)?;
    let name = name_and_extension(file_name).0;
    let names = match kind {
        MediaKind::Image => video_names(name).collect(),
        MediaKind::Video => vec![remove_live_photo_suffix(name, None)],
    };
    Some((kind, names))
}

/// The names, without Live Photo suffixes, a video that pairs with an image
/// named `name` (without extension) can have. `pairs` decides.
fn video_names(name: &str) -> impl Iterator<Item = &str> {
    let trimmed = remove_live_photo_suffix(name, None);
    // Google's `IMG_1.mp4.jpg` (`name` is `IMG_1.mp4`) pairs with `IMG_1.mp4`.
    let google = (trimmed.len() == name.len() && potential_kind(name) == Some(MediaKind::Video))
        .then(|| name_and_extension(name).0);
    std::iter::once(trimmed).chain(google)
}

/// Whether `image` and `video`, in the same album and folder, are the two
/// halves of a Live Photo.
fn pairs(
    candidates: &[Candidate<'_>],
    keys: &[SortKey<'_>],
    image: usize,
    video: usize,
    creation_time: &mut impl FnMut(usize) -> Option<i64>,
) -> bool {
    let (video_name, video_extension) = name_and_extension(keys[video].file_name);
    // Google can name the image half IMG_0001.mp4.jpg.
    let video_suffix = video_extension.map(|extension| format!(".{extension}"));
    if remove_live_photo_suffix(keys[image].name, video_suffix.as_deref())
        != remove_live_photo_suffix(video_name, None)
    {
        return false;
    }
    if candidates[image].uploaded_alone && candidates[video].uploaded_alone {
        return false;
    }

    let (image_size, video_size) = (candidates[image].size, candidates[video].size);
    if image_size > MAX_COMPONENT_SIZE || video_size > MAX_COMPONENT_SIZE {
        log::info!("Not pairing files of {image_size} and {video_size} bytes as a Live Photo");
        return false;
    }

    let image_time = creation_time(image).filter(|&time| time != 0);
    let video_time = creation_time(video).filter(|&time| time != 0);
    let same_time = image_time
        .zip(video_time)
        .is_some_and(|(f, g)| close_in_time(f, g));
    same_time || candidates[image].has_sidecar != candidates[video].has_sidecar
}

fn remove_live_photo_suffix<'a>(name: &'a str, extra: Option<&str>) -> &'a str {
    // icloud-photos-downloader appends _HVEC to Live Photo names.
    let found = if name.ends_with("_3") {
        Some(2)
    } else if name.ends_with("_HVEC") || name.ends_with("_hvec") {
        Some(5)
    } else {
        extra
            .filter(|suffix| name.ends_with(suffix) || name.ends_with(&suffix.to_lowercase()))
            .map(str::len)
    };
    match found {
        Some(length) => &name[..name.len() - length],
        None => name,
    }
}

/// The extensions Ente Desktop considers for Live Photo halves.
fn potential_kind(file_name: &str) -> Option<MediaKind> {
    const IMAGES: &[&str] = &[
        "bmp", "gif", "heic", "heif", "jpeg", "jpg", "png", "tiff", "webp",
    ];
    const VIDEOS: &[&str] = &[
        "3g2", "3gp", "avi", "flv", "m4v", "mkv", "mov", "mp", "mp4", "mpg", "ogv", "webm", "wmv",
    ];
    let extension = name_and_extension(file_name).1?.to_ascii_lowercase();
    if IMAGES.contains(&extension.as_str()) {
        Some(MediaKind::Image)
    } else if VIDEOS.contains(&extension.as_str()) {
        Some(MediaKind::Video)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: i64 = 60 * 60 * 1_000_000;

    struct File {
        album: usize,
        path: &'static str,
        size: u64,
        sidecar: bool,
        uploaded_alone: bool,
        time: Option<i64>,
    }

    fn file(path: &'static str) -> File {
        File {
            album: 0,
            path,
            size: 1024,
            sidecar: false,
            uploaded_alone: false,
            time: Some(1_600_000_000_000_000),
        }
    }

    fn cluster(files: &[File]) -> Vec<Cluster> {
        let candidates: Vec<Candidate<'_>> = files
            .iter()
            .map(|file| Candidate {
                album: file.album,
                path: Path::new(file.path),
                size: file.size,
                has_sidecar: file.sidecar,
                uploaded_alone: file.uploaded_alone,
            })
            .collect();
        cluster_live_photos(&candidates, |index| files[index].time)
    }

    fn live(image: usize, video: usize) -> Cluster {
        Cluster::LivePhoto { image, video }
    }

    #[test]
    fn pairs_an_image_and_a_video_with_the_same_name() {
        assert_eq!(
            cluster(&[
                file("/a/IMG_0001.MOV"),
                file("/a/IMG_0002.jpg"),
                file("/a/IMG_0001.HEIC"),
            ]),
            [live(2, 0), Cluster::Single(1)]
        );
    }

    #[test]
    fn files_uploaded_alone_pair_only_with_new_ones() {
        let mut files = [file("/a/IMG_1.heic"), file("/a/IMG_1.mov")];
        files[0].uploaded_alone = true;
        assert_eq!(cluster(&files), [live(0, 1)]);
        files[1].uploaded_alone = true;
        assert_eq!(cluster(&files), [Cluster::Single(0), Cluster::Single(1)]);
    }

    #[test]
    fn pairs_live_photo_suffixes() {
        assert_eq!(
            cluster(&[file("/a/IMG_1.jpg"), file("/a/IMG_1_3.mov")]),
            [live(0, 1)]
        );
        assert_eq!(
            cluster(&[file("/a/IMG_2_HVEC.mov"), file("/a/IMG_2.heic")]),
            [live(1, 0)]
        );
        assert_eq!(
            cluster(&[file("/a/IMG_7.MP4.jpg"), file("/a/IMG_7.MP4")]),
            [live(0, 1)]
        );
        assert_eq!(
            cluster(&[file("/a/IMG_4.mp4.jpg"), file("/a/IMG_4.MP4")]),
            [live(0, 1)]
        );
    }

    #[test]
    fn pairs_halves_when_other_names_sort_between_them() {
        // Byte order puts `IMG_0001` < `IMG_00010` < `IMG_0001_3`.
        assert_eq!(
            cluster(&[
                file("/a/IMG_0001.jpg"),
                file("/a/IMG_00010.jpg"),
                file("/a/IMG_0001_3.mov"),
            ]),
            [live(0, 2), Cluster::Single(1)]
        );
        assert_eq!(
            cluster(&[
                file("/a/IMG_2_HVEC.mov"),
                file("/a/IMG_2.heic"),
                file("/a/IMG_20.heic"),
                file("/a/IMG_2A.heic"),
            ]),
            [live(1, 0), Cluster::Single(2), Cluster::Single(3)]
        );
        // `IMG_7` < `IMG_7.5` < `IMG_7.MP4`.
        assert_eq!(
            cluster(&[
                file("/a/IMG_7.MP4.jpg"),
                file("/a/IMG_7.5.jpg"),
                file("/a/IMG_7.MP4"),
            ]),
            [live(0, 2), Cluster::Single(1)]
        );
        // An image named like a video pairs with the video of the same name.
        // Clusters come in name order: `IMG_8.avi` < `IMG_8.mp4`.
        assert_eq!(
            cluster(&[
                file("/a/IMG_8.mp4.jpg"),
                file("/a/IMG_8.avi.mov"),
                file("/a/IMG_8.mp4.mov"),
            ]),
            [Cluster::Single(1), live(0, 2)]
        );
    }

    #[test]
    fn pairs_each_image_with_a_video_it_matches() {
        let day = |path: &'static str, days: i64| {
            let mut file = file(path);
            file.time = file.time.map(|time| time + days * 24 * HOUR);
            file
        };
        assert_eq!(
            cluster(&[
                day("/a/IMG_1.jpg", 0),
                day("/a/IMG_1_3.jpg", 2),
                day("/a/IMG_1.mov", 0),
                day("/a/IMG_1_3.mov", 2),
            ]),
            [live(0, 2), live(1, 3)]
        );
        // A video sorting before its image still pairs.
        assert_eq!(
            cluster(&[file("/a/IMG_5_3.jpg"), file("/a/IMG_5.mov")]),
            [live(0, 1)]
        );
    }

    #[test]
    fn asks_for_each_creation_time_once() {
        let mut calls = Vec::new();
        let paths = ["/a/IMG_1.jpg", "/a/IMG_1_3.jpg", "/a/IMG_1.mov", "/a/b.png"];
        let candidates: Vec<Candidate<'_>> = paths
            .iter()
            .map(|path| Candidate {
                album: 0,
                path: Path::new(path),
                size: 1,
                has_sidecar: false,
                uploaded_alone: false,
            })
            .collect();
        let clusters = cluster_live_photos(&candidates, |index| {
            calls.push(index);
            None
        });
        assert_eq!(clusters.len(), 4);
        calls.sort_unstable();
        assert_eq!(calls, [0, 1, 2]);
    }

    #[test]
    fn does_not_pair_two_images_or_unknown_kinds() {
        assert_eq!(
            cluster(&[file("/a/IMG_1.jpg"), file("/a/IMG_1.png")]),
            [Cluster::Single(0), Cluster::Single(1)]
        );
        assert_eq!(
            cluster(&[file("/a/IMG_1.dng"), file("/a/IMG_1.mov")]),
            [Cluster::Single(0), Cluster::Single(1)]
        );
    }

    #[test]
    fn does_not_pair_across_folders_or_albums() {
        assert_eq!(
            cluster(&[file("/a/IMG_1.jpg"), file("/b/IMG_1.mov")]),
            [Cluster::Single(0), Cluster::Single(1)]
        );
        let mut other_album = file("/a/IMG_1.mov");
        other_album.album = 1;
        assert_eq!(
            cluster(&[file("/a/IMG_1.jpg"), other_album]),
            [Cluster::Single(0), Cluster::Single(1)]
        );
    }

    #[test]
    fn pairs_within_a_folder_when_same_named_folders_merge() {
        assert_eq!(
            cluster(&[
                file("/a/Trip/IMG_1.jpg"),
                file("/b/Trip/IMG_1.jpg"),
                file("/a/Trip/IMG_1.mov"),
                file("/b/Trip/IMG_1.mov"),
            ]),
            [live(0, 2), live(1, 3)]
        );
    }

    #[test]
    fn pairs_files_in_an_export_metadata_folder_with_their_parent() {
        assert_eq!(
            cluster(&[file("/a/IMG_1.jpg"), file("/a/metadata/IMG_1.mov")]),
            [live(0, 1)]
        );
    }

    #[test]
    fn does_not_pair_large_halves() {
        let mut large = file("/a/IMG_1.mov");
        large.size = MAX_COMPONENT_SIZE + 1;
        assert_eq!(
            cluster(&[file("/a/IMG_1.jpg"), large]),
            [Cluster::Single(0), Cluster::Single(1)]
        );
        let mut limit = file("/a/IMG_1.mov");
        limit.size = MAX_COMPONENT_SIZE;
        assert_eq!(cluster(&[file("/a/IMG_1.jpg"), limit]), [live(0, 1)]);
    }

    #[test]
    fn names_files_as_they_pair() {
        let names = |file_name| pairing_names(file_name);
        assert_eq!(
            names("IMG_1_HVEC.mov"),
            Some((MediaKind::Video, vec!["IMG_1"]))
        );
        assert_eq!(
            names("IMG_1_3.jpg"),
            Some((MediaKind::Image, vec!["IMG_1"]))
        );
        assert_eq!(
            names("IMG_7.MP4.jpg"),
            Some((MediaKind::Image, vec!["IMG_7.MP4", "IMG_7"]))
        );
        assert_eq!(names("IMG_1.dng"), None);
    }

    #[test]
    fn needs_close_creation_times_unless_one_half_has_a_sidecar() {
        let skewed = |sidecar: bool| {
            let mut video = file("/a/IMG_1.mov");
            video.time = video.time.map(|time| time + 25 * HOUR);
            video.sidecar = sidecar;
            video
        };
        let image = |sidecar: bool| {
            let mut image = file("/a/IMG_1.jpg");
            image.sidecar = sidecar;
            image
        };
        let close = {
            let mut video = file("/a/IMG_1.mov");
            video.time = video.time.map(|time| time + 23 * HOUR);
            video
        };
        let single = [Cluster::Single(0), Cluster::Single(1)];
        assert_eq!(cluster(&[image(false), close]), [live(0, 1)]);
        assert_eq!(cluster(&[image(false), skewed(false)]), single);
        assert_eq!(cluster(&[image(true), skewed(true)]), single);
        assert_eq!(cluster(&[image(true), skewed(false)]), [live(0, 1)]);
        assert_eq!(cluster(&[image(false), skewed(true)]), [live(0, 1)]);

        let mut undated = file("/a/IMG_1.mov");
        undated.time = None;
        assert_eq!(cluster(&[image(false), undated]), single);
        let mut undated = file("/a/IMG_1.mov");
        undated.time = None;
        assert_eq!(cluster(&[image(true), undated]), [live(0, 1)]);
    }
}
