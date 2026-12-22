//! Tiled face detection: the usual full-image pass plus overlapping tiles of
//! large images, so that faces too small for the full-image pass are found.

use crate::{
    error::MlResult,
    postprocess::{MAX_DETECTIONS_PER_IMAGE, calculate_iou},
    preprocess::{self, Region, YoloInput},
    runtime::MlRuntimeView,
    types::{DecodedImage, Dimensions, FaceDetection},
};

use super::detect::{IOU_THRESHOLD, run_face_detection};

/// Images whose long side is at most this many pixels are not tiled.
pub(crate) const TILING_MIN_LONG_SIDE: u32 = 1280;
/// The side of a tile, in pixels of the image, before it is resized to the
/// detector input. Grids bigger than [`MAX_TILES`] use bigger tiles, which is
/// the same as downscaling the image first.
pub(crate) const TILE_SIDE: u32 = 1280;
/// The share of a tile that overlaps its neighbour, at least.
pub(crate) const TILE_OVERLAP: f64 = 0.2;
pub(crate) const MAX_TILES: usize = 16;
/// Faces found only in a tile are kept when their shorter side is at least
/// this many pixels of the original image.
pub(crate) const MIN_TILE_FACE_SIDE: f32 = 32.0;
/// Detections this close to an edge between tiles, as a share of the tile,
/// are cut off by it and left to the neighbouring tile.
const INNER_EDGE_MARGIN: f32 = 0.01;

/// A tile of the image, and which of its edges border another tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tile {
    pub(crate) region: Region,
    inner_left: bool,
    inner_top: bool,
    inner_right: bool,
    inner_bottom: bool,
}

/// The tiles of a `width` × `height` image: none when it is small enough for
/// the full-image pass alone.
pub(crate) fn plan_tiles(width: u32, height: u32) -> Vec<Tile> {
    if width.max(height) <= TILING_MIN_LONG_SIDE {
        return Vec::new();
    }
    let side = tile_side(width, height);
    let columns = axis_positions(width, side);
    let rows = axis_positions(height, side);
    let mut tiles = Vec::with_capacity(columns.len() * rows.len());
    for &(y, tile_height) in &rows {
        for &(x, tile_width) in &columns {
            tiles.push(Tile {
                region: Region {
                    x,
                    y,
                    width: tile_width,
                    height: tile_height,
                },
                inner_left: x > 0,
                inner_top: y > 0,
                inner_right: x + tile_width < width,
                inner_bottom: y + tile_height < height,
            });
        }
    }
    tiles
}

/// The smallest tile side, at least [`TILE_SIDE`], whose grid has at most
/// [`MAX_TILES`] tiles.
fn tile_side(width: u32, height: u32) -> u32 {
    let mut best = u32::MAX;
    for columns in 1..=MAX_TILES {
        let rows = MAX_TILES / columns;
        let side = TILE_SIDE
            .max(side_covering(width, columns))
            .max(side_covering(height, rows));
        best = best.min(side);
    }
    best
}

/// The smallest tile side for which `count` tiles overlapping by
/// [`TILE_OVERLAP`] cover `length` pixels.
fn side_covering(length: u32, count: usize) -> u32 {
    let span = 1.0 + (1.0 - TILE_OVERLAP) * (count as f64 - 1.0);
    (f64::from(length) / span).ceil() as u32
}

/// Where tiles of `side` pixels start along an axis of `length` pixels, and
/// how long they are, spread evenly from one end to the other.
fn axis_positions(length: u32, side: u32) -> Vec<(u32, u32)> {
    if length <= side {
        return vec![(0, length)];
    }
    let stride = f64::from(side) * (1.0 - TILE_OVERLAP);
    // The tolerance keeps rounding from adding a tile `tile_side` did not plan.
    let count = 1 + (f64::from(length - side) / stride - 1e-9).ceil() as u32;
    let travel = f64::from(length - side);
    (0..count)
        .map(|index| {
            let start = (travel * f64::from(index) / f64::from(count - 1)).round() as u32;
            (start, side)
        })
        .collect()
}

impl Tile {
    /// Maps a detection relative to the tile to the whole image, or drops it
    /// when an inner edge cuts it or it is smaller than
    /// [`MIN_TILE_FACE_SIDE`].
    fn map_to_image(
        &self,
        mut detection: FaceDetection,
        image: &Dimensions,
        original: &Dimensions,
    ) -> Option<FaceDetection> {
        let [x_min, y_min, x_max, y_max] = detection.box_xyxy;
        if (self.inner_left && x_min <= INNER_EDGE_MARGIN)
            || (self.inner_top && y_min <= INNER_EDGE_MARGIN)
            || (self.inner_right && x_max >= 1.0 - INNER_EDGE_MARGIN)
            || (self.inner_bottom && y_max >= 1.0 - INNER_EDGE_MARGIN)
        {
            return None;
        }
        let region = self.region;
        let to_x = |x: f32| {
            ((region.x as f32 + x * region.width as f32) / image.width as f32).clamp(0.0, 1.0)
        };
        let to_y = |y: f32| {
            ((region.y as f32 + y * region.height as f32) / image.height as f32).clamp(0.0, 1.0)
        };
        detection.box_xyxy = [to_x(x_min), to_y(y_min), to_x(x_max), to_y(y_max)];
        for point in &mut detection.keypoints {
            *point = [to_x(point[0]), to_y(point[1])];
        }
        let [x_min, y_min, x_max, y_max] = detection.box_xyxy;
        let shorter_side =
            ((x_max - x_min) * original.width as f32).min((y_max - y_min) * original.height as f32);
        (shorter_side >= MIN_TILE_FACE_SIDE).then_some(detection)
    }
}

/// Adds the tile detections mapped to the image to the full-image detections,
/// which are all kept as they are, so tiling only adds faces. Like the
/// detector's non-maximum suppression, tile detections are taken highest
/// score first, leaving out those overlapping a face already kept, up to the
/// usual number of faces per image.
fn merge(
    full_image: Vec<FaceDetection>,
    tiles: impl IntoIterator<Item = (Tile, Vec<FaceDetection>)>,
    image: &Dimensions,
    original: &Dimensions,
) -> Vec<FaceDetection> {
    let mut found: Vec<FaceDetection> = tiles
        .into_iter()
        .flat_map(|(tile, found)| {
            found
                .into_iter()
                .filter_map(move |detection| tile.map_to_image(detection, image, original))
        })
        .collect();
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut merged = full_image;
    for detection in found {
        if merged.len() >= MAX_DETECTIONS_PER_IMAGE {
            break;
        }
        if merged
            .iter()
            .all(|kept| calculate_iou(&kept.box_xyxy, &detection.box_xyxy) < IOU_THRESHOLD)
        {
            merged.push(detection);
        }
    }
    merged
}

/// Runs the full-image pass on `full_image`, then each tile of `decoded`,
/// and merges what they found.
pub(crate) fn run_tiled_face_detection(
    runtime: &MlRuntimeView<'_>,
    decoded: &DecodedImage,
    original: &Dimensions,
    full_image: &YoloInput,
) -> MlResult<Vec<FaceDetection>> {
    let full = run_face_detection(runtime, full_image)?;
    let tiles = plan_tiles(decoded.dimensions.width, decoded.dimensions.height);
    if tiles.is_empty() {
        return Ok(full);
    }
    let mut found = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let input = preprocess::preprocess_yolo_region(decoded, full_image.layout, tile.region)?;
        found.push((tile, run_face_detection(runtime, &input)?));
    }
    Ok(merge(full, found, &decoded.dimensions, original))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims(width: u32, height: u32) -> Dimensions {
        Dimensions { width, height }
    }

    fn face(score: f32, box_xyxy: [f32; 4]) -> FaceDetection {
        let [x_min, y_min, x_max, y_max] = box_xyxy;
        let x = |share: f32| x_min + (x_max - x_min) * share;
        let y = |share: f32| y_min + (y_max - y_min) * share;
        FaceDetection {
            score,
            box_xyxy,
            keypoints: [
                [x(0.3), y(0.4)],
                [x(0.7), y(0.4)],
                [x(0.5), y(0.6)],
                [x(0.35), y(0.8)],
                [x(0.65), y(0.8)],
            ],
        }
    }

    fn close(actual: [f32; 4], expected: [f32; 4]) {
        for (a, e) in actual.into_iter().zip(expected) {
            assert!((a - e).abs() < 1e-5, "{actual:?} != {expected:?}");
        }
    }

    fn covers(tiles: &[Tile], width: u32, height: u32) {
        for (x, y) in [(0, 0), (width - 1, height - 1), (width / 2, height / 3)] {
            assert!(
                tiles.iter().any(|tile| {
                    let r = tile.region;
                    (r.x..r.x + r.width).contains(&x) && (r.y..r.y + r.height).contains(&y)
                }),
                "({x}, {y}) is in no tile"
            );
        }
        for tile in tiles {
            let r = tile.region;
            assert!(r.x + r.width <= width && r.y + r.height <= height, "{r:?}");
        }
    }

    #[test]
    fn images_up_to_the_tile_size_are_not_tiled() {
        for (width, height) in [(1280, 1280), (1280, 720), (640, 1280), (275, 183)] {
            assert!(plan_tiles(width, height).is_empty(), "{width}x{height}");
        }
        assert!(!plan_tiles(1281, 720).is_empty());
    }

    #[test]
    fn tiles_are_tile_sized_and_overlap_by_a_fifth_or_more() {
        let tiles = plan_tiles(4032, 3024);
        assert_eq!(tiles.len(), 12, "{tiles:?}");
        covers(&tiles, 4032, 3024);
        for tile in &tiles {
            assert_eq!((tile.region.width, tile.region.height), (1280, 1280));
        }
        let columns: Vec<u32> = tiles.iter().take(4).map(|tile| tile.region.x).collect();
        assert_eq!(columns, [0, 917, 1835, 2752]);
        for pair in columns.windows(2) {
            let overlap = 1280 - (pair[1] - pair[0]);
            assert!(f64::from(overlap) >= 0.2 * 1280.0, "{columns:?}");
        }
        // A short axis takes a single tile as long as the image.
        let wide = plan_tiles(3000, 1000);
        assert!(wide.iter().all(|tile| tile.region.height == 1000));
        covers(&wide, 3000, 1000);
    }

    #[test]
    fn big_images_use_at_most_sixteen_bigger_tiles() {
        for (width, height) in [(6000, 4000), (6000, 6000), (12000, 9000)] {
            let tiles = plan_tiles(width, height);
            assert!(
                tiles.len() <= MAX_TILES,
                "{width}x{height}: {}",
                tiles.len()
            );
            covers(&tiles, width, height);
            let side = tiles[0].region.width.max(tiles[0].region.height);
            assert!(side > TILE_SIDE, "{width}x{height}: downscaled first");
        }
        let square = plan_tiles(6000, 6000);
        assert_eq!(square.len(), 16);
        assert_eq!(square[0].region.width, 1765);
        // A long thin image fits without bigger tiles.
        let strip = plan_tiles(6000, 900);
        assert_eq!(strip.len(), 6);
        covers(&strip, 6000, 900);
        assert!(strip.iter().all(|tile| tile.region.width == TILE_SIDE));
    }

    #[test]
    fn only_edges_between_tiles_are_inner() {
        let tiles = plan_tiles(2000, 1000);
        assert_eq!(tiles.len(), 2);
        let (left, right) = (tiles[0], tiles[1]);
        assert!(!left.inner_left && left.inner_right && !left.inner_top && !left.inner_bottom);
        assert!(right.inner_left && !right.inner_right);
    }

    #[test]
    fn tile_detections_map_to_the_whole_image() {
        let tiles = plan_tiles(2560, 1280);
        assert_eq!(tiles.len(), 3);
        let right = tiles[2];
        assert_eq!(right.region.x, 1280);
        let mapped = right
            .map_to_image(
                face(0.9, [0.25, 0.5, 0.5, 0.75]),
                &dims(2560, 1280),
                &dims(2560, 1280),
            )
            .unwrap();
        close(mapped.box_xyxy, [0.625, 0.5, 0.75, 0.75]);
        let [x, y] = mapped.keypoints[0];
        close(
            [x, y, 0.0, 0.0],
            [0.625 + 0.125 * 0.3, 0.5 + 0.25 * 0.4, 0.0, 0.0],
        );
        assert_eq!(mapped.score, 0.9);
    }

    #[test]
    fn detections_cut_by_an_inner_edge_are_dropped() {
        let tiles = plan_tiles(2560, 1280);
        let (image, original) = (dims(2560, 1280), dims(2560, 1280));
        // The left tile's right edge borders the right tile.
        assert!(
            tiles[0]
                .map_to_image(face(0.9, [0.9, 0.2, 1.0, 0.4]), &image, &original)
                .is_none()
        );
        // The image's own border is not an inner edge.
        assert!(
            tiles[0]
                .map_to_image(face(0.9, [0.0, 0.2, 0.1, 0.4]), &image, &original)
                .is_some()
        );
        assert!(
            tiles[1]
                .map_to_image(face(0.9, [0.005, 0.2, 0.1, 0.4]), &image, &original)
                .is_none()
        );
    }

    #[test]
    fn faces_found_only_in_tiles_need_thirty_two_original_pixels() {
        let tile = plan_tiles(2560, 1280)[0];
        let image = dims(2560, 1280);
        // 0.02 of a 1280 px tile is 25.6 px.
        let small = face(0.9, [0.4, 0.4, 0.42, 0.45]);
        assert!(tile.map_to_image(small.clone(), &image, &image).is_none());
        // The same detection in an original twice the size is big enough.
        assert!(
            tile.map_to_image(small, &image, &dims(5120, 2560))
                .is_some()
        );
        assert!(
            tile.map_to_image(face(0.9, [0.4, 0.4, 0.43, 0.45]), &image, &image)
                .is_some()
        );
    }

    #[test]
    fn merging_keeps_full_image_faces_and_suppresses_duplicates() {
        let image = dims(2560, 1280);
        let tiles = plan_tiles(2560, 1280);
        let full = vec![face(0.8, [0.1, 0.1, 0.3, 0.5])];
        let merged = merge(
            full.clone(),
            [
                // The full-image face again, a little more confident.
                (tiles[0], vec![face(0.95, [0.2, 0.1, 0.62, 0.5])]),
                // A small face the full-image pass missed, found twice where
                // tiles overlap.
                (tiles[1], vec![face(0.6, [0.7, 0.5, 0.76, 0.62])]),
                (tiles[2], vec![face(0.7, [0.2, 0.5, 0.26, 0.62])]),
            ],
            &image,
            &image,
        );
        assert_eq!(merged.len(), 2, "{merged:?}");
        assert_eq!(merged[0].score, full[0].score);
        assert_eq!(merged[0].box_xyxy, full[0].box_xyxy);
        assert_eq!(merged[1].score, 0.7);
        close(merged[1].box_xyxy, [0.6, 0.5, 0.63, 0.62]);
    }

    #[test]
    fn merging_never_drops_a_full_image_face_at_the_face_limit() {
        let image = dims(2560, 1280);
        let tiles = plan_tiles(2560, 1280);
        let full: Vec<FaceDetection> = (0..MAX_DETECTIONS_PER_IMAGE)
            .map(|index| {
                let x = index as f32 * 0.009;
                face(0.6, [x, 0.0, x + 0.005, 0.01])
            })
            .collect();
        let merged = merge(
            full.clone(),
            [(tiles[2], vec![face(0.99, [0.5, 0.5, 0.56, 0.62])])],
            &image,
            &image,
        );
        assert_eq!(merged.len(), MAX_DETECTIONS_PER_IMAGE);
        for (kept, original) in merged.iter().zip(&full) {
            assert_eq!(kept.box_xyxy, original.box_xyxy);
        }
    }
}
