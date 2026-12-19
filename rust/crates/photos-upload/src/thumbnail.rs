//! Thumbnails as Ente Desktop makes them: the long edge at most 720 px, JPEG
//! at quality 70, lowered to 50 while it's over 100 KB, and a black
//! placeholder for anything that can't be decoded.

use std::{fs::File, io::Read, path::Path};

use ente_image::{
    BoundedDecodeOptions, DecodedImage, ImageError, ImageInput, ImageResult,
    decode::decode_image_from_path_on_white, decode_bounded,
    image_compression::compress_decoded_to_jpeg,
};

use crate::video::{self, VideoTools};

/// The longest edge of a thumbnail, in pixels.
pub const MAX_DIMENSION: u32 = 720;

/// The size a thumbnail is compressed towards, in bytes.
pub const MAX_SIZE: usize = 100 * 1024;

const QUALITIES: [u8; 3] = [70, 60, 50];

const PNG_SIGNATURE: [u8; 8] = *b"\x89PNG\r\n\x1a\n";

/// Desktop's black placeholder thumbnail (300 × 150).
const PLACEHOLDER: &[u8] = include_bytes!("black-thumbnail.jpg");

/// A JPEG thumbnail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Thumbnail {
    pub jpeg: Vec<u8>,
    /// Whether it's the placeholder (the file's `hasStaticThumbnail`).
    pub is_placeholder: bool,
}

impl Thumbnail {
    /// The black placeholder.
    pub fn placeholder() -> Self {
        Self {
            jpeg: PLACEHOLDER.to_vec(),
            is_placeholder: true,
        }
    }
}

/// The thumbnail of the image at `path`, or the placeholder (logged) when it
/// can't be decoded.
pub fn image_thumbnail(path: &Path) -> Thumbnail {
    let made = decode_image(path).and_then(|image| compress(&image));
    or_placeholder(made, path)
}

/// The thumbnail of the video at `path`, from a frame `ffmpeg` extracts, or
/// the placeholder (logged) when there are no video tools or no frame
/// decodes. `hdr` comes from [`video::probe`].
pub fn video_thumbnail(tools: Option<&dyn VideoTools>, path: &Path, hdr: bool) -> Thumbnail {
    let Some(tools) = tools else {
        return Thumbnail::placeholder();
    };
    let made = video::thumbnail_frame(tools, path, hdr)
        .ok_or_else(|| ImageError::Decode("no frame".to_owned()))
        .and_then(|frame| decode_scaled(ImageInput::Bytes(&frame)))
        .and_then(|image| compress(&image));
    or_placeholder(made, path)
}

fn or_placeholder(made: ImageResult<Vec<u8>>, path: &Path) -> Thumbnail {
    match made {
        Ok(jpeg) => Thumbnail {
            jpeg,
            is_placeholder: false,
        },
        Err(error) => {
            log::info!(
                "Using the placeholder thumbnail for {}: {error}",
                path.display()
            );
            Thumbnail::placeholder()
        }
    }
}

/// Decodes JPEG and HEIC at thumbnail size, and anything else in full.
/// Transparency becomes white, as on desktop (decoding at thumbnail size drops
/// it, so PNGs only go that way when they're too large to decode in full).
fn decode_image(path: &Path) -> ImageResult<DecodedImage> {
    let full = || decode_image_from_path_on_white(path);
    let Some(input) = path.to_str().map(ImageInput::Path) else {
        return full();
    };
    if is_png(path) {
        return match full() {
            Err(ImageError::TooLarge(_)) => decode_scaled(input),
            decoded => decoded,
        };
    }
    match decode_scaled(input) {
        // Formats it doesn't handle are reported this way.
        Err(ImageError::Decode(_)) => full(),
        decoded => decoded,
    }
}

fn is_png(path: &Path) -> bool {
    let mut signature = [0; PNG_SIGNATURE.len()];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut signature))
        .is_ok_and(|()| signature == PNG_SIGNATURE)
}

/// Decodes a JPEG, HEIC or PNG at thumbnail size.
fn decode_scaled(input: ImageInput<'_>) -> ImageResult<DecodedImage> {
    let options = BoundedDecodeOptions {
        max_side: MAX_DIMENSION,
        ..BoundedDecodeOptions::default()
    };
    decode_bounded(input, options).map(|bounded| bounded.image)
}

fn compress(image: &DecodedImage) -> ImageResult<Vec<u8>> {
    smallest_jpeg(|quality| compress_decoded_to_jpeg(image, MAX_DIMENSION, quality))
}

/// Encodes at each quality in turn until the result fits [`MAX_SIZE`], or at
/// the lowest one.
fn smallest_jpeg(encode: impl Fn(u8) -> ImageResult<Vec<u8>>) -> ImageResult<Vec<u8>> {
    let [first, lower @ ..] = QUALITIES;
    let mut jpeg = encode(first)?;
    for quality in lower {
        if jpeg.len() <= MAX_SIZE {
            break;
        }
        jpeg = encode(quality)?;
    }
    Ok(jpeg)
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, ffi::OsString, io};

    use ente_image::{
        decode::decode_image_from_bytes,
        image_compression::{EncodedImageFormat, encode_rgb},
    };

    use super::*;
    use crate::video::Tool;

    fn image(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                rgb.extend(pixel(x, y));
            }
        }
        rgb
    }

    fn dimensions(jpeg: &[u8]) -> (u32, u32) {
        let decoded = decode_image_from_bytes(jpeg).unwrap();
        (decoded.dimensions.width, decoded.dimensions.height)
    }

    fn gradient(x: u32, y: u32) -> [u8; 3] {
        [(x / 12) as u8, (y / 8) as u8, 128]
    }

    #[test]
    fn scales_large_images_into_the_limits() {
        let dir = tempfile::tempdir().unwrap();
        let (width, height) = (3000, 2000);
        let rgb = image(width, height, gradient);
        for (name, format) in [
            ("large.jpg", EncodedImageFormat::Jpeg { quality: 95 }),
            ("large.png", EncodedImageFormat::Png),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, encode_rgb(&rgb, width, height, format).unwrap()).unwrap();
            let thumbnail = image_thumbnail(&path);
            assert!(!thumbnail.is_placeholder, "{name}");
            assert!(thumbnail.jpeg.len() <= MAX_SIZE, "{name}");
            assert_eq!(dimensions(&thumbnail.jpeg), (720, 480), "{name}");
        }

        // Formats without bounded decoding are decoded in full, then scaled.
        let path = dir.path().join("tall.bmp");
        let tall = image::RgbImage::from_raw(500, 1000, image(500, 1000, gradient)).unwrap();
        tall.save(&path).unwrap();
        assert_eq!(dimensions(&image_thumbnail(&path).jpeg), (360, 720));

        // Small images keep their size.
        let path = dir.path().join("small.jpg");
        let small = encode_rgb(
            &image(64, 48, gradient),
            64,
            48,
            EncodedImageFormat::Jpeg { quality: 90 },
        );
        std::fs::write(&path, small.unwrap()).unwrap();
        assert_eq!(dimensions(&image_thumbnail(&path).jpeg), (64, 48));
    }

    #[test]
    fn flattens_transparency_onto_white() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["clear.png", "clear.webp"] {
            let path = dir.path().join(name);
            // Invisible red on the left, half-transparent black on the right.
            let pixels = image::RgbaImage::from_fn(64, 32, |x, _| {
                image::Rgba(if x < 32 {
                    [255, 0, 0, 0]
                } else {
                    [0, 0, 0, 128]
                })
            });
            pixels.save(&path).unwrap();
            let decoded = decode_image_from_bytes(&image_thumbnail(&path).jpeg).unwrap();
            let pixel = |x: usize| &decoded.rgb[(16 * 64 + x) * 3..][..3];
            assert!(pixel(8).iter().all(|&c| c >= 250), "{name} {:?}", pixel(8));
            assert!(
                pixel(56).iter().all(|c| (120..=135).contains(c)),
                "{name} {:?}",
                pixel(56)
            );
        }
    }

    #[test]
    fn uses_the_placeholder_for_undecodable_images() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("broken.jpg");
        std::fs::write(&path, b"\xff\xd8 not really a jpeg").unwrap();
        assert_eq!(image_thumbnail(&path), Thumbnail::placeholder());
        assert_eq!(
            image_thumbnail(&dir.path().join("missing.png")),
            Thumbnail::placeholder()
        );

        let placeholder = Thumbnail::placeholder();
        assert!(placeholder.is_placeholder);
        assert_eq!(dimensions(&placeholder.jpeg), (300, 150));
    }

    #[test]
    fn lowers_quality_while_too_large() {
        let sizes = |sizes: [usize; 3]| {
            let asked = Cell::new(0);
            let jpeg = smallest_jpeg(|quality| {
                let index = asked.replace(asked.get() + 1);
                assert_eq!(quality, QUALITIES[index]);
                Ok(vec![0; sizes[index]])
            })
            .unwrap();
            (asked.get(), jpeg.len())
        };
        assert_eq!(sizes([MAX_SIZE, 2, 1]), (1, MAX_SIZE));
        assert_eq!(sizes([300_000, 90_000, 1]), (2, 90_000));
        assert_eq!(sizes([300_000, 280_000, 150_000]), (3, 150_000));
    }

    struct Frames(Option<Vec<u8>>);

    impl VideoTools for Frames {
        fn run(&self, tool: Tool, _: &[OsString]) -> io::Result<Vec<u8>> {
            assert_eq!(tool, Tool::Ffmpeg);
            self.0.clone().ok_or_else(|| io::Error::other("no ffmpeg"))
        }
    }

    #[test]
    fn makes_video_thumbnails_from_frames() {
        let path = Path::new("/video.mp4");
        let frame = encode_rgb(
            &image(1280, 720, gradient),
            1280,
            720,
            EncodedImageFormat::Png,
        )
        .unwrap();
        let thumbnail = video_thumbnail(Some(&Frames(Some(frame))), path, false);
        assert!(!thumbnail.is_placeholder);
        assert!(thumbnail.jpeg.len() <= MAX_SIZE);
        assert_eq!(dimensions(&thumbnail.jpeg), (720, 405));

        assert_eq!(video_thumbnail(None, path, false), Thumbnail::placeholder());
        assert_eq!(
            video_thumbnail(Some(&Frames(None)), path, false),
            Thumbnail::placeholder()
        );
        assert_eq!(
            video_thumbnail(Some(&Frames(Some(b"garbage".to_vec()))), path, false),
            Thumbnail::placeholder()
        );
    }
}
