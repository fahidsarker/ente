use std::{
    mem,
    sync::{Mutex, MutexGuard, PoisonError},
};

use ente_image::{
    BoundedDecodeOptions, BoundedDecodedImage, ImageError, ImageInput,
    decode::{decode_image_from_bytes, decode_image_from_path},
    decode_bounded_reusing,
};

use crate::{
    error::{MlError, MlResult},
    indexing::ImageSource,
};

static REUSABLE_RGB: Mutex<Vec<u8>> = Mutex::new(Vec::new());

#[derive(Clone, Copy)]
enum DecodeInput<'a> {
    Path(&'a str),
    Bytes(&'a [u8]),
}

impl<'a> DecodeInput<'a> {
    fn as_image_input(self) -> ImageInput<'a> {
        match self {
            Self::Path(path) => ImageInput::Path(path),
            Self::Bytes(bytes) => ImageInput::Bytes(bytes),
        }
    }
}

pub(crate) fn decode_image(
    source: &ImageSource,
    options: BoundedDecodeOptions,
    subject: &str,
) -> MlResult<BoundedDecodedImage> {
    decode_image_reusing(source, options, subject, Vec::new())
}

pub(crate) fn decode_image_bytes(
    bytes: &[u8],
    options: BoundedDecodeOptions,
    subject: &str,
) -> MlResult<BoundedDecodedImage> {
    decode_image_input(DecodeInput::Bytes(bytes), options, subject, Vec::new())
}

pub(crate) fn decode_image_reusing(
    source: &ImageSource,
    options: BoundedDecodeOptions,
    subject: &str,
    reusable: Vec<u8>,
) -> MlResult<BoundedDecodedImage> {
    let input = match source {
        ImageSource::Path(path) => DecodeInput::Path(path),
        ImageSource::Bytes(bytes) => DecodeInput::Bytes(bytes),
    };
    decode_image_input(input, options, subject, reusable)
}

fn decode_image_input(
    input: DecodeInput<'_>,
    options: BoundedDecodeOptions,
    subject: &str,
    reusable: Vec<u8>,
) -> MlResult<BoundedDecodedImage> {
    #[cfg(all(feature = "apple-decoder", target_vendor = "apple"))]
    if let Some(decoded) = ente_image::apple_decoder::decode(&input.as_image_input(), options) {
        return Ok(decoded);
    }
    match decode_bounded_reusing(input.as_image_input(), options, reusable) {
        Err(ImageError::Decode(reason)) => {
            log::info!("Rust ML bounded decode refused: {subject} reason={reason}");
            let image = match input {
                DecodeInput::Path(path) => decode_image_from_path(path)?,
                DecodeInput::Bytes(bytes) => decode_image_from_bytes(bytes)?,
            };
            Ok(BoundedDecodedImage {
                original_dimensions: image.dimensions.clone(),
                image,
            })
        }
        result => result.map_err(MlError::from),
    }
}

pub(crate) fn take_reusable_rgb() -> Vec<u8> {
    mem::take(&mut *reusable_rgb())
}

pub(crate) fn keep_for_reuse(rgb: Vec<u8>) {
    if is_reusable(rgb.capacity()) {
        *reusable_rgb() = rgb;
    }
}

pub(crate) fn release_reusable_rgb() {
    drop(take_reusable_rgb());
}

fn is_reusable(capacity: usize) -> bool {
    let max_side = BoundedDecodeOptions::default().max_side as usize;
    !cfg!(all(feature = "apple-decoder", target_vendor = "apple"))
        && (1..=max_side * max_side * 3).contains(&capacity)
}

fn reusable_rgb() -> MutexGuard<'static, Vec<u8>> {
    REUSABLE_RGB.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_buffers_a_bounded_decode_can_fill_are_kept() {
        let max_side = BoundedDecodeOptions::default().max_side as usize;
        let rust_decoder = !cfg!(all(feature = "apple-decoder", target_vendor = "apple"));
        assert_eq!(is_reusable(max_side * max_side * 3), rust_decoder);
        assert!(!is_reusable(max_side * max_side * 3 + 1));
        assert!(!is_reusable(0));
    }
}
