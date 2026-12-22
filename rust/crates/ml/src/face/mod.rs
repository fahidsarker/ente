mod align;
mod detect;
mod embed;
pub mod thumbnail;
mod tiled;

pub(crate) use align::{run_face_alignment, run_face_alignment_in_parallel};
pub use detect::FaceDetectorFormatError;
pub(crate) use detect::check_face_detector_signature;
pub(crate) use detect::run_face_detection;
pub(crate) use embed::run_face_embedding;
pub(crate) use tiled::run_tiled_face_detection;

const FACE_INPUT_SIZE: u32 = 112;
