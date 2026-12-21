//! Machine learning runtime, model preparation, per-file indexing, face
//! clustering, people updates, text search and face crops for Ente Photos.

pub mod runtime;

pub use runtime::{
    ArchiveFormat, ClipTextRuntime, Error, ORT_ARCHIVES, ORT_VERSION, OrtArchive, Result, Runtime,
    Selection,
};
