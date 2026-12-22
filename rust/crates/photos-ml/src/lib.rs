//! Machine learning runtime, model preparation, per-file indexing, face
//! clustering, people updates, text search and face crops for Ente Photos.

pub mod batch;
pub mod caption;
pub mod cluster;
pub mod convert;
pub mod crop;
pub mod index;
mod library_validation;
pub mod runtime;
pub mod search;
pub mod select;
pub mod source;

pub use ente_assets::{AssetDownloadProgress, download::CancellationToken};
pub use runtime::{
    ArchiveFormat, ClipTextRuntime, Config, Error, Execution, FaceDetector, ORT_ARCHIVES,
    ORT_VERSION, OrtArchive, Result, Runtime, Selection,
};

#[cfg(test)]
pub(crate) fn test_session(origin: String) -> ente_core::Session {
    let mut config = ente_core::http::ApiConfig::new(origin);
    config.auth = Some(ente_core::http::Auth::User("tok".to_owned()));
    ente_core::Session::new(
        config,
        7,
        ente_core::crypto::Key::generate(),
        ente_core::crypto::Key::generate(),
        ente_core::crypto::SecretKey::generate(),
        None,
    )
    .unwrap()
}
