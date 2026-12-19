//! Why an upload didn't go through.

use ente_core::{crypto, http};

/// A failure that every other file would run into too, so the run stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Fatal {
    #[error("session expired")]
    SessionExpired,
    #[error("subscription expired")]
    SubscriptionExpired,
    #[error("storage limit exceeded")]
    StorageFull,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Fatal(#[from] Fatal),
    #[error("larger than the available storage")]
    LargerThanAvailableStorage,
    #[error("object storage returned no ETag")]
    MissingETag,
    #[error("object storage could not assemble the uploaded parts")]
    MultipartIncomplete,
    #[error("the file changed while it was being uploaded")]
    Changed,
    #[error("the encrypted data does not decrypt to the original")]
    Corrupted,
    #[error("the file name is not UTF-8")]
    FileName,
    #[error("invalid server response: {0}")]
    InvalidResponse(&'static str),
    #[error(transparent)]
    Http(http::Error),
    #[error(transparent)]
    Collections(ente_collections::Error),
    #[error(transparent)]
    Crypto(#[from] crypto::Error),
    #[error(transparent)]
    LivePhoto(#[from] ente_live_photo::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Task(#[from] tokio::task::JoinError),
}

impl Error {
    /// What a failed Ente API request means. Not for object storage, whose
    /// statuses say nothing about the account.
    pub(crate) fn from_api(error: http::Error) -> Self {
        match error.status_code() {
            Some(401) => Fatal::SessionExpired.into(),
            Some(402) => Fatal::SubscriptionExpired.into(),
            Some(426) => Fatal::StorageFull.into(),
            Some(413) => Self::LargerThanAvailableStorage,
            _ => Self::Http(error),
        }
    }

    pub(crate) fn from_collections(error: ente_collections::Error) -> Self {
        match error {
            ente_collections::Error::Http(error) => Self::from_api(error),
            error => Self::Collections(error),
        }
    }
}

/// Runs CPU and file system work off the async threads.
pub(crate) async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, Error> + Send + 'static,
) -> Result<T, Error> {
    tokio::task::spawn_blocking(work).await?
}
