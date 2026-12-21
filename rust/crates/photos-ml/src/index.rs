//! Per-file ML indexing flow, result mapping and error classification.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use ente_core::Session;
use ente_core::http::{self, Http, RetryProfile};
use ente_ml::error::{MlError, MlResult};
use ente_ml::indexing::{self, AnalyzeImageRequest, AnalyzeImageResult, ImageSource};
use ente_photos::files;
use ente_photos::ml_commit::{self, Indexed, IndexedFace, Upload};
use ente_photos::ml_data::{self, MlData};
use ente_photos::ml_db::{PET_ML_VERSION, PetBodyRow, PetFaceRow};
use ente_photos::ml_store::{self, MlStore};
use serde_json::json;

use crate::batch::RemoteMlData;
use crate::convert::{
    ConvertError, ConvertTool, JpegConverter, convert_to_jpeg, needs_jpeg_conversion,
};
use crate::runtime::Runtime;
use crate::select::IndexableFile;
use crate::source::{Source, SourceError, fetch_source};

/// Cross-client wire flag bits; keep in sync with
/// `web/packages/new/photos/services/ml/index-flags.ts`.
pub const ML_INDEX_FLAG_RUNTIME_RUST: i64 = 1 << 0;
pub const ML_INDEX_FLAG_COREML: i64 = 1 << 1;
pub const ML_INDEX_FLAG_WEBGPU: i64 = 1 << 2;

/// Computes the wire `flags` bitmask for a Rust inference result.
pub const fn index_flags(used_coreml: bool, used_webgpu: bool) -> i64 {
    ML_INDEX_FLAG_RUNTIME_RUST
        | if used_coreml { ML_INDEX_FLAG_COREML } else { 0 }
        | if used_webgpu { ML_INDEX_FLAG_WEBGPU } else { 0 }
}

/// Caller-supplied options for indexing one file.
pub struct IndexOptions<'a> {
    pub client: &'a str,
    pub pets: bool,
    pub converter: Option<Arc<dyn JpegConverter>>,
}

/// Which inference stages still need to run for a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilePlan {
    pub run_faces: bool,
    pub run_clip: bool,
    pub run_pets: bool,
}

impl FilePlan {
    pub const fn needs_inference(self) -> bool {
        self.run_faces || self.run_clip || self.run_pets
    }

    pub const fn needs_upload(self) -> bool {
        self.run_faces || self.run_clip
    }
}

/// Summary of work performed for a successfully indexed file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedStats {
    pub file_id: i64,
    pub face_count: usize,
    pub pet_face_count: usize,
    pub pet_body_count: usize,
    pub uploaded: bool,
    pub used_coreml: bool,
    pub used_webgpu: bool,
    pub flags: i64,
}

/// Retryable network or transient server error (never recorded as permanently failed).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NetworkError {
    #[error("network request failed: {0}")]
    Http(String),
    #[error("download for file {file_id} stalled after {timeout:?}")]
    Stalled { file_id: i64, timeout: Duration },
    /// File ID was returned in [`crate::batch::BatchRemoteData::unavailable`]
    /// (`errFileIDs`) so the caller defers it without overwriting remote data.
    #[error("remote ML data temporarily unavailable on server")]
    RemoteDataUnavailable,
    #[error("I/O error during network transfer: {0}")]
    Io(String),
}

/// File-inherent failure that should be recorded so subsequent runs skip the file.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PermanentFailure {
    #[error("file is too large ({size} bytes, limit {limit})")]
    TooLarge { size: u64, limit: u64 },
    #[error("unsupported file kind")]
    UnsupportedKind,
    #[error("video has no thumbnail")]
    MissingThumbnail,
    #[error("invalid Live Photo archive: {0}")]
    InvalidLivePhoto(String),
    #[error("could not decrypt file: {0}")]
    Decrypt(String),
    #[error("download rejected with HTTP {status}")]
    DownloadRejected { status: u16 },
    #[error("could not decode image: {0}")]
    Decode(String),
    #[error("image dimensions exceed decoder limit: {0}")]
    ImageTooLarge(String),
    #[error("could not process image: {0}")]
    Image(String),
    #[error("missing conversion tool `{}`", .0.binary_name())]
    ConversionUnavailable(ConvertTool),
    #[error("JPEG conversion failed: {0}")]
    ConversionFailed(String),
    #[error("upload rejected with HTTP {status}")]
    UploadRejected { status: u16 },
    #[error("invalid ML result: {0}")]
    InvalidResult(String),
}

impl PermanentFailure {
    /// Short stable reason category for grouping failures in status and summaries.
    pub const fn category(&self) -> &'static str {
        match self {
            Self::TooLarge { .. } => "too_large",
            Self::UnsupportedKind => "unsupported_kind",
            Self::MissingThumbnail => "missing_thumbnail",
            Self::InvalidLivePhoto(_) => "invalid_live_photo",
            Self::Decrypt(_) => "decrypt",
            Self::DownloadRejected { .. } => "download_rejected",
            Self::Decode(_) => "decode",
            Self::ImageTooLarge(_) => "image_too_large",
            Self::Image(_) => "image",
            Self::ConversionUnavailable(_) => "conversion_unavailable",
            Self::ConversionFailed(_) => "conversion_failed",
            Self::UploadRejected { .. } => "upload_rejected",
            Self::InvalidResult(_) => "invalid_result",
        }
    }

    /// Returns the external conversion tool that would help with this failure, if any.
    pub const fn missing_tool(&self) -> Option<ConvertTool> {
        match self {
            Self::ConversionUnavailable(tool) => Some(*tool),
            _ => None,
        }
    }
}

/// Fatal error that stops the entire indexing run immediately.
#[derive(Debug, thiserror::Error)]
pub enum FatalError {
    #[error("session expired or unauthorized")]
    Unauthorized,
    #[error("ML runtime initialization or inference failed: {0}")]
    Init(String),
    #[error("local ML store error: {0}")]
    Store(#[from] ml_store::Error),
    #[error("disk is full")]
    StorageFull,
}

/// Result of attempting to index a single file.
#[derive(Debug)]
pub enum Outcome {
    Indexed(IndexedStats),
    AlreadyIndexed,
    Conflict,
    Retry(NetworkError),
    Permanent(PermanentFailure),
    Fatal(FatalError),
}

/// Decides which inference stages need to run given any fetched remote `mldata`
/// and the local store's pet coverage.
pub fn plan_file(
    store: &MlStore,
    file_id: i64,
    existing_remote: Option<&RemoteMlData>,
    include_pets: bool,
) -> ml_store::Result<FilePlan> {
    let parsed = existing_remote.and_then(|remote| remote.parsed.as_ref());
    let has_raw = existing_remote.is_some_and(|remote| remote.raw_json.is_some());
    let has_remote_faces = parsed.is_some_and(|data| data.faces.is_some());
    let has_remote_clip = parsed.is_some_and(|data| data.clip.is_some());
    let (run_faces, run_clip) = if has_remote_faces && has_remote_clip {
        (false, false)
    } else if has_raw {
        (!has_remote_faces, !has_remote_clip)
    } else {
        (true, true)
    };
    let run_pets = include_pets
        && store
            .db()
            .get_pet_faces_for_file_ids(&[file_id], PET_ML_VERSION)?
            .is_empty();
    Ok(FilePlan {
        run_faces,
        run_clip,
        run_pets,
    })
}

/// Stores the remote face and/or CLIP parts from `existing_remote` that are
/// being reused (not freshly computed by `plan`), replacing any existing local
/// rows for those parts so the local store stays consistent with the server.
pub fn store_reused_remote_parts(
    store: &MlStore,
    existing_remote: &RemoteMlData,
    plan: FilePlan,
) -> Result<(), FatalError> {
    let Some(parsed) = existing_remote.parsed.as_ref() else {
        return Ok(());
    };
    let faces = (!plan.run_faces).then(|| parsed.faces.clone()).flatten();
    let clip = (!plan.run_clip).then(|| parsed.clip.clone()).flatten();
    if faces.is_none() && clip.is_none() {
        return Ok(());
    }
    store.put_ml_data(&[MlData {
        file_id: parsed.file_id,
        faces,
        clip,
    }])?;
    Ok(())
}

/// Runs the full per-file indexing flow: plan, short-circuit if already covered
/// remotely, fetch source bytes, run inference with one-shot RAW/HEIC JPEG
/// fallback, upload merged `mldata` with `lastUpdatedAt`, and store locally.
pub async fn index_file(
    session: &Session,
    http: &Http,
    store: &MlStore,
    runtime: &Runtime,
    file: &IndexableFile,
    existing_remote: Option<&RemoteMlData>,
    options: &IndexOptions<'_>,
) -> Outcome {
    let plan = match prepare_plan(store, file.id, existing_remote, options.pets) {
        Ok(Some(plan)) => plan,
        Ok(None) => return Outcome::AlreadyIndexed,
        Err(error) => return Outcome::Fatal(error),
    };

    let source = match fetch_source(session, http, file).await {
        Ok(source) => source,
        Err(error) => return classify_source_error(file.kind, error),
    };

    let ctx = CommitContext {
        session,
        store,
        file,
        existing_remote,
        plan,
        options,
        retry_profile: Some(RetryProfile::Background),
    };
    analyze_and_commit_with(
        &ctx,
        runtime.model_paths().clone(),
        source,
        run_analyze_blocking,
    )
    .await
}

/// Analyzes already-fetched `source` bytes and commits results to the server
/// and local store. Used by callers that pipeline fetching and inference.
pub async fn analyze_and_commit(
    session: &Session,
    store: &MlStore,
    runtime: &Runtime,
    file: &IndexableFile,
    source: Source,
    existing_remote: Option<&RemoteMlData>,
    options: &IndexOptions<'_>,
) -> Outcome {
    let plan = match prepare_plan(store, file.id, existing_remote, options.pets) {
        Ok(Some(plan)) => plan,
        Ok(None) => return Outcome::AlreadyIndexed,
        Err(error) => return Outcome::Fatal(error),
    };

    let ctx = CommitContext {
        session,
        store,
        file,
        existing_remote,
        plan,
        options,
        retry_profile: Some(RetryProfile::Background),
    };
    analyze_and_commit_with(
        &ctx,
        runtime.model_paths().clone(),
        source,
        run_analyze_blocking,
    )
    .await
}

fn prepare_plan(
    store: &MlStore,
    file_id: i64,
    existing_remote: Option<&RemoteMlData>,
    include_pets: bool,
) -> Result<Option<FilePlan>, FatalError> {
    let plan = plan_file(store, file_id, existing_remote, include_pets)?;
    if !plan.needs_inference() {
        if let Some(remote) = existing_remote {
            store_reused_remote_parts(store, remote, plan)?;
        }
        return Ok(None);
    }
    Ok(Some(plan))
}

async fn run_analyze_blocking(req: AnalyzeImageRequest) -> MlResult<AnalyzeImageResult> {
    tokio::task::spawn_blocking(move || indexing::analyze_image(req))
        .await
        .map_err(|error| MlError::Runtime(format!("inference task failed: {error}")))?
}

struct CommitContext<'a> {
    session: &'a Session,
    store: &'a MlStore,
    file: &'a IndexableFile,
    existing_remote: Option<&'a RemoteMlData>,
    plan: FilePlan,
    options: &'a IndexOptions<'a>,
    retry_profile: Option<RetryProfile>,
}

async fn analyze_and_commit_with<F, Fut>(
    ctx: &CommitContext<'_>,
    model_paths: ente_ml::ModelPaths,
    source: Source,
    mut analyze: F,
) -> Outcome
where
    F: FnMut(AnalyzeImageRequest) -> Fut,
    Fut: Future<Output = MlResult<AnalyzeImageResult>>,
{
    let result = match analyze_with_fallback(
        ctx.file.id,
        source,
        ctx.plan,
        model_paths,
        ctx.options.converter.clone(),
        &mut analyze,
    )
    .await
    {
        Ok(result) => result,
        Err(outcome) => return outcome,
    };

    let flags = index_flags(result.used_coreml, result.used_webgpu);
    let face_count = result.faces.as_ref().map_or(0, Vec::len);

    let pets = if ctx.plan.run_pets {
        match map_pets(ctx.file.id, &result) {
            Ok(pets) => Some(pets),
            Err(failure) => return Outcome::Permanent(failure),
        }
    } else {
        None
    };

    if ctx.plan.needs_upload() {
        let indexed = match map_indexed(ctx.file.id, &result, ctx.plan.run_faces, ctx.plan.run_clip)
        {
            Ok(indexed) => indexed,
            Err(failure) => return Outcome::Permanent(failure),
        };
        let upload = Upload {
            key: &ctx.file.key,
            existing: ctx
                .existing_remote
                .and_then(|remote| remote.raw_json.as_deref()),
            client: ctx.options.client,
            flags,
            last_updated_at: match ctx.existing_remote {
                Some(remote) => remote.updated_at,
                None => Some(0),
            },
        };
        let committed = match ctx.retry_profile {
            Some(profile) => {
                http::retry_if(
                    profile,
                    || ml_commit::commit(ctx.session, ctx.store, &indexed, &upload),
                    is_retryable_commit_error,
                )
                .await
            }
            None => ml_commit::commit(ctx.session, ctx.store, &indexed, &upload).await,
        };
        if let Err(error) = committed {
            return classify_commit_error(error);
        }
    }

    if let Some(remote) = ctx.existing_remote
        && let Err(error) = store_reused_remote_parts(ctx.store, remote, ctx.plan)
    {
        return Outcome::Fatal(error);
    }

    let (pet_face_count, pet_body_count) = if let Some((pet_faces, pet_bodies)) = pets {
        if let Err(error) = ctx.store.put_pets(ctx.file.id, &pet_faces, &pet_bodies) {
            return Outcome::Fatal(FatalError::Store(error));
        }
        (pet_faces.len(), pet_bodies.len())
    } else {
        (0, 0)
    };

    Outcome::Indexed(IndexedStats {
        file_id: ctx.file.id,
        face_count,
        pet_face_count,
        pet_body_count,
        uploaded: ctx.plan.needs_upload(),
        used_coreml: result.used_coreml,
        used_webgpu: result.used_webgpu,
        flags,
    })
}

async fn analyze_with_fallback<F, Fut>(
    file_id: i64,
    source: Source,
    plan: FilePlan,
    model_paths: ente_ml::ModelPaths,
    converter: Option<Arc<dyn JpegConverter>>,
    analyze: &mut F,
) -> Result<AnalyzeImageResult, Outcome>
where
    F: FnMut(AnalyzeImageRequest) -> Fut,
    Fut: Future<Output = MlResult<AnalyzeImageResult>>,
{
    let convertible_ext = source
        .extension
        .as_deref()
        .filter(|ext| needs_jpeg_conversion(ext))
        .map(str::to_owned);
    // Keep a copy of the original bytes only for formats eligible for the
    // single JPEG conversion fallback when a converter is configured, so
    // regular JPEGs/PNGs avoid copying.
    let backup = convertible_ext
        .as_ref()
        .filter(|_| converter.is_some())
        .map(|_| source.bytes.clone());

    let request = AnalyzeImageRequest {
        file_id,
        source: ImageSource::Bytes(source.bytes),
        run_faces: plan.run_faces,
        run_clip: plan.run_clip,
        run_pets: plan.run_pets,
        generate_face_crops: false,
        model_paths: model_paths.clone(),
    };
    let error = match analyze(request).await {
        Ok(result) => return Ok(result),
        Err(error) => error,
    };

    let Some(ext) = convertible_ext.filter(|_| is_decode_error(&error)) else {
        return Err(classify_ml_error(error));
    };

    let Some(converter) = converter else {
        return Err(match ConvertTool::for_current_os() {
            Some(tool) => Outcome::Permanent(PermanentFailure::ConversionUnavailable(tool)),
            None => classify_ml_error(error),
        });
    };

    let original_bytes = backup.unwrap_or_default();
    let jpeg_bytes = tokio::task::spawn_blocking(move || {
        convert_to_jpeg(converter.as_ref(), &original_bytes, &ext)
    })
    .await
    .map_err(|error| {
        Outcome::Permanent(PermanentFailure::ConversionFailed(format!(
            "conversion task failed: {error}"
        )))
    })?
    .map_err(classify_convert_error)?;

    let retry_request = AnalyzeImageRequest {
        file_id,
        source: ImageSource::Bytes(jpeg_bytes),
        run_faces: plan.run_faces,
        run_clip: plan.run_clip,
        run_pets: plan.run_pets,
        generate_face_crops: false,
        model_paths,
    };
    analyze(retry_request).await.map_err(classify_ml_error)
}

/// Maps an [`AnalyzeImageResult`] to the [`ml_commit::Indexed`] payload for the
/// requested face/CLIP stages.
pub fn map_indexed(
    file_id: i64,
    result: &AnalyzeImageResult,
    run_faces: bool,
    run_clip: bool,
) -> Result<Indexed, PermanentFailure> {
    let faces = if run_faces {
        let detected = result.faces.as_ref().ok_or_else(|| {
            PermanentFailure::InvalidResult("analysis result is missing faces".to_owned())
        })?;
        Some(
            detected
                .iter()
                .map(|face| IndexedFace {
                    face_id: face.face_id.clone(),
                    box_xyxy: face.detection.box_xyxy,
                    landmarks: face.detection.keypoints.to_vec(),
                    score: face.detection.score,
                    blur: face.blur_value,
                    embedding: face.embedding.clone(),
                })
                .collect(),
        )
    } else {
        None
    };

    let clip = if run_clip {
        let clip_result = result.clip.as_ref().ok_or_else(|| {
            PermanentFailure::InvalidResult("analysis result is missing CLIP embedding".to_owned())
        })?;
        Some(clip_result.embedding.clone())
    } else {
        None
    };

    Ok(Indexed {
        file_id,
        width: i64::from(result.decoded_image_size.width),
        height: i64::from(result.decoded_image_size.height),
        faces,
        clip,
    })
}

/// Maps pet detections from an [`AnalyzeImageResult`] to local SQLite rows.
pub fn map_pets(
    file_id: i64,
    result: &AnalyzeImageResult,
) -> Result<(Vec<PetFaceRow>, Vec<PetBodyRow>), PermanentFailure> {
    let width = i64::from(result.decoded_image_size.width);
    let height = i64::from(result.decoded_image_size.height);

    let raw_faces = result.pet_faces.as_ref().ok_or_else(|| {
        PermanentFailure::InvalidResult("analysis result is missing pet faces".to_owned())
    })?;
    let raw_bodies = result.pet_bodies.as_ref().ok_or_else(|| {
        PermanentFailure::InvalidResult("analysis result is missing pet bodies".to_owned())
    })?;

    let mut faces = Vec::with_capacity(raw_faces.len());
    for pet in raw_faces {
        let score = finite_f64(pet.detection.score)?;
        let [x_min, y_min, x_max, y_max] = pet.detection.box_xyxy.map(unit);
        let landmarks: Vec<_> = pet
            .detection
            .keypoints
            .iter()
            .map(|[x, y]| json!({ "x": unit(*x), "y": unit(*y) }))
            .collect();
        let detection_json = serde_json::to_string(&json!({
            "box": {
                "x": x_min,
                "y": y_min,
                "width": (x_max - x_min).max(0.0),
                "height": (y_max - y_min).max(0.0),
            },
            "landmarks": landmarks,
        }))
        .map_err(|error| PermanentFailure::InvalidResult(error.to_string()))?;
        faces.push(PetFaceRow {
            file_id,
            pet_face_id: pet.pet_face_id.clone(),
            detection_json,
            species: i64::from(pet.species),
            score,
            image_height: height,
            image_width: width,
            ml_version: PET_ML_VERSION,
        });
    }

    let mut bodies = Vec::with_capacity(raw_bodies.len());
    for body in raw_bodies {
        let score = finite_f64(body.detection.score)?;
        let [x_min, y_min, x_max, y_max] = body.detection.box_xyxy.map(unit);
        let detection_json = serde_json::to_string(&json!({
            "box": {
                "x": x_min,
                "y": y_min,
                "width": (x_max - x_min).max(0.0),
                "height": (y_max - y_min).max(0.0),
            },
        }))
        .map_err(|error| PermanentFailure::InvalidResult(error.to_string()))?;
        bodies.push(PetBodyRow {
            file_id,
            pet_body_id: body.pet_body_id.clone(),
            detection_json,
            species: i64::from(body.detection.coco_class),
            score,
            image_height: height,
            image_width: width,
            ml_version: PET_ML_VERSION,
        });
    }

    Ok((faces, bodies))
}

fn unit(value: f32) -> f64 {
    if value.is_nan() || value > 1.0 {
        1.0
    } else if value > 0.0 {
        f64::from(value)
    } else {
        0.0
    }
}

fn finite_f64(value: f32) -> Result<f64, PermanentFailure> {
    if value.is_finite() {
        Ok(f64::from(value))
    } else {
        Err(PermanentFailure::InvalidResult(
            "non-finite detection score".to_owned(),
        ))
    }
}

const fn is_decode_error(error: &MlError) -> bool {
    matches!(
        error,
        MlError::Decode(_) | MlError::UnsupportedImage(_) | MlError::ImageTooLarge(_)
    )
}

/// Returns whether an HTTP error represents a transient network/server failure
/// (connection/timeout/reset, 408, 429, 5xx including Cloudflare 520–524, or
/// truncated response body). 401 and other 4xx errors return `false`.
pub fn is_network_http_error(error: &http::Error) -> bool {
    match error {
        http::Error::Network(_) | http::Error::Parse(_) => true,
        http::Error::Http { status, .. } | http::Error::Api { status, .. } => {
            *status == 408 || *status == 429 || *status >= 500
        }
        #[cfg(target_os = "ios")]
        http::Error::TlsConfig(_) => true,
    }
}

fn is_retryable_commit_error(error: &ml_commit::Error) -> bool {
    matches!(
        error,
        ml_commit::Error::Data(ml_data::Error::Http(http))
            if http.status_code() != Some(401) && is_network_http_error(http)
    )
}

/// Classifies a [`SourceError`] into an indexing [`Outcome`].
pub fn classify_source_error(kind: files::Kind, error: SourceError) -> Outcome {
    match error {
        SourceError::UnsupportedKind => Outcome::Permanent(PermanentFailure::UnsupportedKind),
        SourceError::TooLarge { size, limit } => {
            Outcome::Permanent(PermanentFailure::TooLarge { size, limit })
        }
        SourceError::MissingThumbnail(_) => Outcome::Permanent(PermanentFailure::MissingThumbnail),
        SourceError::LivePhoto(error) => {
            if error.is_storage_full() {
                Outcome::Fatal(FatalError::StorageFull)
            } else {
                Outcome::Permanent(PermanentFailure::InvalidLivePhoto(error.to_string()))
            }
        }
        SourceError::Download(error) => match error {
            files::Error::Http(http) => match http.status_code() {
                Some(401) => Outcome::Fatal(FatalError::Unauthorized),
                Some(404) if kind == files::Kind::Video => {
                    Outcome::Permanent(PermanentFailure::MissingThumbnail)
                }
                Some(status) if (400..500).contains(&status) && !is_network_http_error(&http) => {
                    Outcome::Permanent(PermanentFailure::DownloadRejected { status })
                }
                _ => Outcome::Retry(NetworkError::Http(http.to_string())),
            },
            files::Error::Stalled { id, timeout } => Outcome::Retry(NetworkError::Stalled {
                file_id: id,
                timeout,
            }),
            files::Error::DownloadApiUnavailable(_) => {
                Outcome::Permanent(PermanentFailure::DownloadRejected { status: 404 })
            }
            files::Error::MissingThumbnailHeader(_) => {
                Outcome::Permanent(PermanentFailure::MissingThumbnail)
            }
            files::Error::Crypto(error) => {
                Outcome::Permanent(PermanentFailure::Decrypt(error.to_string()))
            }
            files::Error::Base64(error) => {
                Outcome::Permanent(PermanentFailure::Decrypt(error.to_string()))
            }
            files::Error::Io(error) if error.kind() == std::io::ErrorKind::StorageFull => {
                Outcome::Fatal(FatalError::StorageFull)
            }
            files::Error::Io(error) => Outcome::Retry(NetworkError::Io(error.to_string())),
            files::Error::Collections(error) => {
                Outcome::Permanent(PermanentFailure::Decrypt(error.to_string()))
            }
            files::Error::Metadata(error) => {
                Outcome::Permanent(PermanentFailure::Decrypt(error.to_string()))
            }
        },
    }
}

/// Classifies an [`MlError`] into an indexing [`Outcome`].
pub fn classify_ml_error(error: MlError) -> Outcome {
    match error {
        MlError::Decode(message) | MlError::UnsupportedImage(message) => {
            Outcome::Permanent(PermanentFailure::Decode(message))
        }
        MlError::ImageTooLarge(message) => {
            Outcome::Permanent(PermanentFailure::ImageTooLarge(message))
        }
        MlError::Image(message) => Outcome::Permanent(PermanentFailure::Image(message)),
        MlError::CorruptModel(_)
        | MlError::InvalidRequest(_)
        | MlError::Ort(_)
        | MlError::Runtime(_)
        | MlError::Preprocess(_)
        | MlError::Postprocess(_) => Outcome::Fatal(FatalError::Init(error.to_string())),
    }
}

fn classify_convert_error(error: ConvertError) -> Outcome {
    if error.is_storage_full() {
        return Outcome::Fatal(FatalError::StorageFull);
    }
    match error {
        ConvertError::ToolUnavailable(tool) => {
            Outcome::Permanent(PermanentFailure::ConversionUnavailable(tool))
        }
        ConvertError::UnsupportedPlatform | ConvertError::Failed { .. } | ConvertError::Io(_) => {
            Outcome::Permanent(PermanentFailure::ConversionFailed(error.to_string()))
        }
    }
}

/// Classifies an [`ml_commit::Error`] into an indexing [`Outcome`].
pub fn classify_commit_error(error: ml_commit::Error) -> Outcome {
    match error {
        ml_commit::Error::Data(ml_data::Error::Conflict(_)) => Outcome::Conflict,
        ml_commit::Error::Data(ml_data::Error::Http(http)) => match http.status_code() {
            Some(401) => Outcome::Fatal(FatalError::Unauthorized),
            Some(status) if (400..500).contains(&status) && !is_network_http_error(&http) => {
                Outcome::Permanent(PermanentFailure::UploadRejected { status })
            }
            _ => Outcome::Retry(NetworkError::Http(http.to_string())),
        },
        ml_commit::Error::Store(error) => Outcome::Fatal(FatalError::Store(error)),
        other => Outcome::Permanent(PermanentFailure::InvalidResult(other.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::fs;
    use std::io;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use ente_core::crypto::{Header, Key};
    use ente_ml::ModelPaths;
    use ente_ml::types::{
        AlignmentResult, ClipResult, Dimensions, FaceDetection, FaceResult, PetAlignmentResult,
        PetBodyDetection, PetBodyResult, PetFaceDetection, PetFaceResult,
    };
    use ente_photos::files::Kind;
    use ente_photos::ml_db::{CLIP_EMBEDDING_DIMENSIONS, CLIP_ML_VERSION, FACE_ML_VERSION};
    use mockito::{Matcher, Server};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::test_session as session;

    fn candidate(id: i64, name: &str) -> IndexableFile {
        IndexableFile {
            id,
            owner_id: 7,
            kind: Kind::Image,
            name: name.to_owned(),
            size: Some(100),
            key: Key::generate(),
            header: Header::from_bytes([1u8; Header::BYTES]),
            thumbnail_header: None,
        }
    }

    fn clip_vec() -> Vec<f32> {
        [0.25, -0.5].repeat(CLIP_EMBEDDING_DIMENSIONS / 2)
    }

    fn sample_face(file_id: i64) -> FaceResult {
        FaceResult {
            face_id: format!("{file_id}_10000_20000_40000_70000"),
            detection: FaceDetection {
                score: 0.92,
                box_xyxy: [0.1, 0.2, 0.4, 0.7],
                keypoints: [
                    [0.2, 0.3],
                    [0.3, 0.3],
                    [0.25, 0.4],
                    [0.21, 0.5],
                    [0.29, 0.5],
                ],
            },
            blur_value: 150.0,
            alignment: AlignmentResult {
                affine_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                center: [0.25, 0.45],
                size: 0.5,
                rotation: 0.0,
            },
            embedding: vec![0.1, -0.2, 0.3],
        }
    }

    fn sample_analysis(
        file_id: i64,
        faces: Option<Vec<FaceResult>>,
        clip: Option<Vec<f32>>,
        pets: bool,
    ) -> AnalyzeImageResult {
        AnalyzeImageResult {
            file_id,
            decoded_image_size: Dimensions {
                width: 4000,
                height: 3000,
            },
            faces,
            face_crops: None,
            clip: clip.map(|embedding| ClipResult { embedding }),
            pet_faces: pets.then(|| {
                vec![PetFaceResult {
                    detection: PetFaceDetection {
                        score: 0.88,
                        box_xyxy: [0.1, 0.1, 0.5, 0.5],
                        keypoints: [[0.2, 0.2], [0.4, 0.2], [0.3, 0.35]],
                        class_id: 0,
                    },
                    species: 0,
                    face_embedding: vec![0.1; 4],
                    pet_face_id: format!("{file_id}_pet_f1"),
                    alignment: PetAlignmentResult {
                        center: [0.3, 0.3],
                        angle: 0.0,
                        crop_size: 0.4,
                    },
                }]
            }),
            pet_bodies: pets.then(|| {
                vec![PetBodyResult {
                    detection: PetBodyDetection {
                        score: 0.81,
                        box_xyxy: [0.05, 0.1, 0.8, 0.9],
                        coco_class: 16,
                    },
                    pet_body_id: format!("{file_id}_pet_b1"),
                    body_embedding: vec![0.2; 4],
                }]
            }),
            used_coreml: true,
            used_webgpu: false,
            used_litert: false,
        }
    }

    #[test]
    fn flag_bits_match_desktop_index_flags() {
        assert_eq!(index_flags(false, false), 1);
        assert_eq!(index_flags(true, false), 3);
        assert_eq!(index_flags(false, true), 5);
        assert_eq!(index_flags(true, true), 7);
    }

    #[test]
    fn maps_faces_no_face_placeholder_clip_and_pets() {
        let with_face = sample_analysis(7, Some(vec![sample_face(7)]), Some(clip_vec()), true);
        let mapped = map_indexed(7, &with_face, true, true).unwrap();
        assert_eq!((mapped.width, mapped.height), (4000, 3000));
        assert_eq!(mapped.faces.as_ref().unwrap().len(), 1);
        assert_eq!(
            mapped.clip.as_ref().unwrap().len(),
            CLIP_EMBEDDING_DIMENSIONS
        );

        // No faces produces the `fileID_0_0_0_0` placeholder via `ml_commit`.
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let faceless = sample_analysis(8, Some(Vec::new()), Some(clip_vec()), false);
        let mapped_empty = map_indexed(8, &faceless, true, true).unwrap();
        ml_commit::store_locally(&store, &mapped_empty).unwrap();
        let rows = store
            .db()
            .get_faces_for_file_ids(&[8], FACE_ML_VERSION)
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].face_id, "8_0_0_0_0");
        assert!(!rows[0].is_detected());

        let (pet_faces, pet_bodies) = map_pets(7, &with_face).unwrap();
        assert_eq!(pet_faces.len(), 1);
        assert_eq!(pet_faces[0].species, 0);
        let face_det: Value = serde_json::from_str(&pet_faces[0].detection_json).unwrap();
        assert_eq!(face_det["landmarks"].as_array().unwrap().len(), 3);
        assert_eq!(pet_bodies.len(), 1);
        assert_eq!(pet_bodies[0].species, 16);
    }

    #[test]
    fn classifies_http_ml_and_source_errors() {
        let http_err = |status| http::Error::Http {
            status,
            path: "/files/data".to_owned(),
        };

        // 409 -> Conflict
        assert!(matches!(
            classify_commit_error(ml_commit::Error::Data(ml_data::Error::Conflict(7))),
            Outcome::Conflict
        ));
        // 401 -> Fatal(Unauthorized)
        assert!(matches!(
            classify_commit_error(ml_commit::Error::Data(ml_data::Error::Http(http_err(401)))),
            Outcome::Fatal(FatalError::Unauthorized)
        ));
        assert!(matches!(
            classify_source_error(
                Kind::Image,
                SourceError::Download(files::Error::Http(http_err(401)))
            ),
            Outcome::Fatal(FatalError::Unauthorized)
        ));
        // 400/403 -> Permanent(UploadRejected)
        for status in [400, 403, 404, 422] {
            assert!(matches!(
                classify_commit_error(ml_commit::Error::Data(ml_data::Error::Http(
                    http_err(status)
                ))),
                Outcome::Permanent(PermanentFailure::UploadRejected { status: got }) if got == status
            ));
        }
        // 500/524/429/408 -> Retry(NetworkError)
        for status in [408, 429, 500, 502, 520, 524] {
            assert!(matches!(
                classify_commit_error(ml_commit::Error::Data(ml_data::Error::Http(http_err(
                    status
                )))),
                Outcome::Retry(NetworkError::Http(_))
            ));
        }
        // Decode / TooLarge / Video 404 / CorruptModel
        assert!(matches!(
            classify_ml_error(MlError::Decode("bad jpeg".to_owned())),
            Outcome::Permanent(PermanentFailure::Decode(_))
        ));
        assert!(matches!(
            classify_ml_error(MlError::CorruptModel("broken.onnx".to_owned())),
            Outcome::Fatal(FatalError::Init(_))
        ));
        assert!(matches!(
            classify_source_error(
                Kind::Image,
                SourceError::TooLarge {
                    size: 101_000_000,
                    limit: 100_000_000,
                }
            ),
            Outcome::Permanent(PermanentFailure::TooLarge { .. })
        ));
        assert!(matches!(
            classify_source_error(
                Kind::Video,
                SourceError::Download(files::Error::Http(http_err(404)))
            ),
            Outcome::Permanent(PermanentFailure::MissingThumbnail)
        ));
    }

    #[tokio::test]
    async fn already_indexed_stores_remote_locally_and_pets_mode_skips_upload() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(7, "a.jpg");

        let raw = json!({
            "face": {"version": 1, "client": "desktop", "width": 100, "height": 100, "faces": []},
            "clip": {"version": 1, "client": "desktop", "embedding": clip_vec()},
        })
        .to_string()
        .into_bytes();
        let remote = RemoteMlData {
            parsed: Some(MlData::from_json(7, &raw).unwrap()),
            raw_json: Some(raw),
            updated_at: Some(500),
        };

        let no_put = server
            .mock("PUT", "/files/data")
            .expect(0)
            .create_async()
            .await;

        // Without pets: returns AlreadyIndexed and saves remote data locally.
        let opts = IndexOptions {
            client: "io.ente.cli/test",
            pets: false,
            converter: None,
        };
        assert_eq!(
            prepare_plan(&store, 7, Some(&remote), opts.pets).unwrap(),
            None
        );
        assert_eq!(
            store
                .db()
                .get_faces_for_file_ids(&[7], FACE_ML_VERSION)
                .unwrap()
                .len(),
            1
        );

        // With pets enabled: runs only pets, writes local pet rows, uploads nothing.
        let opts_pets = IndexOptions {
            client: "io.ente.cli/test",
            pets: true,
            converter: None,
        };
        let plan_pets = plan_file(&store, 7, Some(&remote), opts_pets.pets).unwrap();
        assert_eq!(
            plan_pets,
            FilePlan {
                run_faces: false,
                run_clip: false,
                run_pets: true,
            }
        );
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: Some(&remote),
            plan: plan_pets,
            options: &opts_pets,
            retry_profile: None,
        };
        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |req| async move {
                assert!(!req.run_faces && !req.run_clip && req.run_pets);
                Ok(sample_analysis(7, None, None, true))
            },
        )
        .await;
        match outcome {
            Outcome::Indexed(stats) => {
                assert!(!stats.uploaded);
                assert_eq!((stats.pet_face_count, stats.pet_body_count), (1, 1));
            }
            other => panic!("expected Indexed (pets only), got {other:?}"),
        }
        assert_eq!(
            store.db().count_pet_indexed_files(PET_ML_VERSION).unwrap(),
            1
        );
        no_put.assert_async().await;
    }

    #[tokio::test]
    async fn partial_remote_preserves_existing_parts_and_unknown_keys_and_sends_last_updated_at() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(9, "a.jpg");

        // Remote has valid face v1 + unknown key, but old clip v0.
        let raw = json!({
            "face": {"version": 1, "client": "desktop", "width": 100, "height": 100, "faces": []},
            "clip": {"version": 0, "client": "old", "embedding": []},
            "futureKey": {"hello": "world"}
        })
        .to_string()
        .into_bytes();
        let remote = RemoteMlData {
            parsed: Some(MlData::from_json(9, &raw).unwrap()),
            raw_json: Some(raw),
            updated_at: Some(12345),
        };
        let uploaded_body: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
        let capture = uploaded_body.clone();
        let put = server
            .mock("PUT", "/files/data")
            .match_body(Matcher::PartialJson(json!({
                "fileID": 9,
                "type": "mldata",
                "lastUpdatedAt": 12345,
            })))
            .with_status(200)
            .with_body_from_request(move |req| {
                *capture.lock().unwrap() = Some(req.body().unwrap().clone());
                Vec::new()
            })
            .expect(1)
            .create_async()
            .await;

        let opts = IndexOptions {
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: None,
        };
        let plan = plan_file(&store, 9, Some(&remote), false).unwrap();
        assert_eq!(
            plan,
            FilePlan {
                run_faces: false,
                run_clip: true,
                run_pets: false,
            }
        );

        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: Some(&remote),
            plan,
            options: &opts,
            retry_profile: None,
        };
        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |req| async move {
                assert!(!req.run_faces && req.run_clip && !req.run_pets);
                Ok(sample_analysis(9, None, Some(clip_vec()), false))
            },
        )
        .await;

        assert!(matches!(
            outcome,
            Outcome::Indexed(IndexedStats {
                uploaded: true,
                flags: 3,
                ..
            })
        ));
        put.assert_async().await;

        // Decrypt the uploaded payload and verify unknown keys and existing
        // face data were preserved alongside the newly computed clip part.
        let put_body = uploaded_body.lock().unwrap().clone().unwrap();
        let sealed: ml_data::Sealed = serde_json::from_slice(&put_body).unwrap();
        let opened: Value = serde_json::from_slice(&sealed.open_json(&file.key).unwrap()).unwrap();
        assert_eq!(opened["futureKey"], json!({"hello": "world"}));
        assert_eq!(opened["face"]["client"], "desktop");
        assert_eq!(opened["clip"]["version"], CLIP_ML_VERSION);
        assert_eq!(opened["clip"]["client"], "io.ente.cli/0.4.10");
        assert_eq!(opened["clip"]["flags"], 3);

        // Both preserved faces and newly computed clip are stored locally.
        assert_eq!(
            store
                .db()
                .get_faces_for_file_ids(&[9], FACE_ML_VERSION)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .db()
                .get_clip_embeddings_for_file_ids_from_version(&[9], CLIP_ML_VERSION)
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn corrupt_remote_recomputes_both_parts_and_keeps_server_updated_at() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(15, "corrupt.jpg");

        // Corrupt remote mldata: payload discarded, server updated_at retained.
        let remote = RemoteMlData {
            raw_json: None,
            parsed: None,
            updated_at: Some(777),
        };
        let put = server
            .mock("PUT", "/files/data")
            .match_body(Matcher::PartialJson(json!({
                "fileID": 15,
                "type": "mldata",
                "lastUpdatedAt": 777,
            })))
            .with_status(200)
            .expect(1)
            .create_async()
            .await;

        let opts = IndexOptions {
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: None,
        };
        let plan = plan_file(&store, 15, Some(&remote), false).unwrap();
        assert_eq!(
            plan,
            FilePlan {
                run_faces: true,
                run_clip: true,
                run_pets: false,
            }
        );

        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: Some(&remote),
            plan,
            options: &opts,
            retry_profile: None,
        };
        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |req| async move {
                assert!(req.run_faces && req.run_clip && !req.run_pets);
                Ok(sample_analysis(
                    15,
                    Some(vec![sample_face(15)]),
                    Some(clip_vec()),
                    false,
                ))
            },
        )
        .await;
        assert!(matches!(
            outcome,
            Outcome::Indexed(IndexedStats {
                file_id: 15,
                face_count: 1,
                uploaded: true,
                ..
            })
        ));
        put.assert_async().await;
    }

    struct TestConverter {
        calls: Arc<AtomicUsize>,
        missing: bool,
    }

    impl JpegConverter for TestConverter {
        fn run(&self, tool: ConvertTool, args: &[OsString]) -> io::Result<()> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.missing {
                return Err(io::Error::new(io::ErrorKind::NotFound, "no tool"));
            }
            let output = match tool {
                ConvertTool::Sips => Path::new(&args[5]),
                ConvertTool::Vips => Path::new(&args[2]),
            };
            fs::write(output, b"converted-jpeg")
        }
    }

    #[tokio::test]
    async fn converts_once_on_decode_error_for_raw_extensions_only() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();

        let put = server
            .mock("PUT", "/files/data")
            .match_body(Matcher::PartialJson(
                json!({"fileID": 10, "lastUpdatedAt": 0}),
            ))
            .with_status(200)
            .expect(1)
            .create_async()
            .await;

        let calls = Arc::new(AtomicUsize::new(0));
        let converter: Arc<dyn JpegConverter> = Arc::new(TestConverter {
            calls: calls.clone(),
            missing: false,
        });
        let opts = IndexOptions {
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: Some(converter),
        };
        let file = candidate(10, "shot.CR2");
        let plan = FilePlan {
            run_faces: true,
            run_clip: true,
            run_pets: false,
        };
        let attempts = Arc::new(AtomicUsize::new(0));
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: None,
            plan,
            options: &opts,
            retry_profile: None,
        };
        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"raw-cr2".to_vec(),
                extension: Some("cr2".to_owned()),
            },
            |req| {
                let attempts = attempts.clone();
                async move {
                    if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                        Err(MlError::Decode("unsupported raw".to_owned()))
                    } else {
                        assert!(matches!(
                            req.source,
                            ImageSource::Bytes(ref b) if b == b"converted-jpeg"
                        ));
                        Ok(sample_analysis(
                            10,
                            Some(Vec::new()),
                            Some(clip_vec()),
                            false,
                        ))
                    }
                }
            },
        )
        .await;
        assert!(matches!(outcome, Outcome::Indexed(_)));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        put.assert_async().await;

        // Missing tool on RAW produces ConversionUnavailable naming the tool.
        let missing: Arc<dyn JpegConverter> = Arc::new(TestConverter {
            calls: Arc::new(AtomicUsize::new(0)),
            missing: true,
        });
        let opts_missing = IndexOptions {
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: Some(missing),
        };
        let ctx_missing = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: None,
            plan,
            options: &opts_missing,
            retry_profile: None,
        };
        let outcome = analyze_and_commit_with(
            &ctx_missing,
            ModelPaths::default(),
            Source {
                bytes: b"raw-cr2".to_vec(),
                extension: Some("cr2".to_owned()),
            },
            |_| async { Err(MlError::Decode("raw decode failed".to_owned())) },
        )
        .await;
        assert!(matches!(
            outcome,
            Outcome::Permanent(PermanentFailure::ConversionUnavailable(_))
        ));

        // Non-conversion extension (.jpg) does not invoke converter.
        let jpg_calls = Arc::new(AtomicUsize::new(0));
        let jpg_converter: Arc<dyn JpegConverter> = Arc::new(TestConverter {
            calls: jpg_calls.clone(),
            missing: false,
        });
        let opts_jpg = IndexOptions {
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: Some(jpg_converter),
        };
        let jpg = candidate(11, "broken.jpg");
        let ctx_jpg = CommitContext {
            session: &session,
            store: &store,
            file: &jpg,
            existing_remote: None,
            plan,
            options: &opts_jpg,
            retry_profile: None,
        };
        let outcome = analyze_and_commit_with(
            &ctx_jpg,
            ModelPaths::default(),
            Source {
                bytes: b"bad".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |_| async { Err(MlError::Decode("corrupt jpeg".to_owned())) },
        )
        .await;
        assert!(matches!(
            outcome,
            Outcome::Permanent(PermanentFailure::Decode(_))
        ));
        assert_eq!(jpg_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn returns_retry_on_524_without_writing_locally() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(12, "a.jpg");

        let mock = server
            .mock("PUT", "/files/data")
            .with_status(524)
            .expect(1)
            .create_async()
            .await;

        let opts = IndexOptions {
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: None,
        };
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: None,
            plan: FilePlan {
                run_faces: true,
                run_clip: true,
                run_pets: false,
            },
            options: &opts,
            retry_profile: None,
        };
        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |_| async {
                Ok(sample_analysis(
                    12,
                    Some(Vec::new()),
                    Some(clip_vec()),
                    false,
                ))
            },
        )
        .await;

        assert!(matches!(outcome, Outcome::Retry(NetworkError::Http(_))));
        mock.assert_async().await;
        assert!(
            store
                .db()
                .get_faces_for_file_ids(&[12], FACE_ML_VERSION)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn background_retry_predicate_retries_524_and_stops_on_401_or_409() {
        let attempts = AtomicUsize::new(0);
        let result: Result<(), ml_commit::Error> = http::retry_if(
            RetryProfile::Background,
            || {
                attempts.fetch_add(1, Ordering::SeqCst);
                async {
                    Err(ml_commit::Error::Data(ml_data::Error::Http(
                        http::Error::Http {
                            status: 524,
                            path: "/files/data".to_owned(),
                        },
                    )))
                }
            },
            is_retryable_commit_error,
        )
        .await;
        assert!(result.is_err());
        assert_eq!(attempts.load(Ordering::SeqCst), 4);

        for non_retryable in [
            ml_commit::Error::Data(ml_data::Error::Conflict(1)),
            ml_commit::Error::Data(ml_data::Error::Http(http::Error::Http {
                status: 401,
                path: "/files/data".to_owned(),
            })),
            ml_commit::Error::Data(ml_data::Error::Http(http::Error::Http {
                status: 403,
                path: "/files/data".to_owned(),
            })),
        ] {
            assert!(!is_retryable_commit_error(&non_retryable));
        }
    }

    fn remote_face_json(file_id: i64, suffix: &str, embedding: &[f64]) -> Value {
        json!({
            "version": FACE_ML_VERSION,
            "client": "other-device",
            "width": 1000,
            "height": 800,
            "faces": [{
                "faceID": format!("{file_id}_{suffix}"),
                "embedding": embedding,
                "detection": {
                    "box": {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4},
                    "landmarks": [
                        {"x": 0.2, "y": 0.3},
                        {"x": 0.3, "y": 0.3},
                        {"x": 0.25, "y": 0.4},
                        {"x": 0.21, "y": 0.5},
                        {"x": 0.29, "y": 0.5},
                    ],
                },
                "score": 0.95,
                "blur": 120.0,
            }],
        })
    }

    #[tokio::test]
    async fn reused_remote_parts_replace_stale_local_rows_at_same_version() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();

        let seed_local_face = |file_id: i64, suffix: &str, embedding: Vec<f32>| {
            let mut face = sample_face(file_id);
            face.face_id = format!("{file_id}_{suffix}");
            face.embedding = embedding;
            let mapped = map_indexed(
                file_id,
                &sample_analysis(file_id, Some(vec![face]), None, false),
                true,
                false,
            )
            .unwrap();
            ml_commit::store_locally(&store, &mapped).unwrap();
        };

        // 1) AlreadyIndexed path: local has face A (v1) and no CLIP; remote has
        // face B (v1) and CLIP (v1). Reusing remote must replace local face A
        // with face B and store remote CLIP.
        seed_local_face(20, "stale_a", vec![0.5, 0.0, 0.0]);
        let remote_clip_20 = [0.5, -0.25].repeat(CLIP_EMBEDDING_DIMENSIONS / 2);
        let raw_20 = json!({
            "face": remote_face_json(20, "fresh_b", &[0.0, 0.5, 0.75]),
            "clip": {"version": CLIP_ML_VERSION, "client": "other", "embedding": remote_clip_20},
        })
        .to_string()
        .into_bytes();
        let remote_20 = RemoteMlData {
            parsed: Some(MlData::from_json(20, &raw_20).unwrap()),
            raw_json: Some(raw_20),
            updated_at: Some(900),
        };
        assert_eq!(
            prepare_plan(&store, 20, Some(&remote_20), false).unwrap(),
            None
        );
        let faces_20 = store
            .db()
            .get_faces_for_file_ids(&[20], FACE_ML_VERSION)
            .unwrap();
        assert_eq!(faces_20.len(), 1);
        assert_eq!(faces_20[0].face_id, "20_fresh_b");
        assert_eq!(faces_20[0].embedding, vec![0.0, 0.5, 0.75]);
        let clips_20 = store
            .db()
            .get_clip_embeddings_for_file_ids_from_version(&[20], CLIP_ML_VERSION)
            .unwrap();
        assert_eq!(clips_20.len(), 1);
        assert_eq!(clips_20[0].embedding, remote_clip_20);

        // 2) Partial-remote commit (reuse remote face B, compute new CLIP):
        // local has stale face A (v1) and no CLIP; remote has face B (v1) only.
        // Commit must store new CLIP AND replace local face A with remote face B.
        seed_local_face(21, "stale_a", vec![0.5, 0.0, 0.0]);
        let raw_21 = json!({
            "face": remote_face_json(21, "fresh_b", &[0.0, 0.25, 0.75]),
        })
        .to_string()
        .into_bytes();
        let remote_21 = RemoteMlData {
            parsed: Some(MlData::from_json(21, &raw_21).unwrap()),
            raw_json: Some(raw_21),
            updated_at: Some(901),
        };
        let put_21 = server
            .mock("PUT", "/files/data")
            .match_body(Matcher::PartialJson(json!({
                "fileID": 21,
                "lastUpdatedAt": 901,
            })))
            .with_status(200)
            .expect(1)
            .create_async()
            .await;
        let file_21 = candidate(21, "partial_face.jpg");
        let opts = IndexOptions {
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: None,
        };
        let plan_21 = plan_file(&store, 21, Some(&remote_21), false).unwrap();
        assert_eq!(
            plan_21,
            FilePlan {
                run_faces: false,
                run_clip: true,
                run_pets: false,
            }
        );
        let new_clip_21 = [0.75, 0.25].repeat(CLIP_EMBEDDING_DIMENSIONS / 2);
        let ctx_21 = CommitContext {
            session: &session,
            store: &store,
            file: &file_21,
            existing_remote: Some(&remote_21),
            plan: plan_21,
            options: &opts,
            retry_profile: None,
        };
        let outcome_21 = analyze_and_commit_with(
            &ctx_21,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            {
                let new_clip_21 = new_clip_21.clone();
                move |req| {
                    let new_clip_21 = new_clip_21.clone();
                    async move {
                        assert!(!req.run_faces && req.run_clip && !req.run_pets);
                        Ok(sample_analysis(21, None, Some(new_clip_21), false))
                    }
                }
            },
        )
        .await;
        assert!(matches!(outcome_21, Outcome::Indexed(_)));
        put_21.assert_async().await;
        let faces_21 = store
            .db()
            .get_faces_for_file_ids(&[21], FACE_ML_VERSION)
            .unwrap();
        assert_eq!(faces_21.len(), 1);
        assert_eq!(faces_21[0].face_id, "21_fresh_b");
        assert_eq!(faces_21[0].embedding, vec![0.0, 0.25, 0.75]);
        let clips_21 = store
            .db()
            .get_clip_embeddings_for_file_ids_from_version(&[21], CLIP_ML_VERSION)
            .unwrap();
        assert_eq!(clips_21.len(), 1);
        let expected_clip_21: Vec<f64> = new_clip_21.iter().copied().map(f64::from).collect();
        assert_eq!(clips_21[0].embedding, expected_clip_21);

        // 3) Partial-remote commit (compute new face, reuse remote CLIP):
        // local has stale CLIP C1 (v1) and no faces; remote has CLIP C2 (v1).
        // Commit must preserve newly computed face AND replace local CLIP with C2.
        let stale_clip_22 = [0.1, 0.2].repeat(CLIP_EMBEDDING_DIMENSIONS / 2);
        let mapped_clip_22 = map_indexed(
            22,
            &sample_analysis(22, None, Some(stale_clip_22), false),
            false,
            true,
        )
        .unwrap();
        ml_commit::store_locally(&store, &mapped_clip_22).unwrap();

        let fresh_clip_22 = [-0.5, 0.5].repeat(CLIP_EMBEDDING_DIMENSIONS / 2);
        let raw_22 = json!({
            "clip": {"version": CLIP_ML_VERSION, "client": "other", "embedding": fresh_clip_22},
        })
        .to_string()
        .into_bytes();
        let remote_22 = RemoteMlData {
            parsed: Some(MlData::from_json(22, &raw_22).unwrap()),
            raw_json: Some(raw_22),
            updated_at: Some(902),
        };
        let put_22 = server
            .mock("PUT", "/files/data")
            .match_body(Matcher::PartialJson(json!({
                "fileID": 22,
                "lastUpdatedAt": 902,
            })))
            .with_status(200)
            .expect(1)
            .create_async()
            .await;
        let file_22 = candidate(22, "partial_clip.jpg");
        let plan_22 = plan_file(&store, 22, Some(&remote_22), false).unwrap();
        assert_eq!(
            plan_22,
            FilePlan {
                run_faces: true,
                run_clip: false,
                run_pets: false,
            }
        );
        let ctx_22 = CommitContext {
            session: &session,
            store: &store,
            file: &file_22,
            existing_remote: Some(&remote_22),
            plan: plan_22,
            options: &opts,
            retry_profile: None,
        };
        let outcome_22 = analyze_and_commit_with(
            &ctx_22,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |req| async move {
                assert!(req.run_faces && !req.run_clip && !req.run_pets);
                Ok(sample_analysis(
                    22,
                    Some(vec![sample_face(22)]),
                    None,
                    false,
                ))
            },
        )
        .await;
        assert!(matches!(outcome_22, Outcome::Indexed(_)));
        put_22.assert_async().await;
        let faces_22 = store
            .db()
            .get_faces_for_file_ids(&[22], FACE_ML_VERSION)
            .unwrap();
        assert_eq!(faces_22.len(), 1);
        assert_eq!(faces_22[0].face_id, sample_face(22).face_id);
        let clips_22 = store
            .db()
            .get_clip_embeddings_for_file_ids_from_version(&[22], CLIP_ML_VERSION)
            .unwrap();
        assert_eq!(clips_22.len(), 1);
        assert_eq!(clips_22[0].embedding, fresh_clip_22);
    }
}
