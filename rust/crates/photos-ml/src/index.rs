//! Per-file ML indexing flow, result mapping and error classification.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use ente_core::Session;
use ente_core::http::{self, Http, RetryProfile};
use ente_ml::error::{MlError, MlResult};
use ente_ml::indexing::{
    self, AnalyzeImageRequest, AnalyzeImageResult, FaceDetectionMode, ImageSource,
};
use ente_ml::ocr::{DetectTextInBytesRequest, OcrEngine, OcrError, TextDetectionResult};
use ente_photos::files;
use ente_photos::ml_commit::{self, Indexed, IndexedFace, Markers, Upload};
use ente_photos::ml_data::{
    self, CliEnhance, FACES_MARKER_VERSION, MlData, OCR_MARKER_VERSION, OcrMarker,
};
use ente_photos::ml_db::FaceDetection as StoredDetection;
use ente_photos::ml_db::{PET_ML_VERSION, PetBodyRow, PetFaceRow};
use ente_photos::ml_store::{self, MlStore};
use ente_photos::public_metadata::{self, Current};
use serde_json::json;

use crate::batch::{self, RemoteMlData};
use crate::caption;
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
/// Set by the CLI only; the apps don't read it yet. Reserve it in
/// `index-flags.ts` and `ml_versions.dart` before they use bit 3.
pub const ML_INDEX_FLAG_CUDA: i64 = 1 << 3;

/// Faces added to existing ones must overlap every existing face less than
/// this (intersection over union).
pub const ADDED_FACE_MAX_IOU: f64 = 0.3;

/// Computes the wire `flags` bitmask for a Rust inference result.
pub const fn index_flags(used_coreml: bool, used_webgpu: bool, used_cuda: bool) -> i64 {
    ML_INDEX_FLAG_RUNTIME_RUST
        | if used_coreml { ML_INDEX_FLAG_COREML } else { 0 }
        | if used_webgpu { ML_INDEX_FLAG_WEBGPU } else { 0 }
        | if used_cuda { ML_INDEX_FLAG_CUDA } else { 0 }
}

/// Caller-supplied options for indexing one file.
pub struct IndexOptions<'a> {
    pub client: &'a str,
    pub pets: bool,
    pub converter: Option<Arc<dyn JpegConverter>>,
    /// Look for faces with tiled detection and mark the results; `None`
    /// detects faces as the apps do.
    pub faces: Option<FaceOptions<'a>>,
    /// Read the text in photos into their captions.
    pub ocr: Option<OcrOptions<'a>>,
}

/// How the text in photos goes into their captions.
#[derive(Clone, Copy, Debug)]
pub struct OcrOptions<'a> {
    /// Whose photos may get captions.
    pub user_id: i64,
    /// The files' public metadata as last synced, by file ID, which a
    /// caption is written on top of.
    pub public_metadata: &'a HashMap<i64, Current>,
}

/// How faces are looked for beyond the apps' detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaceOptions<'a> {
    /// Recorded in `cliEnhance.faces` (see [`crate::runtime::FaceDetector`]).
    pub detector_id: &'a str,
    /// Also add faces to files another device indexed, keeping their faces,
    /// when they are not marked with `detector_id` yet.
    pub override_existing: bool,
    /// Whose files may be changed by `override_existing`.
    pub user_id: i64,
}

/// Which inference stages still need to run for a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilePlan {
    pub run_faces: bool,
    pub run_clip: bool,
    pub run_pets: bool,
    /// Look for faces again and add the new ones to the remote faces.
    pub upgrade_faces: bool,
    /// Faces are looked for with tiled detection and marked.
    pub tiled_faces: bool,
    /// Read the photo's text into its caption.
    pub ocr: Option<OcrPlan>,
}

/// Reading a photo's text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OcrPlan {
    /// An earlier version of the marker says the text went into the
    /// caption, so a missing section was removed and stays removed.
    pub previously_captioned: bool,
}

impl FilePlan {
    pub const fn needs_inference(self) -> bool {
        self.needs_analysis() || self.ocr.is_some()
    }

    /// Whether faces, CLIP or pets are computed.
    pub const fn needs_analysis(self) -> bool {
        self.run_faces || self.run_clip || self.run_pets || self.upgrade_faces
    }

    pub const fn needs_upload(self) -> bool {
        self.run_faces || self.run_clip || self.upgrade_faces
    }

    /// Whether the analysis looks for faces.
    pub const fn detects_faces(self) -> bool {
        self.run_faces || self.upgrade_faces
    }

    pub const fn face_detection(self) -> FaceDetectionMode {
        if self.tiled_faces {
            FaceDetectionMode::Tiled
        } else {
            FaceDetectionMode::Standard
        }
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
    pub used_cuda: bool,
    pub flags: i64,
    /// Faces were added to another device's faces; `face_count` counts the
    /// added ones.
    pub upgraded: bool,
    /// What reading the photo's text did, when it was read.
    pub ocr: Option<OcrResult>,
    /// Only the text was read; nothing else was computed.
    pub ocr_only: bool,
}

/// What reading a photo's text did to its caption.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OcrResult {
    /// The caption has the text.
    Captioned,
    /// The photo has no text worth a caption.
    NoText,
    /// The caption has no room for the text.
    NoRoom,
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
    /// The result would have more values than the apps read, such as after
    /// many faces were added by earlier upgrades.
    #[error("ML result too large: {0}")]
    ResultTooLarge(String),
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
            Self::ResultTooLarge(_) => "result_too_large",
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

/// Why a file was left as it was.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Skipped {
    /// The existing faces were found in an image of another size, so new
    /// faces could not be placed next to them.
    #[error(
        "the existing face data is for a {existing_width}x{existing_height} image, not {width}x{height}"
    )]
    FaceDimensionsDiffer {
        existing_width: i64,
        existing_height: i64,
        width: i64,
        height: i64,
    },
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
    /// Nothing was changed for this file; later runs try it again.
    Skipped(Skipped),
    Conflict,
    Retry(NetworkError),
    Permanent(PermanentFailure),
    Fatal(FatalError),
}

/// Decides which inference stages need to run given any fetched remote `mldata`
/// and the local store's pet coverage.
pub fn plan_file(
    store: &MlStore,
    file: &IndexableFile,
    existing_remote: Option<&RemoteMlData>,
    options: &IndexOptions<'_>,
) -> ml_store::Result<FilePlan> {
    let file_id = file.id;
    let include_pets = options.pets;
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
    let upgrade_faces = options.faces.is_some_and(|faces| {
        faces.override_existing
            && !run_faces
            && has_remote_faces
            && file.owner_id == faces.user_id
            && existing_remote.is_none_or(|remote| !remote.marks_faces_by(faces.detector_id))
    });
    let ocr_marker = existing_remote.and_then(|remote| remote.cli_enhance().ocr);
    let ocr = options
        .ocr
        .filter(|ocr| {
            file.owner_id == ocr.user_id
                && matches!(file.kind, files::Kind::Image | files::Kind::LivePhoto)
                && ocr_marker.is_none_or(|marker| marker.version < OCR_MARKER_VERSION)
        })
        .map(|_| OcrPlan {
            previously_captioned: ocr_marker.is_some_and(|marker| marker.captioned),
        });
    Ok(FilePlan {
        run_faces,
        run_clip,
        run_pets,
        upgrade_faces,
        tiled_faces: options.faces.is_some(),
        ocr,
    })
}

impl RemoteMlData {
    /// The markers in this file's `mldata`.
    pub fn cli_enhance(&self) -> CliEnhance {
        self.raw_json
            .as_deref()
            .map(CliEnhance::from_json)
            .unwrap_or_default()
    }

    /// The size of the image the remote faces were found in.
    pub fn face_dimensions(&self) -> Option<(i64, i64)> {
        self.raw_json.as_deref().and_then(ml_data::face_dimensions)
    }

    /// Whether `detector` already looked for this file's faces.
    fn marks_faces_by(&self, detector: &str) -> bool {
        self.cli_enhance().faces.is_some_and(|marker| {
            marker.version == FACES_MARKER_VERSION && marker.detector == detector
        })
    }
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
    let faces = (!plan.run_faces && !plan.upgrade_faces)
        .then(|| parsed.faces.clone())
        .flatten();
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
    let plan = match prepare_plan(store, file, existing_remote, options) {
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
    analyze_read_and_commit(
        &ctx,
        runtime.model_paths().clone(),
        source,
        run_analyze_blocking,
        text_reader(runtime),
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
    let plan = match prepare_plan(store, file, existing_remote, options) {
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
    analyze_read_and_commit(
        &ctx,
        runtime.model_paths().clone(),
        source,
        run_analyze_blocking,
        text_reader(runtime),
    )
    .await
}

fn prepare_plan(
    store: &MlStore,
    file: &IndexableFile,
    existing_remote: Option<&RemoteMlData>,
    options: &IndexOptions<'_>,
) -> Result<Option<FilePlan>, FatalError> {
    let plan = plan_file(store, file, existing_remote, options)?;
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

/// The text read in an image, and the image's bytes back.
type TextRead = (Vec<u8>, MlResult<TextDetectionResult>);

/// Reads text with `runtime`'s OCR engine, off the async threads.
fn text_reader(runtime: &Runtime) -> impl FnMut(Vec<u8>) -> TextReading {
    let engine = runtime.ocr().cloned();
    move |bytes| Box::pin(read_text_blocking(engine.clone(), bytes))
}

type TextReading = std::pin::Pin<Box<dyn Future<Output = TextRead> + Send>>;

async fn read_text_blocking(engine: Option<Arc<OcrEngine>>, bytes: Vec<u8>) -> TextRead {
    let Some(engine) = engine else {
        let error = MlError::Runtime("the text recognition models are not loaded".to_owned());
        return (bytes, Err(error));
    };
    let read = tokio::task::spawn_blocking(move || {
        let request = DetectTextInBytesRequest {
            image: &bytes,
            include_all_confidence_scores: false,
        };
        let result = engine.detect_text_in_bytes(&request);
        (bytes, result)
    })
    .await;
    match read {
        Ok((bytes, Ok(result))) => (bytes, Ok(result)),
        Ok((bytes, Err(OcrError::Ml(error)))) => (bytes, Err(error)),
        Ok((bytes, Err(error))) => (bytes, Err(MlError::Runtime(error.to_string()))),
        Err(error) => (
            Vec::new(),
            Err(MlError::Runtime(format!(
                "text recognition task failed: {error}"
            ))),
        ),
    }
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

/// [`analyze_read_and_commit`] for files whose text is not read.
#[cfg(test)]
async fn analyze_and_commit_with<F, Fut>(
    ctx: &CommitContext<'_>,
    model_paths: ente_ml::ModelPaths,
    source: Source,
    analyze: F,
) -> Outcome
where
    F: FnMut(AnalyzeImageRequest) -> Fut,
    Fut: Future<Output = MlResult<AnalyzeImageResult>>,
{
    analyze_read_and_commit(ctx, model_paths, source, analyze, |_| async {
        unreachable!("the plan reads no text")
    })
    .await
}

/// Reads the photo's text into its caption when planned, computes the
/// planned results, and saves them with the markers to the server and the
/// local store.
async fn analyze_read_and_commit<F, Fut, R, RFut>(
    ctx: &CommitContext<'_>,
    model_paths: ente_ml::ModelPaths,
    mut source: Source,
    mut analyze: F,
    mut read_text: R,
) -> Outcome
where
    F: FnMut(AnalyzeImageRequest) -> Fut,
    Fut: Future<Output = MlResult<AnalyzeImageResult>>,
    R: FnMut(Vec<u8>) -> RFut,
    RFut: Future<Output = TextRead>,
{
    let ocr = match ctx.plan.ocr {
        Some(plan) => match read_into_caption(ctx, plan, &mut source, &mut read_text).await {
            Ok(read) => Some(read),
            Err(outcome) => return outcome,
        },
        None => None,
    };
    let ocr_marker = ocr.map(|read| read.captioned);
    let ocr_result = ocr.map(|read| read.result);
    if let (false, Some(read)) = (ctx.plan.needs_analysis(), ocr) {
        let stored = match commit_ocr_marker(ctx, read.captioned, ctx.existing_remote).await {
            Ok(refetched) => refetched,
            Err(outcome) => return outcome,
        };
        if let Some(remote) = stored.as_ref().or(ctx.existing_remote)
            && let Err(error) = store_reused_remote_parts(ctx.store, remote, ctx.plan)
        {
            return Outcome::Fatal(error);
        }
        return Outcome::Indexed(IndexedStats {
            file_id: ctx.file.id,
            face_count: 0,
            pet_face_count: 0,
            pet_body_count: 0,
            uploaded: true,
            used_coreml: read.used_coreml,
            used_webgpu: read.used_webgpu,
            used_cuda: read.used_cuda,
            flags: 0,
            upgraded: false,
            ocr: Some(read.result),
            ocr_only: true,
        });
    }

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

    let flags = index_flags(result.used_coreml, result.used_webgpu, result.used_cuda);

    let pets = if ctx.plan.run_pets {
        match map_pets(ctx.file.id, &result) {
            Ok(pets) => Some(pets),
            Err(failure) => return Outcome::Permanent(failure),
        }
    } else {
        None
    };

    let face_count = if ctx.plan.upgrade_faces {
        match upgrade_faces(ctx, &result, flags, ocr_marker).await {
            Ok(added) => added,
            Err(outcome) => return outcome,
        }
    } else {
        let mut refetched = None;
        if ctx.plan.needs_upload() {
            if let Err(outcome) = commit_new(ctx, &result, flags, ocr_marker).await {
                return outcome;
            }
        } else if let Some(captioned) = ocr_marker {
            match commit_ocr_marker(ctx, captioned, ctx.existing_remote).await {
                Ok(latest) => refetched = latest,
                Err(outcome) => return outcome,
            }
        }
        if let Some(remote) = refetched.as_ref().or(ctx.existing_remote)
            && let Err(error) = store_reused_remote_parts(ctx.store, remote, ctx.plan)
        {
            return Outcome::Fatal(error);
        }
        result.faces.as_ref().map_or(0, Vec::len)
    };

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
        uploaded: ctx.plan.needs_upload() || ocr_marker.is_some(),
        used_coreml: result.used_coreml,
        used_webgpu: result.used_webgpu,
        used_cuda: result.used_cuda,
        flags,
        upgraded: ctx.plan.upgrade_faces,
        ocr: ocr_result,
        ocr_only: false,
    })
}

/// What reading a photo's text did.
#[derive(Clone, Copy, Debug)]
struct OcrRead {
    result: OcrResult,
    /// The caption has the text, for the marker.
    captioned: bool,
    used_coreml: bool,
    used_webgpu: bool,
    used_cuda: bool,
}

/// Reads the text in `source` and puts it in the photo's caption. When the
/// image can't be decoded but can be converted, `source` becomes the JPEG
/// it was converted to.
async fn read_into_caption<R, RFut>(
    ctx: &CommitContext<'_>,
    plan: OcrPlan,
    source: &mut Source,
    read_text: &mut R,
) -> Result<OcrRead, Outcome>
where
    R: FnMut(Vec<u8>) -> RFut,
    RFut: Future<Output = TextRead>,
{
    let (bytes, read) = read_text(std::mem::take(&mut source.bytes)).await;
    source.bytes = bytes;
    let read = match read {
        Ok(read) => read,
        Err(error) => {
            let convertible = source
                .extension
                .as_deref()
                .filter(|ext| needs_jpeg_conversion(ext))
                .map(str::to_owned);
            let Some(ext) = convertible.filter(|_| is_decode_error(&error)) else {
                return Err(classify_ml_error(error));
            };
            let Some(converter) = ctx.options.converter.clone() else {
                return Err(match ConvertTool::for_current_os() {
                    Some(tool) => Outcome::Permanent(PermanentFailure::ConversionUnavailable(tool)),
                    None => classify_ml_error(error),
                });
            };
            let original = std::mem::take(&mut source.bytes);
            let jpeg = tokio::task::spawn_blocking(move || {
                convert_to_jpeg(converter.as_ref(), &original, &ext)
            })
            .await
            .map_err(|error| {
                Outcome::Permanent(PermanentFailure::ConversionFailed(format!(
                    "conversion task failed: {error}"
                )))
            })?
            .map_err(classify_convert_error)?;
            // Analysis reads the converted image too.
            source.extension = Some("jpg".to_owned());
            let (bytes, read) = read_text(jpeg).await;
            source.bytes = bytes;
            read.map_err(classify_ml_error)?
        }
    };
    let text = caption::ocr_text(&read.blocks);
    let options = ctx.options.ocr.ok_or(Outcome::AlreadyIndexed)?;
    let mut current = options
        .public_metadata
        .get(&ctx.file.id)
        .cloned()
        .ok_or(Outcome::Conflict)?;
    let mut reloaded = false;
    loop {
        let composed = caption::compose(
            current.caption().as_deref(),
            text.as_deref(),
            plan.previously_captioned,
        );
        let result = match (&text, composed.captioned) {
            (None, _) => OcrResult::NoText,
            (Some(_), true) => OcrResult::Captioned,
            (Some(_), false) => OcrResult::NoRoom,
        };
        let done = OcrRead {
            result,
            captioned: composed.captioned,
            used_coreml: read.used_coreml,
            used_webgpu: read.used_webgpu,
            used_cuda: read.used_cuda,
        };
        let Some(new_caption) = composed.caption else {
            return Ok(done);
        };
        let mut updates = serde_json::Map::new();
        updates.insert("caption".to_owned(), new_caption.into());
        let written = with_metadata_retry(ctx.retry_profile, || {
            public_metadata::update(
                ctx.session,
                ctx.file.id,
                &ctx.file.key,
                &current,
                updates.clone(),
            )
        })
        .await;
        match written {
            Ok(()) => return Ok(done),
            // Another device changed the metadata since the last sync: read
            // it again and write on top of it once, unless another run read
            // the text meanwhile, as the user may have edited its section
            // since. The marker is checked after the caption is read, so a
            // section deleted after that fails the second write's version.
            Err(public_metadata::Error::Conflict(_)) if !reloaded => {
                reloaded = true;
                current = with_metadata_retry(ctx.retry_profile, || {
                    public_metadata::reload(ctx.session, ctx.file.id, &ctx.file.key, &current)
                })
                .await
                .map_err(classify_metadata_error)?
                .ok_or(Outcome::Conflict)?;
                if latest_ocr_marker(ctx)
                    .await?
                    .is_some_and(|marker| marker.version >= OCR_MARKER_VERSION)
                {
                    return Err(Outcome::Conflict);
                }
            }
            Err(error) => return Err(classify_metadata_error(error)),
        }
    }
}

async fn with_metadata_retry<F, Fut, T>(
    profile: Option<RetryProfile>,
    operation: F,
) -> Result<T, public_metadata::Error>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, public_metadata::Error>>,
{
    let retryable = |error: &public_metadata::Error| {
        error
            .http()
            .is_some_and(|http| http.status_code() != Some(401) && is_network_http_error(http))
    };
    match profile {
        Some(profile) => http::retry_if(profile, operation, retryable).await,
        None => {
            let mut operation = operation;
            operation().await
        }
    }
}

/// Records in the file's `mldata` (`remote`) that its text was read. When
/// another device writes the `mldata` meanwhile, fetches it and tries once
/// more, returning what it wrote on top of.
async fn commit_ocr_marker(
    ctx: &CommitContext<'_>,
    captioned: bool,
    remote: Option<&RemoteMlData>,
) -> Result<Option<RemoteMlData>, Outcome> {
    let markers = Markers {
        faces: None,
        ocr: Some(captioned),
    };
    let mut refetched: Option<RemoteMlData> = None;
    loop {
        let remote = refetched.as_ref().or(remote);
        let Some(existing) = remote.and_then(|remote| remote.raw_json.as_deref()) else {
            return Err(Outcome::Conflict);
        };
        let upload = Upload {
            key: &ctx.file.key,
            existing: Some(existing),
            client: ctx.options.client,
            flags: 0,
            last_updated_at: remote.and_then(|remote| remote.updated_at),
        };
        let committed = with_retry_profile(ctx.retry_profile, || {
            ml_commit::commit_markers(ctx.session, ctx.file.id, &upload, &markers)
        })
        .await;
        match committed {
            Ok(()) => return Ok(refetched),
            Err(ml_commit::Error::Data(ml_data::Error::Conflict(_))) if refetched.is_none() => {
                refetched = Some(refetch(ctx).await?);
            }
            Err(error) => return Err(classify_commit_error(error)),
        }
    }
}

async fn with_retry_profile<F, Fut, T>(
    profile: Option<RetryProfile>,
    operation: F,
) -> Result<T, ml_commit::Error>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, ml_commit::Error>>,
{
    match profile {
        Some(profile) => http::retry_if(profile, operation, is_retryable_commit_error).await,
        None => {
            let mut operation = operation;
            operation().await
        }
    }
}

/// Uploads the computed parts merged into the existing `mldata`, marking
/// faces found with tiled detection.
async fn commit_new(
    ctx: &CommitContext<'_>,
    result: &AnalyzeImageResult,
    flags: i64,
    ocr_marker: Option<bool>,
) -> Result<(), Outcome> {
    let indexed = map_indexed(ctx.file.id, result, ctx.plan.run_faces, ctx.plan.run_clip)
        .map_err(Outcome::Permanent)?;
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
    let markers = Markers {
        faces: ctx
            .options
            .faces
            .filter(|_| ctx.plan.run_faces)
            .map(|faces| faces.detector_id),
        ocr: ocr_marker,
    };
    let (indexed, upload, markers) = (&indexed, &upload, &markers);
    with_retry_profile(ctx.retry_profile, || async move {
        if markers.is_empty() {
            ml_commit::commit(ctx.session, ctx.store, indexed, upload).await
        } else {
            ml_commit::commit_marked(ctx.session, ctx.store, indexed, upload, markers).await
        }
    })
    .await
    .map_err(classify_commit_error)
}

/// Adds the faces in `result` that don't overlap a remote face to the remote
/// faces, and marks the file. When another device writes the file's
/// `mldata` meanwhile, fetches it and tries once more. Returns how many
/// faces were added.
async fn upgrade_faces(
    ctx: &CommitContext<'_>,
    result: &AnalyzeImageResult,
    flags: i64,
    ocr_marker: Option<bool>,
) -> Result<usize, Outcome> {
    let mut refetched: Option<RemoteMlData> = None;
    loop {
        let Some(remote) = refetched.as_ref().or(ctx.existing_remote) else {
            return Err(Outcome::Conflict);
        };
        let committed = commit_upgrade(ctx, remote, result, flags, ocr_marker).await;
        match committed {
            Err(UpgradeError::Commit(ml_commit::Error::Data(ml_data::Error::Conflict(_))))
                if refetched.is_none() =>
            {
                let latest = refetch(ctx).await?;
                let plan = plan_file(ctx.store, ctx.file, Some(&latest), ctx.options)
                    .map_err(|error| Outcome::Fatal(FatalError::Store(error)))?;
                // Another run added the faces meanwhile.
                if !plan.run_faces && !plan.run_clip && !plan.upgrade_faces {
                    let mut latest = latest;
                    if let (Some(captioned), Some(_)) = (ocr_marker, plan.ocr) {
                        latest = commit_ocr_marker(ctx, captioned, Some(&latest))
                            .await?
                            .unwrap_or(latest);
                    }
                    store_reused_remote_parts(ctx.store, &latest, plan).map_err(Outcome::Fatal)?;
                    return Err(Outcome::AlreadyIndexed);
                }
                // What is there changed otherwise; the next run plans again.
                if !plan.upgrade_faces || plan.run_clip != ctx.plan.run_clip {
                    return Err(Outcome::Conflict);
                }
                refetched = Some(latest);
            }
            Err(UpgradeError::Commit(error)) => return Err(classify_commit_error(error)),
            Err(UpgradeError::Outcome(outcome @ Outcome::Skipped(_))) => {
                // The faces stay as they are, and this device keeps them.
                let unchanged = FilePlan {
                    upgrade_faces: false,
                    ..ctx.plan
                };
                // The text read still goes in the marker, or later runs
                // would read it again.
                let mut stored = None;
                if let Some(captioned) = ocr_marker {
                    stored = commit_ocr_marker(ctx, captioned, Some(remote)).await?;
                }
                store_reused_remote_parts(ctx.store, stored.as_ref().unwrap_or(remote), unchanged)
                    .map_err(Outcome::Fatal)?;
                return Err(outcome);
            }
            Err(UpgradeError::Outcome(outcome)) => return Err(outcome),
            Ok(added) => {
                store_reused_remote_parts(ctx.store, remote, ctx.plan).map_err(Outcome::Fatal)?;
                return Ok(added);
            }
        }
    }
}

enum UpgradeError {
    Commit(ml_commit::Error),
    Outcome(Outcome),
}

async fn refetch(ctx: &CommitContext<'_>) -> Result<RemoteMlData, Outcome> {
    fetch_remote(ctx).await?.ok_or(Outcome::Conflict)
}

/// The OCR marker in the file's latest `mldata`, which a file not indexed
/// anywhere doesn't have.
async fn latest_ocr_marker(ctx: &CommitContext<'_>) -> Result<Option<OcrMarker>, Outcome> {
    Ok(fetch_remote(ctx)
        .await?
        .and_then(|remote| remote.cli_enhance().ocr))
}

/// The file's latest `mldata`, or `None` when it has none.
async fn fetch_remote(ctx: &CommitContext<'_>) -> Result<Option<RemoteMlData>, Outcome> {
    let mut fetched = batch::fetch_batch(ctx.session, std::slice::from_ref(ctx.file))
        .await
        .map_err(|error| match error {
            ml_data::Error::Http(http) => {
                classify_commit_error(ml_commit::Error::Data(ml_data::Error::Http(http)))
            }
            error => Outcome::Permanent(PermanentFailure::InvalidResult(error.to_string())),
        })?;
    if fetched.unavailable.contains(&ctx.file.id) {
        return Err(Outcome::Retry(NetworkError::RemoteDataUnavailable));
    }
    Ok(fetched.found.remove(&ctx.file.id))
}

async fn commit_upgrade(
    ctx: &CommitContext<'_>,
    remote: &RemoteMlData,
    result: &AnalyzeImageResult,
    flags: i64,
    ocr_marker: Option<bool>,
) -> Result<usize, UpgradeError> {
    let existing = remote
        .parsed
        .as_ref()
        .and_then(|parsed| parsed.faces.as_deref())
        .ok_or(UpgradeError::Outcome(Outcome::Conflict))?;
    let indexed = map_indexed(ctx.file.id, result, true, ctx.plan.run_clip)
        .map_err(|failure| UpgradeError::Outcome(Outcome::Permanent(failure)))?;
    let added = faces_to_add(existing, remote.face_dimensions(), &indexed)
        .map_err(|skipped| UpgradeError::Outcome(Outcome::Skipped(skipped)))?;
    let detector = ctx
        .options
        .faces
        .map(|faces| faces.detector_id)
        .ok_or(UpgradeError::Outcome(Outcome::AlreadyIndexed))?;
    let indexed = Indexed {
        faces: None,
        ..indexed
    };
    let upload = Upload {
        key: &ctx.file.key,
        existing: remote.raw_json.as_deref(),
        client: ctx.options.client,
        flags,
        last_updated_at: remote.updated_at,
    };
    let markers = Markers {
        faces: Some(detector),
        ocr: ocr_marker,
    };
    with_retry_profile(ctx.retry_profile, || {
        ml_commit::commit_added_faces(ctx.session, ctx.store, &indexed, &added, &upload, &markers)
    })
    .await
    .map_err(UpgradeError::Commit)?;
    Ok(added.len())
}

/// The faces of `indexed` to add to the `existing` faces: those overlapping
/// no existing face. The existing faces must have been found in an image of
/// the same size (`existing_size`, from their face part).
pub fn faces_to_add(
    existing: &[ente_photos::ml_db::FaceRow],
    existing_size: Option<(i64, i64)>,
    indexed: &Indexed,
) -> Result<Vec<IndexedFace>, Skipped> {
    let (existing_width, existing_height) = existing_size.unwrap_or((0, 0));
    if (existing_width, existing_height) != (indexed.width, indexed.height) {
        return Err(Skipped::FaceDimensionsDiffer {
            existing_width,
            existing_height,
            width: indexed.width,
            height: indexed.height,
        });
    }
    let boxes: Vec<[f64; 4]> = existing
        .iter()
        .filter_map(|face| serde_json::from_str::<StoredDetection>(&face.detection_json).ok())
        .map(|detection| {
            let bounds = detection.bounds;
            [
                bounds.x,
                bounds.y,
                bounds.x + bounds.width,
                bounds.y + bounds.height,
            ]
        })
        .collect();
    Ok(indexed
        .faces
        .iter()
        .flatten()
        .filter(|face| {
            let candidate = face.box_xyxy.map(f64::from);
            boxes
                .iter()
                .all(|existing| iou(existing, &candidate) < ADDED_FACE_MAX_IOU)
        })
        .map(|face| IndexedFace {
            face_id: face.face_id.clone(),
            box_xyxy: face.box_xyxy,
            landmarks: face.landmarks.clone(),
            score: face.score,
            blur: face.blur,
            embedding: face.embedding.clone(),
        })
        .collect())
}

fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let area = |r: &[f64; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let width = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let height = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let intersection = width * height;
    let union = area(a) + area(b) - intersection;
    if union > 0.0 {
        intersection / union
    } else {
        0.0
    }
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
        run_faces: plan.detects_faces(),
        run_clip: plan.run_clip,
        run_pets: plan.run_pets,
        generate_face_crops: false,
        face_detection: plan.face_detection(),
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
        run_faces: plan.detects_faces(),
        run_clip: plan.run_clip,
        run_pets: plan.run_pets,
        generate_face_crops: false,
        face_detection: plan.face_detection(),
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

/// Classifies a [`public_metadata::Error`] from writing a caption into an
/// indexing [`Outcome`].
pub fn classify_metadata_error(error: public_metadata::Error) -> Outcome {
    if matches!(error, public_metadata::Error::Conflict(_)) {
        return Outcome::Conflict;
    }
    let Some(http) = error.http() else {
        return Outcome::Permanent(PermanentFailure::InvalidResult(error.to_string()));
    };
    match http.status_code() {
        Some(401) => Outcome::Fatal(FatalError::Unauthorized),
        Some(status) if (400..500).contains(&status) && !is_network_http_error(http) => {
            Outcome::Permanent(PermanentFailure::UploadRejected { status })
        }
        _ => Outcome::Retry(NetworkError::Http(http.to_string())),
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
        error @ ml_commit::Error::TooManyValues(_) => {
            Outcome::Permanent(PermanentFailure::ResultTooLarge(error.to_string()))
        }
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

    const DETECTOR: &str = "tiled-v1";

    fn face_options(override_existing: bool, user_id: i64) -> IndexOptions<'static> {
        IndexOptions {
            faces: Some(FaceOptions {
                detector_id: DETECTOR,
                override_existing,
                user_id,
            }),
            ..plain_options()
        }
    }

    /// `mldata` as a phone writes it: two faces in a 4000x3000 photo.
    fn phone_json(file_id: i64, faces: Value, extra: Value) -> Vec<u8> {
        let mut data = json!({
            "face": {"version": 1, "client": "io.ente.photos/1.2", "width": 4000, "height": 3000, "faces": faces},
            "clip": {"version": 1, "client": "io.ente.photos/1.2", "embedding": clip_vec()},
        });
        for (key, value) in extra.as_object().into_iter().flatten() {
            data[key] = value.clone();
        }
        let _ = file_id;
        serde_json::to_vec(&data).unwrap()
    }

    fn phone_face(file_id: i64, index: usize, box_xywh: [f64; 4]) -> Value {
        let [x, y, width, height] = box_xywh;
        json!({
            "faceID": format!("{file_id}_{index}"),
            "embedding": [0.5, -0.25, 0.125],
            "detection": {
                "box": {"x": x, "y": y, "width": width, "height": height},
                "landmarks": [
                    {"x": x + 0.2 * width, "y": y + 0.3 * height},
                    {"x": x + 0.8 * width, "y": y + 0.3 * height},
                    {"x": x + 0.5 * width, "y": y + 0.5 * height},
                    {"x": x + 0.3 * width, "y": y + 0.8 * height},
                    {"x": x + 0.7 * width, "y": y + 0.8 * height},
                ],
            },
            "score": 0.9,
            "blur": 120.0,
        })
    }

    fn phone_faces(file_id: i64) -> Value {
        json!([
            phone_face(file_id, 1, [0.1, 0.2, 0.3, 0.5]),
            phone_face(file_id, 2, [0.6, 0.2, 0.2, 0.3]),
        ])
    }

    fn remote_of(file_id: i64, raw: Vec<u8>, updated_at: i64) -> RemoteMlData {
        RemoteMlData {
            parsed: Some(MlData::from_json(file_id, &raw).unwrap()),
            raw_json: Some(raw),
            updated_at: Some(updated_at),
        }
    }

    fn detected(file_id: i64, box_xyxy: [f32; 4]) -> FaceResult {
        let [x_min, y_min, x_max, y_max] = box_xyxy;
        let mut face = sample_face(file_id);
        face.face_id = format!("{file_id}_new_{x_min}_{y_min}");
        face.detection.box_xyxy = box_xyxy;
        face.detection.keypoints = [
            [x_min + 0.2 * (x_max - x_min), y_min + 0.3 * (y_max - y_min)],
            [x_min + 0.8 * (x_max - x_min), y_min + 0.3 * (y_max - y_min)],
            [x_min + 0.5 * (x_max - x_min), y_min + 0.5 * (y_max - y_min)],
            [x_min + 0.3 * (x_max - x_min), y_min + 0.8 * (y_max - y_min)],
            [x_min + 0.7 * (x_max - x_min), y_min + 0.8 * (y_max - y_min)],
        ];
        face
    }

    fn opened(body: &Mutex<Option<Vec<u8>>>, key: &Key) -> Value {
        let body = body.lock().unwrap().clone().unwrap();
        let sealed: ml_data::Sealed = serde_json::from_slice(&body).unwrap();
        serde_json::from_slice(&sealed.open_json(key).unwrap()).unwrap()
    }

    #[test]
    fn faces_are_upgraded_only_with_override_for_owned_files_without_the_marker() {
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(30, "a.jpg");
        let phone = remote_of(30, phone_json(30, phone_faces(30), json!({})), 1);
        let marked = |detector: &str, version: i64| {
            remote_of(
                30,
                phone_json(
                    30,
                    phone_faces(30),
                    json!({"cliEnhance": {"faces": {"version": version, "detector": detector}}}),
                ),
                1,
            )
        };
        let plan = |remote: Option<&RemoteMlData>, options: &IndexOptions<'_>| {
            plan_file(&store, &file, remote, options).unwrap()
        };

        let untouched = plan(Some(&phone), &plain_options());
        assert!(!untouched.needs_inference() && !untouched.tiled_faces);
        let without_override = plan(Some(&phone), &face_options(false, 7));
        assert!(!without_override.needs_inference());
        assert!(without_override.tiled_faces);

        let upgrade = plan(Some(&phone), &face_options(true, 7));
        assert_eq!(
            upgrade,
            FilePlan {
                ocr: None,
                run_faces: false,
                run_clip: false,
                run_pets: false,
                upgrade_faces: true,
                tiled_faces: true,
            }
        );
        assert!(upgrade.needs_inference() && upgrade.needs_upload() && upgrade.detects_faces());
        assert_eq!(upgrade.face_detection(), FaceDetectionMode::Tiled);
        assert!(!plan(Some(&marked(DETECTOR, 1)), &face_options(true, 7)).upgrade_faces);
        assert!(
            plan(
                Some(&marked("custom:0123456789ab", 1)),
                &face_options(true, 7)
            )
            .upgrade_faces
        );
        assert!(plan(Some(&marked(DETECTOR, 2)), &face_options(true, 7)).upgrade_faces);
        // Files of other people are never changed.
        assert!(!plan(Some(&phone), &face_options(true, 8)).upgrade_faces);

        // Files without remote faces are indexed, not upgraded.
        let new_file = plan(None, &face_options(true, 7));
        assert!(new_file.run_faces && new_file.run_clip && !new_file.upgrade_faces);
        assert_eq!(new_file.face_detection(), FaceDetectionMode::Tiled);
        assert_eq!(
            plan(None, &plain_options()).face_detection(),
            FaceDetectionMode::Standard
        );
    }

    #[test]
    fn faces_overlapping_an_existing_face_are_not_added() {
        let existing = MlData::from_json(31, &phone_json(31, phone_faces(31), json!({})))
            .unwrap()
            .faces
            .unwrap();
        let indexed = |width: i64, height: i64, faces: Vec<[f32; 4]>| Indexed {
            file_id: 31,
            width,
            height,
            faces: Some(
                faces
                    .into_iter()
                    .map(|box_xyxy| IndexedFace {
                        face_id: format!("31_{}", box_xyxy[0]),
                        box_xyxy,
                        landmarks: vec![[0.5, 0.5]; 5],
                        score: 0.8,
                        blur: 100.0,
                        embedding: vec![0.1],
                    })
                    .collect(),
            ),
            clip: None,
        };

        let added = faces_to_add(
            &existing,
            Some((4000, 3000)),
            &indexed(
                4000,
                3000,
                vec![
                    // The first phone face again.
                    [0.1, 0.2, 0.4, 0.7],
                    // Overlapping the second one by an IoU of 0.45.
                    [0.65, 0.25, 0.85, 0.55],
                    // Overlapping it by an IoU of 0.2.
                    [0.7, 0.3, 0.9, 0.6],
                    // Apart from both.
                    [0.4, 0.8, 0.45, 0.9],
                ],
            ),
        )
        .unwrap();
        let boxes: Vec<[f32; 4]> = added.iter().map(|face| face.box_xyxy).collect();
        assert_eq!(boxes, [[0.7, 0.3, 0.9, 0.6], [0.4, 0.8, 0.45, 0.9]]);

        assert_eq!(
            faces_to_add(
                &existing,
                Some((4000, 3000)),
                &indexed(3000, 4000, vec![[0.4, 0.8, 0.45, 0.9]])
            )
            .err(),
            Some(Skipped::FaceDimensionsDiffer {
                existing_width: 4000,
                existing_height: 3000,
                width: 3000,
                height: 4000,
            })
        );
    }

    #[tokio::test]
    async fn an_upgrade_adds_faces_after_the_existing_ones_and_marks_the_file() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(32, "a.jpg");
        let raw = phone_json(32, phone_faces(32), json!({"futureKey": {"kept": true}}));
        let remote = remote_of(32, raw.clone(), 77);
        let body: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
        let capture = body.clone();
        let put = server
            .mock("PUT", "/files/data")
            .match_body(Matcher::PartialJson(
                json!({"fileID": 32, "lastUpdatedAt": 77}),
            ))
            .with_body_from_request(move |req| {
                *capture.lock().unwrap() = Some(req.body().unwrap().clone());
                Vec::new()
            })
            .expect(1)
            .create_async()
            .await;
        let options = face_options(true, 7);
        let plan = plan_file(&store, &file, Some(&remote), &options).unwrap();
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: Some(&remote),
            plan,
            options: &options,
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
                assert!(req.run_faces && !req.run_clip);
                assert_eq!(req.face_detection, FaceDetectionMode::Tiled);
                Ok(sample_analysis(
                    32,
                    Some(vec![
                        detected(32, [0.1, 0.2, 0.4, 0.7]),
                        detected(32, [0.4, 0.8, 0.45, 0.9]),
                    ]),
                    None,
                    false,
                ))
            },
        )
        .await;

        let Outcome::Indexed(stats) = outcome else {
            panic!("{outcome:?}");
        };
        assert!(stats.upgraded && stats.uploaded);
        assert_eq!(stats.face_count, 1);
        put.assert_async().await;
        let written = opened(&body, &file.key);
        let before: Value = serde_json::from_slice(&raw).unwrap();
        let faces = written["face"]["faces"].as_array().unwrap();
        assert_eq!(faces.len(), 3);
        assert_eq!(faces[..2], before["face"]["faces"].as_array().unwrap()[..]);
        assert_eq!(faces[2]["faceID"], "32_new_0.4_0.8");
        for key in ["client", "width", "height", "version"] {
            assert_eq!(written["face"][key], before["face"][key], "{key}");
        }
        assert_eq!(written["clip"], before["clip"]);
        assert_eq!(written["futureKey"], json!({"kept": true}));
        assert_eq!(
            written["cliEnhance"],
            json!({"faces": {"version": 1, "detector": DETECTOR}})
        );
        let stored = store
            .db()
            .get_faces_for_file_ids(&[32], FACE_ML_VERSION)
            .unwrap();
        assert_eq!(stored.len(), 3);
        assert_eq!(
            store
                .db()
                .get_clip_embeddings_for_file_ids_from_version(&[32], CLIP_ML_VERSION)
                .unwrap()
                .len(),
            1
        );
    }

    /// Runs an upgrade of `file` against `remote`, finding `found`, and
    /// returns the outcome and the `mldata` uploaded, if any.
    async fn upgrade_with(
        server: &mut Server,
        store: &MlStore,
        file: &IndexableFile,
        remote: &RemoteMlData,
        found: Vec<FaceResult>,
    ) -> (Outcome, Option<Value>) {
        let session = session(server.url());
        let body: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
        let capture = body.clone();
        let _put = server
            .mock("PUT", "/files/data")
            .with_body_from_request(move |req| {
                *capture.lock().unwrap() = Some(req.body().unwrap().clone());
                Vec::new()
            })
            .create_async()
            .await;
        let options = face_options(true, 7);
        let ctx = CommitContext {
            session: &session,
            store,
            file,
            existing_remote: Some(remote),
            plan: plan_file(store, file, Some(remote), &options).unwrap(),
            options: &options,
            retry_profile: None,
        };
        let id = file.id;
        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            move |_| {
                let found = found.clone();
                async move { Ok(sample_analysis(id, Some(found), None, false)) }
            },
        )
        .await;
        let sent = body.lock().unwrap().is_some();
        (outcome, sent.then(|| opened(&body, &file.key)))
    }

    #[tokio::test]
    async fn an_empty_face_list_is_upgraded_with_the_size_of_its_face_part() {
        let mut server = Server::new_async().await;
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(37, "a.jpg");
        let remote = remote_of(37, phone_json(37, json!([]), json!({})), 3);

        let (outcome, uploaded) = upgrade_with(
            &mut server,
            &store,
            &file,
            &remote,
            vec![detected(37, [0.4, 0.8, 0.45, 0.9])],
        )
        .await;
        assert!(
            matches!(
                outcome,
                Outcome::Indexed(IndexedStats {
                    upgraded: true,
                    face_count: 1,
                    ..
                })
            ),
            "{outcome:?}"
        );
        let uploaded = uploaded.unwrap();
        assert_eq!(uploaded["face"]["faces"].as_array().unwrap().len(), 1);
        assert_eq!(uploaded["cliEnhance"]["faces"]["detector"], DETECTOR);

        let (outcome, uploaded) = upgrade_with(
            &mut server,
            &store,
            &candidate(37, "a.jpg"),
            &remote,
            Vec::new(),
        )
        .await;
        assert!(
            matches!(
                outcome,
                Outcome::Indexed(IndexedStats {
                    upgraded: true,
                    face_count: 0,
                    ..
                })
            ),
            "{outcome:?}"
        );
        let uploaded = uploaded.unwrap();
        assert_eq!(uploaded["face"]["faces"], json!([]));
        assert_eq!(uploaded["cliEnhance"]["faces"]["detector"], DETECTOR);
    }

    #[tokio::test]
    async fn an_upgrade_after_a_conflict_keeps_what_the_other_device_wrote() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(38, "a.jpg");
        let remote = remote_of(38, phone_json(38, phone_faces(38), json!({})), 1);
        let concurrent = phone_json(
            38,
            json!([
                phone_face(38, 1, [0.1, 0.2, 0.3, 0.5]),
                phone_face(38, 2, [0.6, 0.2, 0.2, 0.3]),
                phone_face(38, 3, [0.05, 0.75, 0.1, 0.15]),
            ]),
            json!({"futureKey": {"from": "the other device"}}),
        );
        let stale = server
            .mock("PUT", "/files/data")
            .match_body(Matcher::PartialJson(json!({"lastUpdatedAt": 1})))
            .with_status(409)
            .expect(1)
            .create_async()
            .await;
        let body: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
        let capture = body.clone();
        let current = server
            .mock("PUT", "/files/data")
            .match_body(Matcher::PartialJson(json!({"lastUpdatedAt": 2})))
            .with_body_from_request(move |req| {
                *capture.lock().unwrap() = Some(req.body().unwrap().clone());
                Vec::new()
            })
            .expect(1)
            .create_async()
            .await;
        let fetch = server
            .mock("POST", "/files/data/fetch")
            .with_body(
                json!({"data": [crate::batch::tests::seal_payload(38, &file.key, &concurrent, 2)]})
                    .to_string(),
            )
            .expect(1)
            .create_async()
            .await;
        let options = face_options(true, 7);
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: Some(&remote),
            plan: plan_file(&store, &file, Some(&remote), &options).unwrap(),
            options: &options,
            retry_profile: None,
        };

        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |_| async move {
                Ok(sample_analysis(
                    38,
                    Some(vec![
                        // The face the other device found meanwhile.
                        detected(38, [0.05, 0.75, 0.15, 0.9]),
                        detected(38, [0.4, 0.8, 0.45, 0.9]),
                    ]),
                    None,
                    false,
                ))
            },
        )
        .await;

        assert!(
            matches!(
                outcome,
                Outcome::Indexed(IndexedStats {
                    upgraded: true,
                    face_count: 1,
                    ..
                })
            ),
            "{outcome:?}"
        );
        stale.assert_async().await;
        fetch.assert_async().await;
        current.assert_async().await;
        let written = opened(&body, &file.key);
        let other: Value = serde_json::from_slice(&concurrent).unwrap();
        let faces = written["face"]["faces"].as_array().unwrap();
        assert_eq!(faces[..3], other["face"]["faces"].as_array().unwrap()[..]);
        assert_eq!(faces.len(), 4);
        assert_eq!(written["futureKey"], json!({"from": "the other device"}));
        assert_eq!(written["cliEnhance"]["faces"]["detector"], DETECTOR);
        assert_eq!(
            store
                .db()
                .get_faces_for_file_ids(&[38], FACE_ML_VERSION)
                .unwrap()
                .len(),
            4
        );
    }

    #[tokio::test]
    async fn an_upgrade_skips_face_data_of_another_image_size() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(33, "a.jpg");
        let remote = remote_of(33, phone_json(33, phone_faces(33), json!({})), 5);
        let put = server
            .mock("PUT", "/files/data")
            .expect(0)
            .create_async()
            .await;
        let options = face_options(true, 7);
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: Some(&remote),
            plan: plan_file(&store, &file, Some(&remote), &options).unwrap(),
            options: &options,
            retry_profile: None,
        };

        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |_| async move {
                let mut result = sample_analysis(
                    33,
                    Some(vec![detected(33, [0.4, 0.8, 0.45, 0.9])]),
                    None,
                    false,
                );
                result.decoded_image_size = Dimensions {
                    width: 3000,
                    height: 4000,
                };
                Ok(result)
            },
        )
        .await;

        assert!(
            matches!(
                outcome,
                Outcome::Skipped(Skipped::FaceDimensionsDiffer { .. })
            ),
            "{outcome:?}"
        );
        put.assert_async().await;
        // This device keeps the faces the phone found.
        assert_eq!(
            store
                .db()
                .get_faces_for_file_ids(&[33], FACE_ML_VERSION)
                .unwrap()
                .len(),
            2
        );
    }

    #[tokio::test]
    async fn an_upgrade_tries_once_more_after_a_conflict_then_leaves_the_file() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(34, "a.jpg");
        let raw = phone_json(34, phone_faces(34), json!({}));
        let remote = remote_of(34, raw.clone(), 1);
        let mut conflicts = Vec::new();
        for updated_at in [1, 2] {
            conflicts.push(
                server
                    .mock("PUT", "/files/data")
                    .match_body(Matcher::PartialJson(
                        json!({"fileID": 34, "lastUpdatedAt": updated_at}),
                    ))
                    .with_status(409)
                    .expect(1)
                    .create_async()
                    .await,
            );
        }
        let fetch = server
            .mock("POST", "/files/data/fetch")
            .match_body(Matcher::PartialJson(json!({"fileIDs": [34]})))
            .with_body(
                json!({"data": [crate::batch::tests::seal_payload(34, &file.key, &raw, 2)]})
                    .to_string(),
            )
            .expect(1)
            .create_async()
            .await;
        let options = face_options(true, 7);
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: Some(&remote),
            plan: plan_file(&store, &file, Some(&remote), &options).unwrap(),
            options: &options,
            retry_profile: None,
        };

        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |_| async move {
                Ok(sample_analysis(
                    34,
                    Some(vec![detected(34, [0.4, 0.8, 0.45, 0.9])]),
                    None,
                    false,
                ))
            },
        )
        .await;

        assert!(matches!(outcome, Outcome::Conflict), "{outcome:?}");
        fetch.assert_async().await;
        for conflict in conflicts {
            conflict.assert_async().await;
        }
        assert!(
            store
                .db()
                .get_faces_for_file_ids(&[34], FACE_ML_VERSION)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn a_conflict_with_an_upgrade_by_another_run_settles_the_file() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(35, "a.jpg");
        let remote = remote_of(35, phone_json(35, phone_faces(35), json!({})), 1);
        let upgraded = phone_json(
            35,
            phone_faces(35),
            json!({"cliEnhance": {"faces": {"version": 1, "detector": DETECTOR}}}),
        );
        let put = server
            .mock("PUT", "/files/data")
            .with_status(409)
            .expect(1)
            .create_async()
            .await;
        let fetch = server
            .mock("POST", "/files/data/fetch")
            .with_body(
                json!({"data": [crate::batch::tests::seal_payload(35, &file.key, &upgraded, 2)]})
                    .to_string(),
            )
            .expect(1)
            .create_async()
            .await;
        let options = face_options(true, 7);
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: Some(&remote),
            plan: plan_file(&store, &file, Some(&remote), &options).unwrap(),
            options: &options,
            retry_profile: None,
        };

        let outcome = analyze_and_commit_with(
            &ctx,
            ModelPaths::default(),
            Source {
                bytes: b"img".to_vec(),
                extension: Some("jpg".to_owned()),
            },
            |_| async move {
                Ok(sample_analysis(
                    35,
                    Some(vec![detected(35, [0.4, 0.8, 0.45, 0.9])]),
                    None,
                    false,
                ))
            },
        )
        .await;

        assert!(matches!(outcome, Outcome::AlreadyIndexed), "{outcome:?}");
        put.assert_async().await;
        fetch.assert_async().await;
        assert_eq!(
            store
                .db()
                .get_faces_for_file_ids(&[35], FACE_ML_VERSION)
                .unwrap()
                .len(),
            2
        );
    }

    #[tokio::test]
    async fn new_files_get_tiled_faces_and_the_marker() {
        let mut server = Server::new_async().await;
        let session = session(server.url());
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        let file = candidate(36, "a.jpg");
        let body: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
        let capture = body.clone();
        let put = server
            .mock("PUT", "/files/data")
            .with_body_from_request(move |req| {
                *capture.lock().unwrap() = Some(req.body().unwrap().clone());
                Vec::new()
            })
            .expect(1)
            .create_async()
            .await;
        let options = face_options(false, 7);
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: None,
            plan: plan_file(&store, &file, None, &options).unwrap(),
            options: &options,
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
                assert_eq!(req.face_detection, FaceDetectionMode::Tiled);
                Ok(sample_analysis(
                    36,
                    Some(vec![sample_face(36)]),
                    Some(clip_vec()),
                    false,
                ))
            },
        )
        .await;

        assert!(matches!(
            outcome,
            Outcome::Indexed(IndexedStats {
                upgraded: false,
                face_count: 1,
                ..
            })
        ));
        put.assert_async().await;
        let written = opened(&body, &file.key);
        assert_eq!(written["cliEnhance"]["faces"]["detector"], DETECTOR);
        assert_eq!(written["face"]["faces"].as_array().unwrap().len(), 1);
    }

    fn plain_options() -> IndexOptions<'static> {
        IndexOptions {
            ocr: None,
            client: "io.ente.cli/test",
            pets: false,
            converter: None,
            faces: None,
        }
    }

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
            used_cuda: false,
        }
    }

    #[test]
    fn flag_bits_match_desktop_index_flags() {
        assert_eq!(index_flags(false, false, false), 1);
        assert_eq!(index_flags(true, false, false), 3);
        assert_eq!(index_flags(false, true, false), 5);
        assert_eq!(index_flags(true, true, false), 7);
        assert_eq!(index_flags(false, false, true), 9);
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

        assert!(matches!(
            classify_commit_error(ml_commit::Error::TooManyValues("face")),
            Outcome::Permanent(PermanentFailure::ResultTooLarge(_))
        ));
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
            ocr: None,
            client: "io.ente.cli/test",
            pets: false,
            converter: None,
            faces: None,
        };
        assert_eq!(
            prepare_plan(&store, &candidate(7, "a.jpg"), Some(&remote), &opts).unwrap(),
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
            ocr: None,
            client: "io.ente.cli/test",
            pets: true,
            converter: None,
            faces: None,
        };
        let plan_pets =
            plan_file(&store, &candidate(7, "a.jpg"), Some(&remote), &opts_pets).unwrap();
        assert_eq!(
            plan_pets,
            FilePlan {
                ocr: None,
                run_faces: false,
                run_clip: false,
                run_pets: true,
                upgrade_faces: false,
                tiled_faces: false,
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
            ocr: None,
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: None,
            faces: None,
        };
        let plan = plan_file(&store, &candidate(9, "a.jpg"), Some(&remote), &opts).unwrap();
        assert_eq!(
            plan,
            FilePlan {
                ocr: None,
                run_faces: false,
                run_clip: true,
                run_pets: false,
                upgrade_faces: false,
                tiled_faces: false,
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
            ocr: None,
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: None,
            faces: None,
        };
        let plan = plan_file(&store, &candidate(15, "a.jpg"), Some(&remote), &opts).unwrap();
        assert_eq!(
            plan,
            FilePlan {
                ocr: None,
                run_faces: true,
                run_clip: true,
                run_pets: false,
                upgrade_faces: false,
                tiled_faces: false,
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
            ocr: None,
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: Some(converter),
            faces: None,
        };
        let file = candidate(10, "shot.CR2");
        let plan = FilePlan {
            ocr: None,
            run_faces: true,
            run_clip: true,
            run_pets: false,
            upgrade_faces: false,
            tiled_faces: false,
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
            ocr: None,
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: Some(missing),
            faces: None,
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
            ocr: None,
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: Some(jpg_converter),
            faces: None,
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
            ocr: None,
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: None,
            faces: None,
        };
        let ctx = CommitContext {
            session: &session,
            store: &store,
            file: &file,
            existing_remote: None,
            plan: FilePlan {
                ocr: None,
                run_faces: true,
                run_clip: true,
                run_pets: false,
                upgrade_faces: false,
                tiled_faces: false,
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
            prepare_plan(
                &store,
                &candidate(20, "a.jpg"),
                Some(&remote_20),
                &plain_options()
            )
            .unwrap(),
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
            ocr: None,
            client: "io.ente.cli/0.4.10",
            pets: false,
            converter: None,
            faces: None,
        };
        let plan_21 = plan_file(
            &store,
            &candidate(21, "a.jpg"),
            Some(&remote_21),
            &plain_options(),
        )
        .unwrap();
        assert_eq!(
            plan_21,
            FilePlan {
                ocr: None,
                run_faces: false,
                run_clip: true,
                run_pets: false,
                upgrade_faces: false,
                tiled_faces: false,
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
        let plan_22 = plan_file(
            &store,
            &candidate(22, "a.jpg"),
            Some(&remote_22),
            &plain_options(),
        )
        .unwrap();
        assert_eq!(
            plan_22,
            FilePlan {
                ocr: None,
                run_faces: true,
                run_clip: false,
                run_pets: false,
                upgrade_faces: false,
                tiled_faces: false,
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

    mod ocr {
        use std::collections::HashMap;

        use ente_core::b64;
        use ente_core::crypto::blob;
        use ente_ml::ocr::{Point, TextBlock};

        use super::*;

        fn ocr_options(metadata: &HashMap<i64, Current>) -> IndexOptions<'_> {
            IndexOptions {
                ocr: Some(OcrOptions {
                    user_id: 7,
                    public_metadata: metadata,
                }),
                ..face_options(false, 7)
            }
        }

        fn sealed_metadata(fields: &Value, version: i64, key: &Key) -> Value {
            let encrypted = blob::encrypt_json(fields, key).unwrap();
            json!({
                "version": version,
                "count": fields.as_object().unwrap().len(),
                "data": b64::encode(&encrypted.encrypted_data),
                "header": b64::encode(encrypted.decryption_header.as_bytes()),
            })
        }

        fn remote_file(id: i64, updated_at: i64, metadata: Value) -> Value {
            json!({
                "id": id,
                "collectionID": 3,
                "ownerID": 7,
                "encryptedKey": "",
                "keyDecryptionNonce": "",
                "file": {"decryptionHeader": ""},
                "metadata": {"decryptionHeader": ""},
                "isDeleted": false,
                "updationTime": updated_at,
                "pubMagicMetadata": metadata,
            })
        }

        fn synced(file: &IndexableFile, fields: Value, version: i64) -> Current {
            let remote = remote_file(file.id, 900, sealed_metadata(&fields, version, &file.key));
            Current::open(&serde_json::from_value(remote).unwrap(), &file.key).unwrap()
        }

        fn sign() -> TextDetectionResult {
            let block = |text: &str, y: f32| TextBlock {
                text: text.to_owned(),
                confidence: 0.95,
                points: [
                    Point { x: 10.0, y },
                    Point { x: 200.0, y },
                    Point {
                        x: 200.0,
                        y: y + 40.0,
                    },
                    Point {
                        x: 10.0,
                        y: y + 40.0,
                    },
                ],
                characters: Vec::new(),
            };
            TextDetectionResult {
                blocks: vec![block("OPEN DAILY", 200.0), block("BAKERY", 50.0)],
                image_width: 1200,
                image_height: 400,
                used_coreml: false,
                used_webgpu: false,
                used_cuda: true,
            }
        }

        fn metadata_fields(request: &[u8], key: &Key) -> (Value, Value) {
            let body: Value = serde_json::from_slice(request).unwrap();
            let metadata = body["metadataList"][0]["magicMetadata"].clone();
            let decrypted = blob::decrypt(
                &b64::decode(metadata["data"].as_str().unwrap()).unwrap(),
                &Header::try_from_slice(
                    &b64::decode(metadata["header"].as_str().unwrap()).unwrap(),
                )
                .unwrap(),
                key,
            )
            .unwrap();
            (metadata, serde_json::from_slice(&decrypted).unwrap())
        }

        async fn capture(
            server: &mut Server,
            method: &str,
            path: &str,
            status: usize,
            hits: usize,
        ) -> (mockito::Mock, Arc<Mutex<Option<Vec<u8>>>>) {
            let body: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
            let captured = body.clone();
            let mock = server
                .mock(method, path)
                .with_status(status)
                .with_body_from_request(move |request| {
                    *captured.lock().unwrap() = Some(request.body().unwrap().clone());
                    Vec::new()
                })
                .expect(hits)
                .create_async()
                .await;
            (mock, body)
        }

        async fn read_with(
            session: &Session,
            store: &MlStore,
            file: &IndexableFile,
            remote: Option<&RemoteMlData>,
            options: &IndexOptions<'_>,
            text: TextDetectionResult,
        ) -> Outcome {
            let ctx = CommitContext {
                session,
                store,
                file,
                existing_remote: remote,
                plan: plan_file(store, file, remote, options).unwrap(),
                options,
                retry_profile: None,
            };
            let id = file.id;
            analyze_read_and_commit(
                &ctx,
                ModelPaths::default(),
                Source {
                    bytes: b"img".to_vec(),
                    extension: Some("jpg".to_owned()),
                },
                move |req| async move {
                    assert!(req.run_faces && req.run_clip, "only new files are analysed");
                    Ok(sample_analysis(
                        id,
                        Some(Vec::new()),
                        Some(clip_vec()),
                        false,
                    ))
                },
                move |bytes| {
                    let text = text.clone();
                    async move {
                        assert_eq!(bytes, b"img");
                        (bytes, Ok(text))
                    }
                },
            )
            .await
        }

        /// Answers `hits` fetches of the file's `mldata` with `remote`.
        async fn mldata_fetch(
            server: &mut Server,
            file: &IndexableFile,
            remote: &RemoteMlData,
            hits: usize,
        ) -> mockito::Mock {
            let raw = remote.raw_json.as_ref().unwrap();
            let updated_at = remote.updated_at.unwrap();
            server
                .mock("POST", "/files/data/fetch")
                .with_body(
                    json!({"data": [crate::batch::tests::seal_payload(file.id, &file.key, raw, updated_at)]})
                        .to_string(),
                )
                .expect(hits)
                .create_async()
                .await
        }

        #[tokio::test]
        async fn a_caption_conflict_after_another_run_read_the_text_writes_nothing() {
            let mut server = Server::new_async().await;
            let session = session(server.url());
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let file = candidate(46, "sign.jpg");
            let remote = remote_of(46, phone_json(46, phone_faces(46), json!({})), 5);
            let metadata = HashMap::from([(46, synced(&file, json!({"caption": "Trip"}), 2))]);
            // Another run wrote the section and the marker, and the user
            // has deleted the section since.
            let marked = remote_of(
                46,
                phone_json(
                    46,
                    phone_faces(46),
                    json!({"cliEnhance": {"ocr": {"version": 1, "captioned": true}}}),
                ),
                9,
            );
            let (caption, _) =
                capture(&mut server, "PUT", "/files/public-magic-metadata", 409, 1).await;
            // The caption is read again first, then the marker.
            let deleted = sealed_metadata(&json!({"caption": "Trip"}), 4, &file.key);
            let diff = server
                .mock("GET", "/collections/v2/diff")
                .match_query(Matcher::Any)
                .with_body(
                    json!({"diff": [remote_file(46, 990, deleted)], "hasMore": false}).to_string(),
                )
                .expect(1)
                .create_async()
                .await;
            let fetch = mldata_fetch(&mut server, &file, &marked, 1).await;
            let (put, _) = capture(&mut server, "PUT", "/files/data", 200, 0).await;

            let outcome = read_with(
                &session,
                &store,
                &file,
                Some(&remote),
                &ocr_options(&metadata),
                sign(),
            )
            .await;

            assert!(matches!(outcome, Outcome::Conflict), "{outcome:?}");
            caption.assert_async().await;
            fetch.assert_async().await;
            diff.assert_async().await;
            put.assert_async().await;
        }

        #[tokio::test]
        async fn a_caption_conflict_on_a_photo_not_indexed_anywhere_is_read_again() {
            let mut server = Server::new_async().await;
            let session = session(server.url());
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let file = candidate(48, "sign.jpg");
            let metadata = HashMap::from([(48, synced(&file, json!({}), 2))]);
            let stale = server
                .mock("PUT", "/files/public-magic-metadata")
                .match_body(Matcher::PartialJson(
                    json!({"metadataList": [{"id": 48, "magicMetadata": {"version": 2}}]}),
                ))
                .with_status(409)
                .expect(1)
                .create_async()
                .await;
            let edited = sealed_metadata(&json!({"caption": "Edited"}), 3, &file.key);
            let diff = server
                .mock("GET", "/collections/v2/diff")
                .match_query(Matcher::Any)
                .with_body(
                    json!({"diff": [remote_file(48, 950, edited)], "hasMore": false}).to_string(),
                )
                .expect(1)
                .create_async()
                .await;
            // It has no machine learning data anywhere yet.
            let none = server
                .mock("POST", "/files/data/fetch")
                .with_body(json!({"data": []}).to_string())
                .expect(1)
                .create_async()
                .await;
            let fresh = server
                .mock("PUT", "/files/public-magic-metadata")
                .match_body(Matcher::PartialJson(
                    json!({"metadataList": [{"id": 48, "magicMetadata": {"version": 3}}]}),
                ))
                .expect(1)
                .create_async()
                .await;
            let (put, _) = capture(&mut server, "PUT", "/files/data", 200, 1).await;

            let outcome = read_with(
                &session,
                &store,
                &file,
                None,
                &ocr_options(&metadata),
                sign(),
            )
            .await;

            assert!(matches!(outcome, Outcome::Indexed(_)), "{outcome:?}");
            stale.assert_async().await;
            diff.assert_async().await;
            none.assert_async().await;
            fresh.assert_async().await;
            put.assert_async().await;
        }

        #[tokio::test]
        async fn a_skipped_upgrade_keeps_the_faces_the_marker_was_written_on() {
            let mut server = Server::new_async().await;
            let session = session(server.url());
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let file = candidate(49, "sign.jpg");
            let remote = remote_of(49, phone_json(49, phone_faces(49), json!({})), 5);
            let metadata = HashMap::from([(49, synced(&file, json!({}), 2))]);
            let options = IndexOptions {
                ocr: Some(OcrOptions {
                    user_id: 7,
                    public_metadata: &metadata,
                }),
                ..face_options(true, 7)
            };
            let (caption, _) =
                capture(&mut server, "PUT", "/files/public-magic-metadata", 200, 1).await;
            let stale = server
                .mock("PUT", "/files/data")
                .match_body(Matcher::PartialJson(json!({"lastUpdatedAt": 5})))
                .with_status(409)
                .expect(1)
                .create_async()
                .await;
            // Another device left one face meanwhile.
            let latest = remote_of(
                49,
                phone_json(49, json!([phone_faces(49)[0]]), json!({})),
                8,
            );
            let fetch = mldata_fetch(&mut server, &file, &latest, 1).await;
            let marker = server
                .mock("PUT", "/files/data")
                .match_body(Matcher::PartialJson(json!({"lastUpdatedAt": 8})))
                .expect(1)
                .create_async()
                .await;
            let plan = plan_file(&store, &file, Some(&remote), &options).unwrap();
            let ctx = CommitContext {
                session: &session,
                store: &store,
                file: &file,
                existing_remote: Some(&remote),
                plan,
                options: &options,
                retry_profile: None,
            };

            let outcome = analyze_read_and_commit(
                &ctx,
                ModelPaths::default(),
                Source {
                    bytes: b"img".to_vec(),
                    extension: Some("jpg".to_owned()),
                },
                |_| async {
                    let mut result = sample_analysis(
                        49,
                        Some(vec![detected(49, [0.4, 0.8, 0.45, 0.9])]),
                        None,
                        false,
                    );
                    // Another size than the phone's results are for.
                    result.decoded_image_size = Dimensions {
                        width: 3000,
                        height: 4000,
                    };
                    Ok(result)
                },
                |bytes| async move { (bytes, Ok(sign())) },
            )
            .await;

            assert!(
                matches!(
                    outcome,
                    Outcome::Skipped(Skipped::FaceDimensionsDiffer { .. })
                ),
                "{outcome:?}"
            );
            caption.assert_async().await;
            stale.assert_async().await;
            fetch.assert_async().await;
            marker.assert_async().await;
            assert_eq!(
                store
                    .db()
                    .get_faces_for_file_ids(&[49], FACE_ML_VERSION)
                    .unwrap()
                    .len(),
                1
            );
        }

        #[tokio::test]
        async fn faces_added_meanwhile_still_get_the_ocr_marker() {
            let mut server = Server::new_async().await;
            let session = session(server.url());
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let file = candidate(47, "sign.jpg");
            let remote = remote_of(47, phone_json(47, phone_faces(47), json!({})), 5);
            let metadata = HashMap::from([(47, synced(&file, json!({}), 2))]);
            let options = IndexOptions {
                ocr: Some(OcrOptions {
                    user_id: 7,
                    public_metadata: &metadata,
                }),
                ..face_options(true, 7)
            };
            let (caption, _) =
                capture(&mut server, "PUT", "/files/public-magic-metadata", 200, 1).await;
            let stale = server
                .mock("PUT", "/files/data")
                .match_body(Matcher::PartialJson(json!({"lastUpdatedAt": 5})))
                .with_status(409)
                .expect(1)
                .create_async()
                .await;
            // Another run added faces with the same detector meanwhile.
            let upgraded = remote_of(
                47,
                phone_json(
                    47,
                    phone_faces(47),
                    json!({"cliEnhance": {"faces": {"version": 1, "detector": DETECTOR}}}),
                ),
                8,
            );
            let fetch = mldata_fetch(&mut server, &file, &upgraded, 1).await;
            let body: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
            let captured = body.clone();
            let marker = server
                .mock("PUT", "/files/data")
                .match_body(Matcher::PartialJson(json!({"lastUpdatedAt": 8})))
                .with_body_from_request(move |request| {
                    *captured.lock().unwrap() = Some(request.body().unwrap().clone());
                    Vec::new()
                })
                .expect(1)
                .create_async()
                .await;
            let plan = plan_file(&store, &file, Some(&remote), &options).unwrap();
            assert!(plan.upgrade_faces && plan.ocr.is_some());
            let ctx = CommitContext {
                session: &session,
                store: &store,
                file: &file,
                existing_remote: Some(&remote),
                plan,
                options: &options,
                retry_profile: None,
            };

            let outcome = analyze_read_and_commit(
                &ctx,
                ModelPaths::default(),
                Source {
                    bytes: b"img".to_vec(),
                    extension: Some("jpg".to_owned()),
                },
                |_| async {
                    Ok(sample_analysis(
                        47,
                        Some(vec![detected(47, [0.4, 0.8, 0.45, 0.9])]),
                        None,
                        false,
                    ))
                },
                |bytes| async move { (bytes, Ok(sign())) },
            )
            .await;

            assert!(matches!(outcome, Outcome::AlreadyIndexed), "{outcome:?}");
            caption.assert_async().await;
            stale.assert_async().await;
            fetch.assert_async().await;
            marker.assert_async().await;
            let data = opened(&body, &file.key);
            assert_eq!(
                data["cliEnhance"],
                json!({
                    "faces": {"version": 1, "detector": DETECTOR},
                    "ocr": {"version": 1, "captioned": true},
                })
            );
        }

        #[test]
        fn text_is_read_only_in_owned_photos_without_the_ocr_marker() {
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let metadata = HashMap::new();
            let options = ocr_options(&metadata);
            let marked = |marker: Value| {
                remote_of(
                    40,
                    phone_json(40, phone_faces(40), json!({"cliEnhance": {"ocr": marker}})),
                    1,
                )
            };
            let plan = |file: &IndexableFile, remote: Option<&RemoteMlData>| {
                plan_file(&store, file, remote, &options).unwrap()
            };
            let photo = candidate(40, "a.jpg");
            let phone = remote_of(40, phone_json(40, phone_faces(40), json!({})), 1);

            // An indexed photo only needs its text read.
            let indexed = plan(&photo, Some(&phone));
            assert_eq!(
                indexed.ocr,
                Some(OcrPlan {
                    previously_captioned: false
                })
            );
            assert!(indexed.needs_inference() && !indexed.needs_analysis());
            assert!(!indexed.needs_upload());
            // A new photo gets both.
            let new = plan(&photo, None);
            assert!(new.ocr.is_some() && new.run_faces && new.run_clip);
            let live = IndexableFile {
                kind: Kind::LivePhoto,
                ..candidate(40, "a.heic")
            };
            assert!(plan(&live, Some(&phone)).ocr.is_some());

            assert_eq!(
                plan(
                    &photo,
                    Some(&marked(json!({"version": 1, "captioned": false})))
                )
                .ocr,
                None
            );
            assert_eq!(
                plan(
                    &photo,
                    Some(&marked(json!({"version": 0, "captioned": true})))
                )
                .ocr,
                Some(OcrPlan {
                    previously_captioned: true
                })
            );
            let video = IndexableFile {
                kind: Kind::Video,
                ..candidate(40, "a.mp4")
            };
            assert_eq!(plan(&video, Some(&phone)).ocr, None);
            let shared = IndexableFile {
                owner_id: 8,
                ..candidate(40, "a.jpg")
            };
            assert_eq!(plan(&shared, Some(&phone)).ocr, None);
            assert_eq!(
                plan_file(&store, &photo, Some(&phone), &plain_options())
                    .unwrap()
                    .ocr,
                None
            );
        }

        #[tokio::test]
        async fn the_caption_is_written_before_the_marker() {
            let mut server = Server::new_async().await;
            let session = session(server.url());
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let file = candidate(41, "sign.jpg");
            let remote = remote_of(41, phone_json(41, phone_faces(41), json!({})), 5);
            let fields = json!({"caption": "Trip", "editedName": "sign.jpg", "lat": 1.5});
            let metadata = HashMap::from([(41, synced(&file, fields.clone(), 2))]);
            let (caption, caption_body) =
                capture(&mut server, "PUT", "/files/public-magic-metadata", 200, 1).await;
            let (put, ml_body) = capture(&mut server, "PUT", "/files/data", 200, 1).await;

            let outcome = read_with(
                &session,
                &store,
                &file,
                Some(&remote),
                &ocr_options(&metadata),
                sign(),
            )
            .await;

            let Outcome::Indexed(stats) = outcome else {
                panic!("{outcome:?}");
            };
            assert_eq!(stats.ocr, Some(OcrResult::Captioned));
            assert!(stats.ocr_only && stats.uploaded && !stats.upgraded);
            // What ran the text detector is reported.
            assert!(stats.used_cuda && !stats.used_coreml && !stats.used_webgpu);
            caption.assert_async().await;
            put.assert_async().await;
            let (envelope, written) =
                metadata_fields(&caption_body.lock().unwrap().clone().unwrap(), &file.key);
            assert_eq!(envelope["version"], 2);
            assert_eq!(envelope["count"], 3);
            let mut expected = fields;
            expected["caption"] = "Trip\n\nText in photo: BAKERY · OPEN DAILY".into();
            assert_eq!(written, expected);
            let data = opened(&ml_body, &file.key);
            assert_eq!(
                data["cliEnhance"],
                json!({"ocr": {"version": 1, "captioned": true}})
            );
            let before: Value = serde_json::from_slice(remote.raw_json.as_ref().unwrap()).unwrap();
            assert_eq!(data["face"], before["face"]);
            assert_eq!(data["clip"], before["clip"]);
            let sent: Value =
                serde_json::from_slice(&ml_body.lock().unwrap().clone().unwrap()).unwrap();
            assert_eq!(sent["lastUpdatedAt"], 5);
            // The remote faces are kept locally.
            assert_eq!(
                store
                    .db()
                    .get_faces_for_file_ids(&[41], FACE_ML_VERSION)
                    .unwrap()
                    .len(),
                2
            );
        }

        #[tokio::test]
        async fn a_new_photo_gets_its_caption_and_the_marker_with_its_results() {
            let mut server = Server::new_async().await;
            let session = session(server.url());
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let file = candidate(42, "blank.jpg");
            let metadata = HashMap::from([(42, synced(&file, json!({}), 1))]);
            let (caption, _) =
                capture(&mut server, "PUT", "/files/public-magic-metadata", 200, 0).await;
            let (put, ml_body) = capture(&mut server, "PUT", "/files/data", 200, 1).await;
            let no_text = TextDetectionResult {
                blocks: Vec::new(),
                image_width: 10,
                image_height: 10,
                used_coreml: false,
                used_webgpu: false,
                used_cuda: false,
            };

            let outcome = read_with(
                &session,
                &store,
                &file,
                None,
                &ocr_options(&metadata),
                no_text,
            )
            .await;

            let Outcome::Indexed(stats) = outcome else {
                panic!("{outcome:?}");
            };
            assert_eq!(stats.ocr, Some(OcrResult::NoText));
            assert!(!stats.ocr_only);
            caption.assert_async().await;
            put.assert_async().await;
            let data = opened(&ml_body, &file.key);
            assert_eq!(
                data["cliEnhance"]["ocr"],
                json!({"version": 1, "captioned": false})
            );
            assert_eq!(data["cliEnhance"]["faces"]["detector"], DETECTOR);
            assert_eq!(data["face"]["client"], "io.ente.cli/test");
        }

        #[tokio::test]
        async fn a_caption_changed_meanwhile_is_read_again_once() {
            let mut server = Server::new_async().await;
            let session = session(server.url());
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let file = candidate(43, "sign.jpg");
            let remote = remote_of(43, phone_json(43, phone_faces(43), json!({})), 5);
            let metadata = HashMap::from([(43, synced(&file, json!({"caption": "Trip"}), 2))]);
            let unmarked = mldata_fetch(&mut server, &file, &remote, 1).await;
            let stale = server
                .mock("PUT", "/files/public-magic-metadata")
                .match_body(Matcher::PartialJson(
                    json!({"metadataList": [{"id": 43, "magicMetadata": {"version": 2}}]}),
                ))
                .with_status(409)
                .expect(1)
                .create_async()
                .await;
            let edited = sealed_metadata(&json!({"caption": "Edited", "lat": 2.0}), 3, &file.key);
            let diff = server
                .mock("GET", "/collections/v2/diff")
                .match_query(Matcher::AllOf(vec![
                    Matcher::UrlEncoded("collectionID".into(), "3".into()),
                    Matcher::UrlEncoded("sinceTime".into(), "900".into()),
                ]))
                .with_body(
                    json!({"diff": [remote_file(43, 950, edited)], "hasMore": false}).to_string(),
                )
                .expect(1)
                .create_async()
                .await;
            let body: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
            let captured = body.clone();
            let fresh = server
                .mock("PUT", "/files/public-magic-metadata")
                .match_body(Matcher::PartialJson(
                    json!({"metadataList": [{"id": 43, "magicMetadata": {"version": 3}}]}),
                ))
                .with_body_from_request(move |request| {
                    *captured.lock().unwrap() = Some(request.body().unwrap().clone());
                    Vec::new()
                })
                .expect(1)
                .create_async()
                .await;
            let (put, _) = capture(&mut server, "PUT", "/files/data", 200, 1).await;

            let outcome = read_with(
                &session,
                &store,
                &file,
                Some(&remote),
                &ocr_options(&metadata),
                sign(),
            )
            .await;

            assert!(matches!(outcome, Outcome::Indexed(_)), "{outcome:?}");
            stale.assert_async().await;
            unmarked.assert_async().await;
            diff.assert_async().await;
            fresh.assert_async().await;
            put.assert_async().await;
            let (_, written) = metadata_fields(&body.lock().unwrap().clone().unwrap(), &file.key);
            assert_eq!(
                written,
                json!({"caption": "Edited\n\nText in photo: BAKERY · OPEN DAILY", "lat": 2.0})
            );
        }

        #[tokio::test]
        async fn a_second_caption_conflict_leaves_the_file_for_the_next_run() {
            let mut server = Server::new_async().await;
            let session = session(server.url());
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let file = candidate(44, "sign.jpg");
            let remote = remote_of(44, phone_json(44, phone_faces(44), json!({})), 5);
            let metadata = HashMap::from([(44, synced(&file, json!({}), 2))]);
            let _unmarked = mldata_fetch(&mut server, &file, &remote, 1).await;
            let (conflicts, _) =
                capture(&mut server, "PUT", "/files/public-magic-metadata", 409, 2).await;
            let edited = sealed_metadata(&json!({"caption": "x"}), 3, &file.key);
            let _diff = server
                .mock("GET", "/collections/v2/diff")
                .match_query(Matcher::Any)
                .with_body(
                    json!({"diff": [remote_file(44, 950, edited)], "hasMore": false}).to_string(),
                )
                .create_async()
                .await;
            let (put, _) = capture(&mut server, "PUT", "/files/data", 200, 0).await;

            let outcome = read_with(
                &session,
                &store,
                &file,
                Some(&remote),
                &ocr_options(&metadata),
                sign(),
            )
            .await;

            assert!(matches!(outcome, Outcome::Conflict), "{outcome:?}");
            conflicts.assert_async().await;
            // Without the marker, the next run reads the text again.
            put.assert_async().await;
        }

        #[tokio::test]
        async fn a_marker_conflict_is_retried_once_on_the_latest_mldata() {
            let mut server = Server::new_async().await;
            let session = session(server.url());
            let dir = TempDir::new().unwrap();
            let store = MlStore::open(dir.path().join("ml.db")).unwrap();
            let file = candidate(45, "blank.jpg");
            let remote = remote_of(45, phone_json(45, phone_faces(45), json!({})), 5);
            let metadata = HashMap::from([(45, synced(&file, json!({}), 2))]);
            let stale = server
                .mock("PUT", "/files/data")
                .match_body(Matcher::PartialJson(json!({"lastUpdatedAt": 5})))
                .with_status(409)
                .expect(1)
                .create_async()
                .await;
            // Another device left one face meanwhile.
            let latest = phone_json(45, json!([phone_faces(45)[0]]), json!({"futureKey": 1}));
            let fetch = server
                .mock("POST", "/files/data/fetch")
                .with_body(
                    json!({"data": [crate::batch::tests::seal_payload(45, &file.key, &latest, 8)]})
                        .to_string(),
                )
                .expect(1)
                .create_async()
                .await;
            let body: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
            let captured = body.clone();
            let fresh = server
                .mock("PUT", "/files/data")
                .match_body(Matcher::PartialJson(json!({"lastUpdatedAt": 8})))
                .with_body_from_request(move |request| {
                    *captured.lock().unwrap() = Some(request.body().unwrap().clone());
                    Vec::new()
                })
                .expect(1)
                .create_async()
                .await;
            let no_text = TextDetectionResult {
                blocks: Vec::new(),
                image_width: 10,
                image_height: 10,
                used_coreml: false,
                used_webgpu: false,
                used_cuda: false,
            };

            let outcome = read_with(
                &session,
                &store,
                &file,
                Some(&remote),
                &ocr_options(&metadata),
                no_text,
            )
            .await;

            assert!(
                matches!(
                    outcome,
                    Outcome::Indexed(IndexedStats {
                        ocr: Some(OcrResult::NoText),
                        ..
                    })
                ),
                "{outcome:?}"
            );
            stale.assert_async().await;
            fetch.assert_async().await;
            fresh.assert_async().await;
            let data = opened(&body, &file.key);
            assert_eq!(data["futureKey"], 1);
            assert_eq!(data["face"]["faces"].as_array().unwrap().len(), 1);
            assert_eq!(data["cliEnhance"]["ocr"]["captioned"], false);
            // The local store has what the marker was written on top of.
            assert_eq!(
                store
                    .db()
                    .get_faces_for_file_ids(&[45], FACE_ML_VERSION)
                    .unwrap()
                    .len(),
                1
            );
        }
    }
}
