use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ente_assets::download::{CancellationToken, Error as DownloadError};
use ente_assets::{Asset, AssetDownloadProgress, AssetFile, AssetStore};
use ente_ml::ModelPaths;
use ente_ml::assets::{self as ml_assets, ModelFormat};
use ente_ml::indexing;
use flate2::read::GzDecoder;
use tar::Archive;

use crate::library_validation;

/// Pinned ONNX Runtime release version. Keep in sync with `desktop/scripts/ort.js`.
pub const ORT_VERSION: &str = "1.31.0-r1";

const ORT_RELEASE_URL_PREFIX: &str =
    "https://github.com/ente/ort-packaging/releases/download/ort-1.31.0-r1";
const ORT_ASSET_NAMESPACE: &str = "onnx-runtime";
const EXTRACT_STAMP_FILE: &str = ".extracted-sha256";
const EXTRACT_BUFFER_SIZE: usize = 256 * 1024;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static INDEXING_RUNTIME_ACTIVE: AtomicBool = AtomicBool::new(false);
static CLIP_TEXT_RUNTIME_ACTIVE: AtomicBool = AtomicBool::new(false);

struct RuntimeLease {
    flag: &'static AtomicBool,
}

impl RuntimeLease {
    fn acquire(flag: &'static AtomicBool) -> Result<Self> {
        flag.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map(|_| Self { flag })
            .map_err(|_| Error::RuntimeBusy)
    }
}

impl Drop for RuntimeLease {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveFormat {
    TarGz,
    Zip,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrtArchive {
    pub os: &'static str,
    pub arch: &'static str,
    pub target_key: &'static str,
    pub archive_name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub library_name: &'static str,
    pub format: ArchiveFormat,
}

/// Pinned ONNX Runtime archives per supported target.
///
/// Keep version, archive names, SHA-256 digests and library names in sync with
/// `desktop/scripts/ort.js` and `desktop/src/main/services/ml-native.ts`.
pub const ORT_ARCHIVES: &[OrtArchive] = &[
    OrtArchive {
        os: "macos",
        arch: "aarch64",
        target_key: "darwin-arm64",
        archive_name: "onnxruntime-coreml-macos-arm64-1.31.0-r1.tar.gz",
        size: 8_469_740,
        sha256: "287567756b9aa6aae1a8a0cb85f5deaf5bd30e9a14a33a8dd0def569e773542f",
        library_name: "libonnxruntime.1.31.0.dylib",
        format: ArchiveFormat::TarGz,
    },
    OrtArchive {
        os: "macos",
        arch: "x86_64",
        target_key: "darwin-x64",
        archive_name: "onnxruntime-coreml-macos-x64-1.31.0-r1.tar.gz",
        size: 9_813_312,
        sha256: "26f8d498f103795b2a7eaf865827670cae7420f77ba138575b5aa291224a80ee",
        library_name: "libonnxruntime.1.31.0.dylib",
        format: ArchiveFormat::TarGz,
    },
    OrtArchive {
        os: "linux",
        arch: "aarch64",
        target_key: "linux-arm64",
        archive_name: "onnxruntime-webgpu-linux-arm64-1.31.0-r1.tar.gz",
        size: 15_104_115,
        sha256: "98d35a7f3240ffe96af478bf0e0d05c7febeed53cf968d13ca5b0dc15eb15aaa",
        library_name: "libonnxruntime.so.1.31.0",
        format: ArchiveFormat::TarGz,
    },
    OrtArchive {
        os: "linux",
        arch: "x86_64",
        target_key: "linux-x64",
        archive_name: "onnxruntime-webgpu-linux-x64-1.31.0-r1.tar.gz",
        size: 14_456_646,
        sha256: "7d634d98b5eaaca72ee27c306c82f1dd9f32b3139ae6bb8ddfeaec429afc21fd",
        library_name: "libonnxruntime.so.1.31.0",
        format: ArchiveFormat::TarGz,
    },
    OrtArchive {
        os: "windows",
        arch: "aarch64",
        target_key: "win32-arm64",
        archive_name: "onnxruntime-webgpu-windows-arm64-1.31.0-r1.zip",
        size: 20_841_785,
        sha256: "024870ea204767cf712ea76a03af7d65e25b3fa3cf94b8c5714ae1d726ed34d3",
        library_name: "onnxruntime.dll",
        format: ArchiveFormat::Zip,
    },
    OrtArchive {
        os: "windows",
        arch: "x86_64",
        target_key: "win32-x64",
        archive_name: "onnxruntime-webgpu-windows-x64-1.31.0-r1.zip",
        size: 20_116_433,
        sha256: "f582247d2bc903d57288bfc35b592187520bb9fa223b74953654003049c78d00",
        library_name: "onnxruntime.dll",
        format: ArchiveFormat::Zip,
    },
];

impl OrtArchive {
    pub fn for_target(os: &'static str, arch: &'static str) -> Result<&'static Self> {
        ORT_ARCHIVES
            .iter()
            .find(|archive| archive.os == os && archive.arch == arch)
            .ok_or(Error::UnsupportedPlatform { os, arch })
    }

    pub fn url(&self) -> String {
        format!("{ORT_RELEASE_URL_PREFIX}/{}", self.archive_name)
    }

    pub fn asset(&self) -> Result<Asset> {
        let key = vec![
            ORT_ASSET_NAMESPACE.to_string(),
            ORT_VERSION.to_string(),
            self.target_key.to_string(),
        ];
        // The macOS and Linux ONNX Runtime tarballs include versioned library
        // symlinks (`libonnxruntime.dylib -> libonnxruntime.1.dylib`), which
        // `Asset::tar_gz` rejects. Download them as a verified file and extract
        // their regular files into the asset directory, matching `ente-ml`'s
        // test loader. The Windows zip archives contain only regular files.
        match self.format {
            ArchiveFormat::TarGz => Asset::file(
                key,
                AssetFile {
                    name: self.archive_name.to_string(),
                    url: self.url(),
                    size: self.size,
                    sha256: self.sha256.to_string(),
                },
            ),
            ArchiveFormat::Zip => Asset::zip(key, self.url(), self.size, self.sha256.to_string()),
        }
        .map_err(Error::Download)
    }

    pub fn library_path(&self, store: &AssetStore) -> Result<PathBuf> {
        Ok(store.asset_dir(&self.asset()?).join(self.library_name))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("static musl builds cannot dynamically load ONNX Runtime")]
    StaticBuild,
    #[error("macOS library validation stops this build from loading ONNX Runtime")]
    LibraryValidation,
    #[error("unsupported platform for ONNX Runtime: {os}-{arch}")]
    UnsupportedPlatform {
        os: &'static str,
        arch: &'static str,
    },
    #[error("required machine learning assets have not been downloaded")]
    AssetsMissing,
    #[error("another machine learning runtime is already active")]
    RuntimeBusy,
    #[error(transparent)]
    Download(#[from] DownloadError),
    #[error("failed to load ONNX Runtime: {0}")]
    LoadRuntime(String),
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selection {
    pub faces: bool,
    pub clip: bool,
    pub pets: bool,
}

impl Selection {
    pub const fn indexing(pets: bool) -> Self {
        Self {
            faces: true,
            clip: true,
            pets,
        }
    }

    pub const fn is_empty(self) -> bool {
        !self.faces && !self.clip && !self.pets
    }
}

pub struct Runtime {
    model_paths: ModelPaths,
    selection: Selection,
    gpu: bool,
    ort_library_path: PathBuf,
    _lease: RuntimeLease,
}

impl Runtime {
    pub fn model_paths(&self) -> &ModelPaths {
        &self.model_paths
    }

    pub fn selection(&self) -> Selection {
        self.selection
    }

    pub fn gpu_enabled(&self) -> bool {
        self.gpu
    }

    pub fn ort_library_path(&self) -> &Path {
        &self.ort_library_path
    }

    pub fn release(self) {
        drop(self);
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        indexing::release_ml_runtime();
    }
}

pub struct ClipTextRuntime {
    model_path: PathBuf,
    vocab_path: PathBuf,
    ort_library_path: PathBuf,
    _lease: RuntimeLease,
}

impl ClipTextRuntime {
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn vocab_path(&self) -> &Path {
        &self.vocab_path
    }

    pub fn ort_library_path(&self) -> &Path {
        &self.ort_library_path
    }

    pub fn release(self) {
        drop(self);
    }
}

impl Drop for ClipTextRuntime {
    fn drop(&mut self) {
        indexing::release_clip_text_model();
    }
}

pub const fn is_static_build() -> bool {
    cfg!(all(target_env = "musl", target_feature = "crt-static"))
}

/// Checks that this build can load ONNX Runtime, without needing the library.
pub fn ensure_dynamic_loading_supported() -> Result<()> {
    if is_static_build() {
        return Err(Error::StaticBuild);
    }
    if library_validation::is_enforced() {
        return Err(Error::LibraryValidation);
    }
    Ok(())
}

pub fn current_ort_archive() -> Result<&'static OrtArchive> {
    OrtArchive::for_target(std::env::consts::OS, std::env::consts::ARCH)
}

pub fn is_indexing_downloaded(assets_root: &Path, selection: Selection) -> Result<bool> {
    ensure_dynamic_loading_supported()?;
    let spec = current_ort_archive()?;
    let store = AssetStore::new(assets_root);
    let ort_asset = spec.asset()?;
    if !is_ort_downloaded(&store, spec, &ort_asset) {
        return Ok(false);
    }
    let models = ml_assets::indexing_assets(
        selection.faces,
        selection.clip,
        selection.pets,
        ModelFormat::Onnx,
    );
    Ok(models.iter().all(|asset| store.is_downloaded(asset)))
}

pub fn is_clip_text_downloaded(assets_root: &Path) -> Result<bool> {
    ensure_dynamic_loading_supported()?;
    let spec = current_ort_archive()?;
    let store = AssetStore::new(assets_root);
    let ort_asset = spec.asset()?;
    Ok(is_ort_downloaded(&store, spec, &ort_asset)
        && store.is_downloaded(&ml_assets::clip_text_asset()))
}

pub async fn prepare(
    assets_root: &Path,
    selection: Selection,
    gpu: bool,
    on_progress: impl FnMut(AssetDownloadProgress) + Send,
) -> Result<Runtime> {
    prepare_cancellable(
        assets_root,
        selection,
        gpu,
        CancellationToken::default(),
        on_progress,
    )
    .await
}

pub async fn prepare_cancellable(
    assets_root: &Path,
    selection: Selection,
    gpu: bool,
    cancellation: CancellationToken,
    on_progress: impl FnMut(AssetDownloadProgress) + Send,
) -> Result<Runtime> {
    ensure_dynamic_loading_supported()?;
    let lease = RuntimeLease::acquire(&INDEXING_RUNTIME_ACTIVE)?;
    let spec = current_ort_archive()?;
    let store = AssetStore::new(assets_root);
    let ort_asset = spec.asset()?;
    repair_incomplete_zip_ort(&store, spec, &ort_asset);

    let mut assets = vec![ort_asset];
    assets.extend(ml_assets::indexing_assets(
        selection.faces,
        selection.clip,
        selection.pets,
        ModelFormat::Onnx,
    ));
    store
        .download(&assets, on_progress, cancellation.clone())
        .await?;
    check_cancelled(&cancellation)?;

    let ort_library_path = ensure_ort_library(&store, spec, &cancellation).await?;
    check_cancelled(&cancellation)?;
    load_ort(&ort_library_path)?;
    indexing::release_ml_runtime();
    configure_execution(gpu);
    let model_paths = ml_assets::indexing_model_paths(
        &store,
        selection.faces,
        selection.clip,
        selection.pets,
        ModelFormat::Onnx,
    );
    indexing::init_ml_runtime(model_paths.clone());

    Ok(Runtime {
        model_paths,
        selection,
        gpu,
        ort_library_path,
        _lease: lease,
    })
}

/// Prepares ONNX Runtime and the CLIP text model.
///
/// CLIP text always executes on CPU in `ente-ml`, so this never alters the
/// process-global GPU execution flags owned by [`Runtime`].
pub async fn prepare_clip_text(
    assets_root: &Path,
    on_progress: impl FnMut(AssetDownloadProgress) + Send,
) -> Result<ClipTextRuntime> {
    prepare_clip_text_cancellable(assets_root, CancellationToken::default(), on_progress).await
}

pub async fn prepare_clip_text_cancellable(
    assets_root: &Path,
    cancellation: CancellationToken,
    on_progress: impl FnMut(AssetDownloadProgress) + Send,
) -> Result<ClipTextRuntime> {
    ensure_dynamic_loading_supported()?;
    let lease = RuntimeLease::acquire(&CLIP_TEXT_RUNTIME_ACTIVE)?;
    let spec = current_ort_archive()?;
    let store = AssetStore::new(assets_root);
    let ort_asset = spec.asset()?;
    repair_incomplete_zip_ort(&store, spec, &ort_asset);

    let assets = [ort_asset, ml_assets::clip_text_asset()];
    store
        .download(&assets, on_progress, cancellation.clone())
        .await?;
    check_cancelled(&cancellation)?;

    init_clip_text_runtime(&store, spec, &cancellation, lease).await
}

pub async fn prepare_clip_text_offline(assets_root: &Path) -> Result<ClipTextRuntime> {
    ensure_dynamic_loading_supported()?;
    let lease = RuntimeLease::acquire(&CLIP_TEXT_RUNTIME_ACTIVE)?;
    let spec = current_ort_archive()?;
    let store = AssetStore::new(assets_root);
    let ort_asset = spec.asset()?;
    if !is_ort_downloaded(&store, spec, &ort_asset)
        || !store.is_downloaded(&ml_assets::clip_text_asset())
    {
        return Err(Error::AssetsMissing);
    }

    init_clip_text_runtime(&store, spec, &CancellationToken::default(), lease).await
}

async fn init_clip_text_runtime(
    store: &AssetStore,
    spec: &'static OrtArchive,
    cancellation: &CancellationToken,
    lease: RuntimeLease,
) -> Result<ClipTextRuntime> {
    let ort_library_path = ensure_ort_library(store, spec, cancellation).await?;
    check_cancelled(cancellation)?;
    load_ort(&ort_library_path)?;
    indexing::release_clip_text_model();
    let paths = ml_assets::clip_text_paths(store);
    Ok(ClipTextRuntime {
        model_path: paths.model,
        vocab_path: paths.vocab,
        ort_library_path,
        _lease: lease,
    })
}

fn check_cancelled(cancellation: &CancellationToken) -> Result<()> {
    if cancellation.is_cancelled() {
        return Err(Error::Download(DownloadError::Cancelled));
    }
    Ok(())
}

fn configure_execution(gpu: bool) {
    indexing::set_ml_execution_config(gpu);
    indexing::set_coreml_enabled(gpu);
}

fn load_ort(library_path: &Path) -> Result<()> {
    let _ = ort::init_from(library_path).map_err(|error| {
        Error::LoadRuntime(format!(
            "cannot load library {}: {error}",
            library_path.display()
        ))
    })?;
    Ok(())
}

fn is_ort_downloaded(store: &AssetStore, spec: &OrtArchive, ort_asset: &Asset) -> bool {
    if !store.is_downloaded(ort_asset) {
        return false;
    }
    match spec.format {
        ArchiveFormat::TarGz => true,
        ArchiveFormat::Zip => is_regular_file(&store.asset_dir(ort_asset).join(spec.library_name)),
    }
}

fn repair_incomplete_zip_ort(store: &AssetStore, spec: &OrtArchive, ort_asset: &Asset) {
    if spec.format == ArchiveFormat::Zip
        && store.is_downloaded(ort_asset)
        && !is_regular_file(&store.asset_dir(ort_asset).join(spec.library_name))
        && let Err(error) = store.remove(ort_asset)
    {
        log::warn!(
            "could not remove incomplete ONNX Runtime directory {}: {error}",
            store.asset_dir(ort_asset).display()
        );
    }
}

async fn ensure_ort_library(
    store: &AssetStore,
    spec: &'static OrtArchive,
    cancellation: &CancellationToken,
) -> Result<PathBuf> {
    check_cancelled(cancellation)?;
    let ort_asset = spec.asset()?;
    let asset_dir = store.asset_dir(&ort_asset);
    let library_path = asset_dir.join(spec.library_name);
    match spec.format {
        ArchiveFormat::Zip => {
            if !is_regular_file(&library_path) {
                return Err(Error::LoadRuntime(format!(
                    "extracted ONNX Runtime archive is missing {}",
                    spec.library_name
                )));
            }
            Ok(library_path)
        }
        ArchiveFormat::TarGz => {
            if has_valid_extract_stamp(&asset_dir, spec.sha256) && is_regular_file(&library_path) {
                return Ok(library_path);
            }
            let archive_path = store
                .file_path(&ort_asset, spec.archive_name)
                .ok_or_else(|| {
                    Error::LoadRuntime(format!("missing archive path for {}", spec.archive_name))
                })?;
            let token = cancellation.clone();
            tokio::task::spawn_blocking(move || {
                extract_ort_tar_gz(
                    &archive_path,
                    &asset_dir,
                    spec.sha256,
                    spec.archive_name,
                    spec.library_name,
                    &token,
                )
            })
            .await
            .map_err(|error| Error::LoadRuntime(format!("extract task failed: {error}")))?
        }
    }
}

fn has_valid_extract_stamp(asset_dir: &Path, expected_sha256: &str) -> bool {
    fs::read_to_string(asset_dir.join(EXTRACT_STAMP_FILE))
        .is_ok_and(|stamp| stamp.trim().eq_ignore_ascii_case(expected_sha256))
}

fn extract_ort_tar_gz(
    archive_path: &Path,
    target_dir: &Path,
    expected_sha256: &str,
    archive_name: &str,
    library_name: &str,
    cancellation: &CancellationToken,
) -> Result<PathBuf> {
    check_cancelled(cancellation)?;
    let file = File::open(archive_path).map_err(|error| map_extract_io("open archive", error))?;
    let mut archive = Archive::new(GzDecoder::new(file));
    let mut buffer = vec![0u8; EXTRACT_BUFFER_SIZE];

    let entries = archive
        .entries()
        .map_err(|error| map_extract_io("read archive entries", error))?;
    for entry in entries {
        check_cancelled(cancellation)?;
        let mut entry = entry.map_err(|error| map_extract_io("read archive entry", error))?;
        let entry_type = entry.header().entry_type();
        if entry_type.is_dir() || entry_type.is_symlink() {
            continue;
        }
        if !entry_type.is_file() {
            return Err(Error::LoadRuntime(
                "ONNX Runtime archive contains an unsupported entry type".to_string(),
            ));
        }

        let raw_path = entry
            .path()
            .map_err(|error| map_extract_io("read archive entry path", error))?
            .into_owned();
        let relative = clean_tar_path(&raw_path, archive_name)?;
        let destination = target_dir.join(&relative);
        #[cfg(unix)]
        let executable = entry
            .header()
            .mode()
            .ok()
            .is_some_and(|mode| mode & 0o111 != 0);

        write_file_atomically(
            &destination,
            &mut entry,
            &mut buffer,
            cancellation,
            #[cfg(unix)]
            executable,
        )?;
    }

    check_cancelled(cancellation)?;
    let library_path = target_dir.join(library_name);
    if !is_regular_file(&library_path) {
        return Err(Error::LoadRuntime(format!(
            "ONNX Runtime archive did not contain {library_name}"
        )));
    }

    let mut stamp = expected_sha256.as_bytes();
    write_file_atomically(
        &target_dir.join(EXTRACT_STAMP_FILE),
        &mut stamp,
        &mut buffer,
        cancellation,
        #[cfg(unix)]
        false,
    )?;
    Ok(library_path)
}

fn clean_tar_path(raw: &Path, archive_name: &str) -> Result<PathBuf> {
    let mut clean = PathBuf::new();
    for component in raw.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => {
                let text = part.to_str().ok_or_else(|| {
                    Error::LoadRuntime("ONNX Runtime archive has a non-UTF-8 path".to_string())
                })?;
                if text.contains(['\\', '\0']) {
                    return Err(Error::LoadRuntime(
                        "ONNX Runtime archive contains an unsafe path".to_string(),
                    ));
                }
                clean.push(part);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::LoadRuntime(
                    "ONNX Runtime archive contains an unsafe path".to_string(),
                ));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(Error::LoadRuntime(
            "ONNX Runtime archive contains an empty file path".to_string(),
        ));
    }
    if clean == Path::new(archive_name) || clean == Path::new(EXTRACT_STAMP_FILE) {
        return Err(Error::LoadRuntime(format!(
            "ONNX Runtime archive entry collides with {}",
            clean.display()
        )));
    }
    Ok(clean)
}

fn write_file_atomically(
    destination: &Path,
    source: &mut impl Read,
    buffer: &mut [u8],
    cancellation: &CancellationToken,
    #[cfg(unix)] executable: bool,
) -> Result<()> {
    let parent = destination
        .parent()
        .ok_or_else(|| Error::LoadRuntime(format!("invalid target {}", destination.display())))?;
    fs::create_dir_all(parent).map_err(|error| map_extract_io("create directory", error))?;
    let temp = temp_path(destination);
    let result = (|| -> Result<()> {
        let mut output =
            File::create(&temp).map_err(|error| map_extract_io("create temp file", error))?;
        loop {
            check_cancelled(cancellation)?;
            let count = source
                .read(buffer)
                .map_err(|error| map_extract_io("read archive entry", error))?;
            if count == 0 {
                break;
            }
            output
                .write_all(&buffer[..count])
                .map_err(|error| map_extract_io("extract file", error))?;
        }
        output
            .flush()
            .map_err(|error| map_extract_io("flush extracted file", error))?;
        #[cfg(unix)]
        if executable {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&temp, fs::Permissions::from_mode(0o755))
                .map_err(|error| map_extract_io("set extracted file permissions", error))?;
        }
        check_cancelled(cancellation)?;
        fs::rename(&temp, destination).map_err(|error| map_extract_io("publish file", error))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn temp_path(destination: &Path) -> PathBuf {
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = destination
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("file");
    destination.with_file_name(format!(".{name}.{pid}.{seq}.tmp"))
}

fn map_extract_io(context: &str, error: io::Error) -> Error {
    if error.kind() == io::ErrorKind::StorageFull {
        Error::Download(DownloadError::StorageFull)
    } else {
        Error::LoadRuntime(format!("{context}: {error}"))
    }
}

fn is_regular_file(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|metadata| metadata.file_type().is_file())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::io::Cursor;

    use flate2::Compression;
    use flate2::write::GzEncoder;
    use sha2::{Digest, Sha256};
    use tar::{Builder, EntryType, Header};
    use tempfile::TempDir;

    use super::*;

    static RUNTIME_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[test]
    fn catalog_covers_all_six_targets_with_valid_metadata() {
        assert_eq!(ORT_ARCHIVES.len(), 6);
        let mut keys = HashSet::new();
        let mut pairs = HashSet::new();
        for archive in ORT_ARCHIVES {
            assert!(keys.insert(archive.target_key));
            assert!(pairs.insert((archive.os, archive.arch)));
            assert!(archive.size > 0);
            assert_eq!(archive.sha256.len(), 64);
            assert!(
                archive
                    .sha256
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
            );
            let url = archive.url();
            assert!(url.ends_with(archive.archive_name) && url.contains(ORT_VERSION));
            let expected_fmt = if archive.os == "windows" {
                ArchiveFormat::Zip
            } else {
                ArchiveFormat::TarGz
            };
            assert_eq!(archive.format, expected_fmt);
            assert!(archive.asset().is_ok());
        }
    }

    #[test]
    fn target_lookup_and_library_paths_resolve_for_each_platform() {
        let root = TempDir::new().unwrap();
        let store = AssetStore::new(root.path());
        for (os, arch, key, lib) in [
            (
                "macos",
                "aarch64",
                "darwin-arm64",
                "libonnxruntime.1.31.0.dylib",
            ),
            (
                "macos",
                "x86_64",
                "darwin-x64",
                "libonnxruntime.1.31.0.dylib",
            ),
            (
                "linux",
                "aarch64",
                "linux-arm64",
                "libonnxruntime.so.1.31.0",
            ),
            ("linux", "x86_64", "linux-x64", "libonnxruntime.so.1.31.0"),
            ("windows", "aarch64", "win32-arm64", "onnxruntime.dll"),
            ("windows", "x86_64", "win32-x64", "onnxruntime.dll"),
        ] {
            let archive = OrtArchive::for_target(os, arch).unwrap();
            assert_eq!((archive.target_key, archive.library_name), (key, lib));
            assert_eq!(
                archive.library_path(&store).unwrap(),
                root.path()
                    .join("onnx-runtime")
                    .join(ORT_VERSION)
                    .join(key)
                    .join(lib)
            );
        }
        assert!(matches!(
            OrtArchive::for_target("freebsd", "x86_64"),
            Err(Error::UnsupportedPlatform {
                os: "freebsd",
                arch: "x86_64"
            })
        ));
    }

    #[test]
    fn selection_helpers_reflect_flags() {
        assert_eq!(
            Selection::indexing(false),
            Selection {
                faces: true,
                clip: true,
                pets: false
            }
        );
        assert_eq!(
            Selection::indexing(true),
            Selection {
                faces: true,
                clip: true,
                pets: true
            }
        );
        assert!(!Selection::indexing(false).is_empty());
        assert!(
            Selection {
                faces: false,
                clip: false,
                pets: false
            }
            .is_empty()
        );
    }

    #[test]
    fn extract_ort_tar_gz_extracts_regular_files_and_skips_symlinks() {
        let root = TempDir::new().unwrap();
        let archive_name = "ort.tar.gz";
        let library_name = "libonnxruntime.so.1.31.0";
        let archive_bytes = build_tar_gz(
            &[
                ("./libonnxruntime.so.1.31.0", b"ort-core", 0o755),
                ("./libonnxruntime_providers_webgpu.so", b"ort-webgpu", 0o755),
                ("./ONNXRUNTIME-LICENSE", b"MIT", 0o644),
            ],
            &[
                ("./libonnxruntime.so.1", "libonnxruntime.so.1.31.0"),
                ("./libonnxruntime.so", "libonnxruntime.so.1"),
            ],
        );
        let digest = sha256_hex(&archive_bytes);
        let archive_path = root.path().join(archive_name);
        fs::write(&archive_path, &archive_bytes).unwrap();

        let extracted = extract_ort_tar_gz(
            &archive_path,
            root.path(),
            &digest,
            archive_name,
            library_name,
            &CancellationToken::default(),
        )
        .unwrap();
        assert_eq!(extracted, root.path().join(library_name));
        assert_eq!(fs::read(&extracted).unwrap(), b"ort-core");
        assert_eq!(
            fs::read(root.path().join("libonnxruntime_providers_webgpu.so")).unwrap(),
            b"ort-webgpu"
        );
        assert_eq!(
            fs::read(root.path().join("ONNXRUNTIME-LICENSE")).unwrap(),
            b"MIT"
        );
        assert!(!root.path().join("libonnxruntime.so.1").exists());
        assert!(!root.path().join("libonnxruntime.so").exists());
        assert!(has_valid_extract_stamp(root.path(), &digest));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_ne!(
                fs::metadata(&extracted).unwrap().permissions().mode() & 0o111,
                0
            );
        }
    }

    #[tokio::test]
    async fn ensure_ort_library_reuses_valid_stamp_and_reextracts_when_stale() {
        let root = TempDir::new().unwrap();
        let store = AssetStore::new(root.path());
        let spec = OrtArchive::for_target("linux", "x86_64").unwrap();
        let asset = spec.asset().unwrap();
        let dir = store.asset_dir(&asset);
        fs::create_dir_all(&dir).unwrap();
        let archive_bytes = build_tar_gz(&[(spec.library_name, b"fresh", 0o755)], &[]);
        fs::write(dir.join(spec.archive_name), &archive_bytes).unwrap();

        let token = CancellationToken::default();
        let lib_path = ensure_ort_library(&store, spec, &token).await.unwrap();
        assert_eq!(fs::read(&lib_path).unwrap(), b"fresh");
        assert!(has_valid_extract_stamp(&dir, spec.sha256));

        // With a matching stamp and existing library, archive is not re-read.
        fs::write(&lib_path, b"cached").unwrap();
        let lib_path = ensure_ort_library(&store, spec, &token).await.unwrap();
        assert_eq!(fs::read(&lib_path).unwrap(), b"cached");

        // Deleting the stamp forces re-extraction from the archive.
        fs::remove_file(dir.join(EXTRACT_STAMP_FILE)).unwrap();
        let lib_path = ensure_ort_library(&store, spec, &token).await.unwrap();
        assert_eq!(fs::read(&lib_path).unwrap(), b"fresh");
    }

    #[test]
    fn extract_honors_cancellation_before_and_during_copy() {
        let root = TempDir::new().unwrap();
        let archive_name = "ort.tar.gz";
        let archive_bytes = build_tar_gz(&[("./libonnxruntime.so.1.31.0", b"ort", 0o755)], &[]);
        let archive_path = root.path().join(archive_name);
        fs::write(&archive_path, &archive_bytes).unwrap();

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            extract_ort_tar_gz(
                &archive_path,
                root.path(),
                &sha256_hex(&archive_bytes),
                archive_name,
                "libonnxruntime.so.1.31.0",
                &cancelled,
            ),
            Err(Error::Download(DownloadError::Cancelled))
        ));
        assert!(!root.path().join("libonnxruntime.so.1.31.0").exists());
        assert!(!root.path().join(EXTRACT_STAMP_FILE).exists());

        struct CancellingReader {
            data: Vec<u8>,
            offset: usize,
            token: CancellationToken,
        }
        impl Read for CancellingReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.offset >= self.data.len() {
                    return Ok(0);
                }
                let take = 4.min(buf.len()).min(self.data.len() - self.offset);
                buf[..take].copy_from_slice(&self.data[self.offset..self.offset + take]);
                self.offset += take;
                self.token.cancel();
                Ok(take)
            }
        }

        let token = CancellationToken::new();
        let mut reader = CancellingReader {
            data: vec![1u8; 16],
            offset: 0,
            token: token.clone(),
        };
        let dest = root.path().join("partial.so");
        let mut buffer = vec![0u8; 8];
        assert!(matches!(
            write_file_atomically(
                &dest,
                &mut reader,
                &mut buffer,
                &token,
                #[cfg(unix)]
                false,
            ),
            Err(Error::Download(DownloadError::Cancelled))
        ));
        assert!(!dest.exists());
        assert!(
            fs::read_dir(root.path())
                .unwrap()
                .filter_map(std::result::Result::ok)
                .all(|entry| !entry.file_name().to_string_lossy().ends_with(".tmp"))
        );
    }

    #[tokio::test]
    async fn runtime_leases_prevent_overlapping_handles_and_release_cleanly() {
        let _guard = RUNTIME_TEST_LOCK.lock().await;
        if is_static_build() || current_ort_archive().is_err() {
            return;
        }
        let root = TempDir::new().unwrap();
        let indexing_lease = RuntimeLease::acquire(&INDEXING_RUNTIME_ACTIVE).unwrap();
        assert!(matches!(
            prepare(root.path(), Selection::indexing(false), true, |_| {}).await,
            Err(Error::RuntimeBusy)
        ));

        // CLIP text lease is independent of indexing and does not mutate GPU flags.
        let clip_lease = RuntimeLease::acquire(&CLIP_TEXT_RUNTIME_ACTIVE).unwrap();
        assert!(matches!(
            prepare_clip_text_offline(root.path()).await,
            Err(Error::RuntimeBusy)
        ));
        drop(clip_lease);
        assert!(matches!(
            prepare_clip_text_offline(root.path()).await,
            Err(Error::AssetsMissing)
        ));

        drop(indexing_lease);
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert!(matches!(
            prepare_cancellable(
                root.path(),
                Selection::indexing(false),
                false,
                cancelled,
                |_| {}
            )
            .await,
            Err(Error::Download(DownloadError::Cancelled))
        ));
        assert!(RuntimeLease::acquire(&INDEXING_RUNTIME_ACTIVE).is_ok());
    }

    #[test]
    fn extract_ort_tar_gz_rejects_unsafe_paths_hard_links_and_missing_library() {
        let root = TempDir::new().unwrap();
        let archive_name = "ort.tar.gz";
        let archive_path = root.path().join(archive_name);

        for archive_bytes in [
            build_tar_gz(&[("./README.txt", b"hi", 0o644)], &[]),
            build_tar_gz(&[(archive_name, b"overwrite", 0o644)], &[]),
            build_tar_gz_with_hardlink(),
        ] {
            fs::write(&archive_path, &archive_bytes).unwrap();
            assert!(matches!(
                extract_ort_tar_gz(
                    &archive_path,
                    root.path(),
                    &sha256_hex(&archive_bytes),
                    archive_name,
                    "libonnxruntime.1.31.0.dylib",
                    &CancellationToken::default(),
                ),
                Err(Error::LoadRuntime(_))
            ));
        }

        for bad in [
            "../outside.so",
            "/etc/passwd",
            ".",
            EXTRACT_STAMP_FILE,
            "a\\b.so",
        ] {
            assert!(matches!(
                clean_tar_path(Path::new(bad), archive_name),
                Err(Error::LoadRuntime(_))
            ));
        }
    }

    #[tokio::test]
    async fn offline_checks_and_prepare_detect_missing_and_present_assets() {
        let _guard = RUNTIME_TEST_LOCK.lock().await;
        if is_static_build() || current_ort_archive().is_err() {
            return;
        }
        let root = TempDir::new().unwrap();
        assert!(!is_clip_text_downloaded(root.path()).unwrap());
        assert!(!is_indexing_downloaded(root.path(), Selection::indexing(false)).unwrap());
        assert!(matches!(
            prepare_clip_text_offline(root.path()).await,
            Err(Error::AssetsMissing)
        ));

        let store = AssetStore::new(root.path());
        let spec = current_ort_archive().unwrap();
        let ort_asset = spec.asset().unwrap();
        fs::create_dir_all(store.asset_dir(&ort_asset)).unwrap();
        let ort_marker = match spec.format {
            ArchiveFormat::TarGz => store.file_path(&ort_asset, spec.archive_name).unwrap(),
            ArchiveFormat::Zip => store.asset_dir(&ort_asset).join(spec.library_name),
        };
        fs::write(ort_marker, b"fake").unwrap();
        assert!(!is_clip_text_downloaded(root.path()).unwrap());

        let clip_paths = ml_assets::clip_text_paths(&store);
        fs::create_dir_all(clip_paths.model.parent().unwrap()).unwrap();
        fs::write(&clip_paths.model, b"fake-model").unwrap();
        fs::write(&clip_paths.vocab, b"fake-vocab").unwrap();
        assert!(is_clip_text_downloaded(root.path()).unwrap());

        let indexing_paths =
            ml_assets::indexing_model_paths(&store, true, true, false, ModelFormat::Onnx);
        for path in [
            &indexing_paths.face_detection,
            &indexing_paths.face_embedding,
            &indexing_paths.clip_image,
        ] {
            let path = Path::new(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"fake-model").unwrap();
        }
        assert!(is_indexing_downloaded(root.path(), Selection::indexing(false)).unwrap());
        assert!(!is_indexing_downloaded(root.path(), Selection::indexing(true)).unwrap());
    }

    #[test]
    fn incomplete_zip_ort_directory_is_detected_and_repaired() {
        let root = TempDir::new().unwrap();
        let store = AssetStore::new(root.path());
        let spec = OrtArchive::for_target("windows", "x86_64").unwrap();
        let asset = spec.asset().unwrap();
        let dir = store.asset_dir(&asset);
        fs::create_dir_all(&dir).unwrap();

        assert!(store.is_downloaded(&asset));
        assert!(!is_ort_downloaded(&store, spec, &asset));
        repair_incomplete_zip_ort(&store, spec, &asset);
        assert!(!dir.exists());

        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(spec.library_name), b"dll").unwrap();
        assert!(is_ort_downloaded(&store, spec, &asset));
    }

    #[test]
    fn error_variants_classify_storage_full_as_download() {
        assert!(matches!(
            map_extract_io("extract", io::Error::from(io::ErrorKind::StorageFull)),
            Error::Download(DownloadError::StorageFull)
        ));
        assert!(matches!(
            map_extract_io("extract", io::Error::other("boom")),
            Error::LoadRuntime(_)
        ));
    }

    fn build_tar_gz(files: &[(&str, &[u8], u32)], symlinks: &[(&str, &str)]) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let encoder = GzEncoder::new(&mut bytes, Compression::default());
            let mut archive = Builder::new(encoder);
            for (name, contents, mode) in files {
                let mut header = Header::new_gnu();
                header.set_size(contents.len() as u64);
                header.set_mode(*mode);
                header.set_cksum();
                archive
                    .append_data(&mut header, *name, Cursor::new(*contents))
                    .unwrap();
            }
            for (name, target) in symlinks {
                let mut header = Header::new_gnu();
                header.set_entry_type(EntryType::Symlink);
                header.set_size(0);
                header.set_mode(0o777);
                header.set_link_name(*target).unwrap();
                header.set_cksum();
                archive
                    .append_data(&mut header, *name, Cursor::new(Vec::<u8>::new()))
                    .unwrap();
            }
            archive.into_inner().unwrap().finish().unwrap();
        }
        bytes
    }

    fn build_tar_gz_with_hardlink() -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let encoder = GzEncoder::new(&mut bytes, Compression::default());
            let mut archive = Builder::new(encoder);
            let mut header = Header::new_gnu();
            header.set_entry_type(EntryType::Link);
            header.set_size(0);
            header.set_mode(0o644);
            header.set_link_name("libonnxruntime.so.1.31.0").unwrap();
            header.set_cksum();
            archive
                .append_data(&mut header, "hardlink", Cursor::new(Vec::<u8>::new()))
                .unwrap();
            archive.into_inner().unwrap().finish().unwrap();
        }
        bytes
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}
