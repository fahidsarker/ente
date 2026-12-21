use std::fs;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use flate2::read::GzDecoder;
use tar::Archive;
use zip::ZipArchive;
use zip::result::ZipError;

use crate::download::{CancellationToken, Error};

pub(crate) fn extract_tar_gz(
    archive_path: &Path,
    staging_dir: &Path,
    cancellation: &CancellationToken,
) -> Result<PathBuf, Error> {
    prepare_staging_dir(staging_dir)?;

    let tar_gz = File::open(archive_path)?;
    let mut archive = Archive::new(GzDecoder::new(tar_gz));
    let mut buffer = vec![0; 1024 * 1024];
    for entry in archive.entries()? {
        if cancellation.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let mut entry = entry?;
        let entry_type = entry.header().entry_type();
        if !entry_type.is_file() && !entry_type.is_dir() {
            return Err(Error::Validation(
                "tar archive contains a link or special file".to_string(),
            ));
        }
        let path = entry.path()?.into_owned();
        if path.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        }) {
            return Err(Error::Validation(
                "tar archive contains an unsafe path".to_string(),
            ));
        }
        let destination = staging_dir.join(path);
        if entry_type.is_dir() {
            fs::create_dir_all(destination)?;
            continue;
        }
        copy_entry(&mut entry, &destination, &mut buffer, cancellation)?;
    }

    extracted_root(staging_dir, "tar")
}

pub(crate) fn extract_zip(
    archive_path: &Path,
    staging_dir: &Path,
    cancellation: &CancellationToken,
) -> Result<PathBuf, Error> {
    prepare_staging_dir(staging_dir)?;

    let file = File::open(archive_path)?;
    let mut archive = ZipArchive::new(file).map_err(zip_error)?;
    let mut buffer = vec![0; 1024 * 1024];
    for index in 0..archive.len() {
        if cancellation.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let mut entry = archive.by_index(index).map_err(zip_error)?;
        if entry.is_symlink() || is_special_unix_mode(entry.unix_mode()) {
            return Err(Error::Validation(
                "zip archive contains a link or special file".to_string(),
            ));
        }
        let is_dir = entry.is_dir();
        let name = entry.name().map_err(zip_error)?;
        let path = safe_zip_path(&name, is_dir)?;
        if path.as_os_str().is_empty() {
            continue;
        }
        let destination = staging_dir.join(path);
        if is_dir {
            fs::create_dir_all(destination)?;
            continue;
        }
        copy_entry(&mut entry, &destination, &mut buffer, cancellation)?;
    }

    extracted_root(staging_dir, "zip")
}

fn prepare_staging_dir(staging_dir: &Path) -> Result<(), Error> {
    if staging_dir.exists() {
        fs::remove_dir_all(staging_dir)?;
    }
    fs::create_dir_all(staging_dir)?;
    Ok(())
}

fn copy_entry(
    entry: &mut impl Read,
    destination: &Path,
    buffer: &mut [u8],
    cancellation: &CancellationToken,
) -> Result<(), Error> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut output = File::create(destination)?;
    loop {
        if cancellation.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let count = entry.read(buffer)?;
        if count == 0 {
            break;
        }
        output.write_all(&buffer[..count])?;
    }
    Ok(())
}

fn extracted_root(staging_dir: &Path, kind: &str) -> Result<PathBuf, Error> {
    let entries = fs::read_dir(staging_dir)?.collect::<Result<Vec<_>, _>>()?;
    if entries.is_empty() {
        return Err(Error::Validation(format!("{kind} archive is empty")));
    }
    Ok(match entries.as_slice() {
        [only] if only.path().is_dir() => only.path(),
        _ => staging_dir.to_path_buf(),
    })
}

fn is_special_unix_mode(mode: Option<u32>) -> bool {
    let Some(mode) = mode else {
        return false;
    };
    let file_type = mode & 0o170000;
    file_type != 0 && file_type != 0o100000 && file_type != 0o040000
}

fn safe_zip_path(raw: &str, is_dir: bool) -> Result<PathBuf, Error> {
    if raw.contains('\0') {
        return Err(Error::Validation(
            "zip archive contains an unsafe path".to_string(),
        ));
    }
    let normalized = raw.replace('\\', "/");
    let mut clean = PathBuf::new();
    for component in Path::new(&normalized).components() {
        match component {
            Component::Normal(part) => {
                if part.to_str().is_some_and(|text| text.contains(':')) {
                    return Err(Error::Validation(
                        "zip archive contains an unsafe path".to_string(),
                    ));
                }
                clean.push(part);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::Validation(
                    "zip archive contains an unsafe path".to_string(),
                ));
            }
        }
    }
    if clean.as_os_str().is_empty() && !is_dir {
        return Err(Error::Validation(
            "zip archive contains an unsafe path".to_string(),
        ));
    }
    Ok(clean)
}

fn zip_error(error: ZipError) -> Error {
    match error {
        ZipError::Io(io) => Error::from(io),
        other => Error::Validation(format!("zip archive is invalid: {other}")),
    }
}
