//! `ente photos ml search`: finds files by what they show, with the CLIP
//! text model, as Ente Desktop's magic search does.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, ensure};
use ente_core::Session;
use ente_photos_ml::{
    AssetDownloadProgress, ClipTextRuntime, runtime,
    search::{self, ClipSimilarity},
};

use crate::{
    args::{MlSearchArgs, Options},
    home,
    output::{self, FileView, SearchMatchView},
    photos::upload::log::Bar,
};

use super::{
    ml,
    ml_index::{STATIC_BUILD, progress::Progress},
    photo_time,
    replica::Replica,
};

/// Files read from the local data at a time.
const FILES_BATCH: usize = 200;
const NO_MODEL: &str = "the search model has not been downloaded; run the command online first";

/// Checks that this build, and with --offline this computer, can run the
/// model, before anything is synced.
pub fn validate(options: &Options) -> Result<()> {
    ensure!(!runtime::is_static_build(), STATIC_BUILD);
    if options.offline {
        let assets = home::application_home()?.join("assets");
        ensure!(runtime::is_clip_text_downloaded(&assets)?, NO_MODEL);
    }
    Ok(())
}

pub async fn run(
    args: &MlSearchArgs,
    album: Option<i64>,
    mut incomplete: bool,
    cache: &mut ml::Cache,
    session: &Session,
    replica: &Replica<'_>,
    options: &Options,
) -> Result<()> {
    let scope = replica.file_ids(album)?;
    cache.download(replica, &scope, session, options).await?;
    let missing = cache.pending()?.intersection(&scope).count();
    incomplete |= ml::report_missing(missing, options);

    let model = prepare(options).await?;
    let embedding =
        search::embed_text(&model, &args.text).context("cannot process the search text")?;
    drop(model);
    let mut matches = cache.search(&embedding)?;
    // Results can outlive their files, and cover other albums.
    matches.retain(|found| scope.contains(&found.file_id));

    // Loaded as they are listed, since a broad search matches far more files
    // than --limit shows.
    let views = matches.chunks(FILES_BATCH).flat_map(|batch| {
        load(batch, album, replica, &mut incomplete).map_or_else(
            |error| vec![Err(error)],
            |views| views.into_iter().map(Ok).collect(),
        )
    });
    output::search_matches(views, &args.list, options.json)?;
    ensure!(!incomplete, "search results are incomplete");
    Ok(())
}

/// The files of `matches`, in the same order, without those that can't be
/// read.
fn load(
    matches: &[ClipSimilarity],
    album: Option<i64>,
    replica: &Replica<'_>,
    incomplete: &mut bool,
) -> Result<Vec<SearchMatchView>> {
    let ids: HashSet<i64> = matches.iter().map(|found| found.file_id).collect();
    let mut files = replica.files_with_ids(album, &ids, |rows| {
        let mut files = HashMap::new();
        for row in rows {
            let entry = row?;
            let view = entry.file.and_then(|file| {
                let photo_time = photo_time(&file);
                FileView::new(file, &entry.album_ids, photo_time)
            });
            match view {
                Ok(view) => {
                    files.insert(entry.id, view);
                }
                Err(error) => {
                    eprintln!("file {}: {error:#}", entry.id);
                    *incomplete = true;
                }
            }
        }
        Ok(files)
    })?;
    Ok(matches
        .iter()
        .filter_map(|found| {
            let file = files.remove(&found.file_id)?;
            Some(SearchMatchView::new(file, found.similarity))
        })
        .collect())
}

/// Loads the text model, downloading it and the runtime when needed.
async fn prepare(options: &Options) -> Result<ClipTextRuntime> {
    let assets = home::application_home()?.join("assets");
    if options.offline || runtime::is_clip_text_downloaded(&assets)? {
        return runtime::prepare_clip_text_offline(&assets)
            .await
            .context("cannot load the search model");
    }
    let _lock = home::lock_assets()?;
    eprintln!("Downloading the search model.");
    let progress = Progress::new();
    let prepared = runtime::prepare_clip_text(&assets, |step: AssetDownloadProgress| {
        progress.models(step.batch_downloaded_bytes, step.batch_total_bytes);
    })
    .await;
    progress.finish();
    prepared.context("cannot prepare the search model")
}
