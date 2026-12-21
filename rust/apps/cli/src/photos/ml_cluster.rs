//! `ente photos ml cluster`: groups similar faces and adds the new faces to
//! the named people, as `ml index` does after indexing.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use ente_core::Session;
use ente_photos_ml::cluster::{self, MIN_UNNAMED_CLUSTER_FACES, SyncedPerson};

use crate::{
    args::Options,
    output::{self, MlClusterView, escape_controls},
    photos::upload::log::Bar,
};

use super::{
    ml,
    ml_index::{self, progress::Progress},
    people,
    replica::Replica,
};

/// What clustering and updating the named people did, so far.
#[derive(Default)]
pub struct Clustered {
    pub faces: usize,
    pub clustered_faces: usize,
    pub people_updated: usize,
    pub people_conflicts: usize,
}

/// Clusters the faces in `cache`, then saves the new faces of the named
/// people one person at a time, until `interrupted` says to stop. `clustered`
/// counts what was done, also when it fails part way.
pub async fn cluster_faces(
    cache: &ml::Cache,
    people: &[SyncedPerson],
    creation_times: &HashMap<i64, i64>,
    session: &Session,
    progress: &Progress,
    interrupted: impl Fn() -> bool,
    clustered: &mut Clustered,
) -> Result<()> {
    let outcome = cluster::cluster(cache.store(), people, creation_times, |step| {
        progress.clustering(step.processed_faces, step.total_faces);
    })
    .context("cannot cluster faces")?;
    clustered.faces = outcome.total_faces;
    clustered.clustered_faces = outcome.newly_clustered_faces;
    if interrupted() {
        return Ok(());
    }
    let updates = cluster::people_updates(cache.store(), people)
        .context("cannot work out the updates to named people")?;
    // One at a time, so that Ctrl-C sends no more.
    for update in &updates {
        if interrupted() {
            break;
        }
        let applied = cluster::apply_updates(session, std::slice::from_ref(update)).await;
        clustered.people_updated += applied.updated.len();
        clustered.people_conflicts += applied.conflicts.len();
        if let Some(failed) = applied.failed {
            bail!(
                "cannot update person {}: {:#}",
                escape_controls(&failed.person_id),
                anyhow::Error::from(failed.error)
            );
        }
    }
    Ok(())
}

pub async fn run(
    mut incomplete: bool,
    cache: &mut ml::Cache,
    session: &Session,
    replica: &mut Replica<'_>,
    options: &Options,
) -> Result<()> {
    // Clustering drops the faces of files without a creation time.
    let library = ml_index::library(replica, None, session.user_id, &mut incomplete)?;
    let scope = replica.file_ids(None)?;
    cache.download(replica, &scope, session, options).await?;
    let missing = cache.pending()?.intersection(&scope).count();
    incomplete |= ml::report_missing(missing, options);
    let people = people::synced(replica.db, &mut incomplete)?;

    let progress = Progress::new();
    let mut clustered = Clustered::default();
    let result = cluster_faces(
        cache,
        &people,
        &library.creation_times,
        session,
        &progress,
        || false,
        &mut clustered,
    )
    .await;
    progress.finish();
    let unnamed_clusters = cluster::unnamed_clusters(
        cache.store(),
        &people,
        MIN_UNNAMED_CLUSTER_FACES,
        Some(&scope),
    )
    .context("cannot list the unnamed clusters")?
    .len();
    let view = MlClusterView {
        complete: result.is_ok() && !incomplete,
        faces: clustered.faces,
        clustered_faces: clustered.clustered_faces,
        people_updated: clustered.people_updated,
        people_conflicts: clustered.people_conflicts,
        unnamed_clusters,
    };
    output::ml_cluster(&view, options.json)?;
    result?;
    ensure!(!incomplete, "machine learning clustering is incomplete");
    Ok(())
}
