use std::collections::{BTreeMap, HashSet};

use anyhow::{Result, ensure};
use ente_core::Session;
use ente_photos::files::Kind;

use crate::{
    args::Options,
    output::{self, MlFailureView, MlStatusView},
};

use super::{ml, people, replica::Replica};

/// Files and unreadable owned files in scope.
struct Scope {
    files: HashSet<i64>,
    unreadable: BTreeMap<i64, anyhow::Error>,
}

pub async fn run(
    album: Option<i64>,
    mut incomplete: bool,
    cache: &mut ml::Cache,
    session: &Session,
    replica: &mut Replica<'_>,
    options: &Options,
) -> Result<()> {
    let scope = scope(replica, album, session.user_id)?;
    for (id, error) in &scope.unreadable {
        eprintln!("file {id}: {error:#}");
        incomplete = true;
    }
    cache
        .download(replica, &scope.files, session, options)
        .await?;
    let missing = cache
        .pending()?
        .iter()
        .filter(|id| scope.files.contains(id))
        .count();
    incomplete |= ml::report_missing(missing, options);
    let files = &scope.files;
    let indexed: HashSet<i64> = cache
        .fully_indexed()?
        .into_iter()
        .filter(|id| files.contains(id))
        .collect();
    let failures = cache
        .failures()?
        .into_iter()
        .filter(|failure| files.contains(&failure.id) && !indexed.contains(&failure.id))
        .map(|failure| MlFailureView::new(failure.id, failure.reason, failure.at))
        .collect::<Result<Vec<_>>>()?;
    let pets_indexed = cache
        .pet_indexed()?
        .into_iter()
        .filter(|id| files.contains(id))
        .count();
    let mut file_ids: Vec<i64> = files.iter().copied().collect();
    file_ids.sort_unstable();
    let named_people = people::records(replica.db, &mut incomplete)?
        .iter()
        .filter(|record| record.person.is_named())
        .count();
    let status = MlStatusView {
        files: files.len(),
        indexed: indexed.len(),
        waiting: files.len() - indexed.len() - failures.len(),
        failed: failures.len(),
        pets_indexed,
        faces: cache.face_count(&file_ids)?,
        clusters: cache.cluster_count()?,
        named_people,
        failures,
    };
    output::ml_status(&status, options.json)?;
    ensure!(!incomplete, "machine learning status is incomplete");
    Ok(())
}

/// Owned photos, videos and Live Photos, each once; trash is not synced.
fn scope(replica: &Replica<'_>, album: Option<i64>, user_id: i64) -> Result<Scope> {
    replica.files(album, None, None, |rows| {
        let mut scope = Scope {
            files: HashSet::new(),
            unreadable: BTreeMap::new(),
        };
        for row in rows {
            let entry = row?;
            if entry.owner_id != user_id {
                continue;
            }
            match entry.file {
                Ok(file) if is_indexable(file.kind) => {
                    scope.files.insert(entry.id);
                }
                Ok(_) => {}
                Err(error) => {
                    scope.unreadable.insert(entry.id, error);
                }
            }
        }
        Ok(scope)
    })
}

/// The kinds `ml index` processes, as `ente_photos_ml::select` does.
const fn is_indexable(kind: Kind) -> bool {
    matches!(kind, Kind::Image | Kind::LivePhoto | Kind::Video)
}
