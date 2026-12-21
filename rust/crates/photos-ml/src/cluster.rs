//! Face clustering, remote people reconciliation and unnamed cluster listing.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

use ente_core::Session;
use ente_photos::ml_db::{self, try_file_id_from_face_id};
use ente_photos::ml_store::{self, FaceClusteringRequest, MlStore};
use ente_photos::people::{self, Cluster, Person};

/// Recommended cosine distance threshold for incremental face clustering,
/// matching mobile's `FaceClusteringService.kRecommendedDistanceThreshold`.
pub const DEFAULT_DISTANCE_THRESHOLD: f64 = 0.24;

/// Default minimum face count for listing unnamed clusters.
pub const MIN_UNNAMED_CLUSTER_FACES: usize = 2;

const REFRESH_CLUSTER_BATCH: usize = 500;
const REFRESH_EMBEDDING_BUDGET: i64 = 10_000;

/// A synced remote person (`cgroup`) with its original JSON intact so unknown
/// keys survive reconciliation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncedPerson {
    pub id: String,
    pub updated_at: i64,
    pub raw_json: String,
    pub person: Person,
}

impl SyncedPerson {
    pub fn new(id: String, updated_at: i64, raw_json: String) -> people::Result<Self> {
        let person = Person::from_json(&raw_json)?;
        Ok(Self {
            id,
            updated_at,
            raw_json,
            person,
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ClusterError {
    #[error("face clustering was invalidated by concurrent ML store changes")]
    Stale,
    #[error(transparent)]
    Store(#[from] ml_store::Error),
    #[error(transparent)]
    Db(#[from] ml_db::Error),
    #[error(transparent)]
    People(#[from] people::Error),
}

/// Progress reported during face clustering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterProgress {
    pub processed_faces: usize,
    pub total_faces: usize,
    pub clustered_faces: usize,
}

/// Summary of a completed face clustering run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClusterOutcome {
    pub total_faces: usize,
    pub unclustered_faces: usize,
    pub newly_clustered_faces: usize,
    pub missing_files: usize,
    pub invalid_faces: usize,
    pub restarted: bool,
}

/// Pending remote `cgroup` update computed by [`people_updates`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersonUpdate {
    pub person_id: String,
    pub expected_updated_at: i64,
    pub new_raw_json: String,
    pub added_faces: usize,
    pub removed_manual_assignments: usize,
}

/// Failure encountered while uploading a person update.
#[derive(Debug)]
pub struct FailedPersonUpdate {
    pub person_id: String,
    pub error: people::Error,
}

/// Result of applying [`PersonUpdate`]s to the server.
#[derive(Debug, Default)]
pub struct ApplyOutcome {
    pub updated: Vec<String>,
    pub conflicts: Vec<String>,
    pub failed: Option<FailedPersonUpdate>,
}

impl ApplyOutcome {
    pub fn is_complete(&self) -> bool {
        self.failed.is_none()
    }
}

/// An unnamed cluster summary for listing in the CLI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnnamedCluster {
    pub cluster_id: String,
    pub face_count: usize,
    pub file_count: usize,
    pub newest_file_id: i64,
}

/// Builds the map of `face_id -> rejected cluster IDs` from synced people's
/// `rejectedFaceIDs`, matching desktop and mobile clustering.
pub fn rejected_cluster_ids_by_face(people: &[SyncedPerson]) -> HashMap<String, HashSet<String>> {
    let mut rejected: HashMap<String, HashSet<String>> = HashMap::new();
    for entry in people {
        if entry.person.rejected_face_ids.is_empty() || entry.person.clusters.is_empty() {
            continue;
        }
        for face_id in &entry.person.rejected_face_ids {
            let clusters = rejected.entry(face_id.clone()).or_default();
            for cluster in &entry.person.clusters {
                clusters.insert(cluster.id.clone());
            }
        }
    }
    rejected
}

/// Reconciles synced person links into `store` (atomically under the store
/// mutation lock, preserving unaffected local unnamed clusters and refreshing
/// or pruning cluster summaries) and clusters all unclustered faces
/// incrementally using [`DEFAULT_DISTANCE_THRESHOLD`].
///
/// Restarts once if a concurrent store mutation triggers
/// `StaleClusteringRun`.
pub fn cluster(
    store: &MlStore,
    people: &[SyncedPerson],
    file_creation_times: &HashMap<i64, i64>,
    mut on_progress: impl FnMut(ClusterProgress),
) -> Result<ClusterOutcome, ClusterError> {
    let remote_links = people::person_links(
        people
            .iter()
            .map(|entry| (entry.id.as_str(), entry.updated_at, &entry.person)),
    );
    let rejected_cluster_ids = rejected_cluster_ids_by_face(people);
    let mut changed_clusters = store.sync_person_links(&remote_links)?;
    let mut restarted = false;
    let mut newly_clustered_faces = 0;

    'attempt: for attempt in 0..2 {
        sync_cluster_summaries(store, &changed_clusters)?;
        changed_clusters.clear();
        let expected_epoch = store.current_cluster_mutation_epoch();

        let mut run = match store.start_face_clustering(FaceClusteringRequest {
            file_creation_times: file_creation_times.clone(),
            rejected_cluster_ids: rejected_cluster_ids.clone(),
            distance_threshold: DEFAULT_DISTANCE_THRESHOLD,
            expected_epoch: Some(expected_epoch),
        }) {
            Ok(run) => run,
            Err(ml_store::Error::StaleClusteringRun) if attempt == 0 => {
                log::info!("face clustering preparation became stale; restarting once");
                restarted = true;
                continue;
            }
            Err(ml_store::Error::StaleClusteringRun) => return Err(ClusterError::Stale),
            Err(error) => return Err(ClusterError::Store(error)),
        };

        let plan = run.plan();
        if plan.unclustered_faces > 0 {
            on_progress(ClusterProgress {
                processed_faces: 0,
                total_faces: plan.faces,
                clustered_faces: newly_clustered_faces,
            });
        }

        loop {
            match store.cluster_next_bucket(&mut run) {
                Ok(Some(bucket)) => {
                    newly_clustered_faces += bucket.clustered_faces;
                    on_progress(ClusterProgress {
                        processed_faces: bucket.processed_faces,
                        total_faces: plan.faces,
                        clustered_faces: newly_clustered_faces,
                    });
                }
                Ok(None) => {
                    return Ok(ClusterOutcome {
                        total_faces: plan.faces,
                        unclustered_faces: plan.unclustered_faces,
                        newly_clustered_faces,
                        missing_files: plan.missing_files,
                        invalid_faces: plan.invalid_faces,
                        restarted,
                    });
                }
                Err(ml_store::Error::Index(error)) => {
                    // SQLite face_clusters and cluster_summary writes already
                    // committed; match mobile's StoreFaceClustering by logging,
                    // recovering the committed bucket counts, and continuing.
                    log::warn!("cluster centroid index write failed while clustering: {error}");
                    if let Some(bucket) = run.last_bucket() {
                        newly_clustered_faces += bucket.clustered_faces;
                        on_progress(ClusterProgress {
                            processed_faces: bucket.processed_faces,
                            total_faces: plan.faces,
                            clustered_faces: newly_clustered_faces,
                        });
                    }
                }
                Err(ml_store::Error::StaleClusteringRun) if attempt == 0 => {
                    log::info!("face clustering run became stale; restarting once");
                    restarted = true;
                    continue 'attempt;
                }
                Err(ml_store::Error::StaleClusteringRun) => return Err(ClusterError::Stale),
                Err(error) => return Err(ClusterError::Store(error)),
            }
        }
    }

    Err(ClusterError::Stale)
}

fn sync_cluster_summaries(
    store: &MlStore,
    changed_clusters: &HashSet<String>,
) -> Result<(), ClusterError> {
    let face_counts = store.db().cluster_id_to_face_count()?;
    let existing_summaries = store.db().get_all_cluster_summary(None)?;

    for cluster_id in existing_summaries.keys() {
        if !face_counts.contains_key(cluster_id) || changed_clusters.contains(cluster_id) {
            match store.delete_cluster_summary(cluster_id) {
                Ok(()) => {}
                Err(ml_store::Error::Index(error)) => {
                    log::warn!("cluster centroid index delete failed for {cluster_id}: {error}");
                }
                Err(error) => return Err(ClusterError::Store(error)),
            }
        }
    }

    let mut batch: HashMap<String, i64> = HashMap::new();
    let mut batch_faces: i64 = 0;
    for (cluster_id, count) in face_counts {
        if !batch.is_empty()
            && (batch.len() >= REFRESH_CLUSTER_BATCH
                || batch_faces.saturating_add(count) >= REFRESH_EMBEDDING_BUDGET)
        {
            store.refresh_cluster_averages(&batch, &HashSet::new(), 1)?;
            batch.clear();
            batch_faces = 0;
        }
        batch_faces = batch_faces.saturating_add(count);
        batch.insert(cluster_id, count);
    }
    if !batch.is_empty() {
        store.refresh_cluster_averages(&batch, &HashSet::new(), 1)?;
    }
    Ok(())
}

/// Computes remote `cgroup` updates needed after clustering, mirroring
/// mobile's `_reconcileClusters` / `_shouldUpdateRemotePerson`.
///
/// Safety invariants:
/// - Never drops a cluster that is already assigned remotely.
/// - Never removes an existing face from a remote cluster or re-adds a face
///   listed in `rejectedFaceIDs`.
/// - Prunes `manuallyAssigned` file IDs that are now covered by a non-rejected
///   face in the person's local clusters.
/// - Skips unchanged people and local mappings whose person is missing from
///   `people`.
/// - Preserves every unknown JSON key in the person's `raw_json`.
pub fn people_updates(
    store: &MlStore,
    people: &[SyncedPerson],
) -> Result<Vec<PersonUpdate>, ClusterError> {
    let db_person_clusters = store.db().get_person_to_cluster_id_to_face_ids()?;
    let people_by_id: HashMap<&str, &SyncedPerson> = people
        .iter()
        .map(|entry| (entry.id.as_str(), entry))
        .collect();

    let mut person_ids: Vec<&String> = db_person_clusters.keys().collect();
    person_ids.sort();

    let mut updates = Vec::new();
    for person_id in person_ids {
        let Some(&entry) = people_by_id.get(person_id.as_str()) else {
            continue;
        };
        let db_clusters = &db_person_clusters[person_id];
        if let Some(update) = reconcile_person(entry, db_clusters)? {
            updates.push(update);
        }
    }
    Ok(updates)
}

fn reconcile_person(
    entry: &SyncedPerson,
    db_clusters: &HashMap<String, HashSet<String>>,
) -> Result<Option<PersonUpdate>, ClusterError> {
    let rejected: HashSet<&str> = entry
        .person
        .rejected_face_ids
        .iter()
        .map(String::as_str)
        .collect();

    let mut remote_faces_by_cluster: HashMap<&str, HashSet<&str>> = HashMap::new();
    for cluster in &entry.person.clusters {
        remote_faces_by_cluster
            .entry(cluster.id.as_str())
            .or_default()
            .extend(cluster.face_ids.iter().map(String::as_str));
    }

    let mut assigned_changed = false;
    let mut added_faces = 0;
    let mut attached_remote_ids: HashSet<&str> = HashSet::new();
    let mut reconciled_clusters = Vec::with_capacity(entry.person.clusters.len());

    for cluster in &entry.person.clusters {
        let mut face_ids = cluster.face_ids.clone();
        if attached_remote_ids.insert(cluster.id.as_str())
            && let Some(db_faces) = db_clusters.get(&cluster.id)
        {
            let remote_faces = remote_faces_by_cluster.get(cluster.id.as_str());
            let mut new_faces: Vec<String> = db_faces
                .iter()
                .filter(|face_id| {
                    !rejected.contains(face_id.as_str())
                        && !remote_faces.is_some_and(|set| set.contains(face_id.as_str()))
                })
                .cloned()
                .collect();
            if !new_faces.is_empty() {
                new_faces.sort();
                added_faces += new_faces.len();
                face_ids.extend(new_faces);
                assigned_changed = true;
            }
        }
        reconciled_clusters.push(Cluster {
            id: cluster.id.clone(),
            face_ids,
        });
    }

    let mut new_cluster_ids: Vec<&String> = db_clusters
        .keys()
        .filter(|cluster_id| !attached_remote_ids.contains(cluster_id.as_str()))
        .collect();
    new_cluster_ids.sort();
    for cluster_id in new_cluster_ids {
        let mut face_ids: Vec<String> = db_clusters[cluster_id]
            .iter()
            .filter(|face_id| !rejected.contains(face_id.as_str()))
            .cloned()
            .collect();
        if face_ids.is_empty() {
            continue;
        }
        face_ids.sort();
        added_faces += face_ids.len();
        assigned_changed = true;
        reconciled_clusters.push(Cluster {
            id: cluster_id.clone(),
            face_ids,
        });
    }

    let (updated_manual, removed_manual_assignments) =
        reconcile_manual_assignments(&entry.person.manually_assigned, db_clusters, &rejected);
    let manual_changed = removed_manual_assignments > 0;

    if !assigned_changed && !manual_changed {
        return Ok(None);
    }

    let new_raw_json =
        people::update_assigned(&entry.raw_json, &reconciled_clusters, &updated_manual)?;
    Ok(Some(PersonUpdate {
        person_id: entry.id.clone(),
        expected_updated_at: entry.updated_at,
        new_raw_json,
        added_faces,
        removed_manual_assignments,
    }))
}

fn reconcile_manual_assignments(
    manually_assigned: &[i64],
    db_clusters: &HashMap<String, HashSet<String>>,
    rejected: &HashSet<&str>,
) -> (Vec<i64>, usize) {
    if manually_assigned.is_empty() {
        return (Vec::new(), 0);
    }
    let manual_set: HashSet<i64> = manually_assigned.iter().copied().collect();
    let mut covered: HashSet<i64> = HashSet::new();
    'outer: for face_ids in db_clusters.values() {
        for face_id in face_ids {
            if rejected.contains(face_id.as_str()) {
                continue;
            }
            if let Some(file_id) = try_file_id_from_face_id(face_id)
                && manual_set.contains(&file_id)
            {
                covered.insert(file_id);
                if covered.len() == manual_set.len() {
                    break 'outer;
                }
            }
        }
    }
    if covered.is_empty() {
        return (manually_assigned.to_vec(), 0);
    }
    let updated: Vec<i64> = manually_assigned
        .iter()
        .copied()
        .filter(|file_id| !covered.contains(file_id))
        .collect();
    let removed = manually_assigned.len() - updated.len();
    (updated, removed)
}

/// Uploads reconciled person updates via [`people::put`].
///
/// Per-person `409 Conflict` responses are recorded in [`ApplyOutcome::conflicts`]
/// and remaining updates continue. Any other error stops early and is returned
/// in [`ApplyOutcome::failed`] while preserving the already-updated IDs.
pub async fn apply_updates(session: &Session, updates: &[PersonUpdate]) -> ApplyOutcome {
    let mut outcome = ApplyOutcome::default();
    for update in updates {
        match people::put(
            session,
            &update.person_id,
            &update.new_raw_json,
            update.expected_updated_at,
        )
        .await
        {
            Ok(()) => outcome.updated.push(update.person_id.clone()),
            Err(people::Error::Conflict(id)) => outcome.conflicts.push(id),
            Err(error) => {
                outcome.failed = Some(FailedPersonUpdate {
                    person_id: update.person_id.clone(),
                    error,
                });
                break;
            }
        }
    }
    outcome
}

/// The faces the synced people hold, under any cluster ID.
pub fn assigned_face_ids(people: &[SyncedPerson]) -> HashSet<&str> {
    people
        .iter()
        .flat_map(|entry| &entry.person.clusters)
        .flat_map(|cluster| &cluster.face_ids)
        .map(String::as_str)
        .collect()
}

/// Returns whether the local store has any clustered faces at all.
pub fn has_any_clusters(store: &MlStore) -> Result<bool, ClusterError> {
    Ok(!store.db().cluster_id_to_face_count()?.is_empty())
}

/// Lists unnamed clusters with at least `min_faces` faces, sorted by face
/// count descending (tie-broken by file count, newest file ID, then cluster ID).
///
/// Clusters linked to any person in either `store`'s `cluster_person` table or
/// `people` are excluded, and so are faces `people` hold under another cluster
/// ID (named in another app since this device clustered). With `files`, only
/// faces in those files count, as if the library held only them.
pub fn unnamed_clusters(
    store: &MlStore,
    people: &[SyncedPerson],
    min_faces: usize,
    files: Option<&HashSet<i64>>,
) -> Result<Vec<UnnamedCluster>, ClusterError> {
    let mut assigned: HashSet<String> = store
        .db()
        .get_cluster_id_to_person_id()?
        .into_keys()
        .collect();
    for entry in people {
        for cluster in &entry.person.clusters {
            assigned.insert(cluster.id.clone());
        }
    }

    let assigned_faces = assigned_face_ids(people);
    let mut listed = Vec::new();
    for (cluster_id, face_ids) in store.db().get_all_cluster_id_to_face_ids()? {
        if assigned.contains(&cluster_id) {
            continue;
        }
        let file_ids: Vec<i64> = face_ids
            .iter()
            .filter(|face_id| !assigned_faces.contains(face_id.as_str()))
            .filter_map(|face_id| try_file_id_from_face_id(face_id))
            .filter(|file_id| files.is_none_or(|files| files.contains(file_id)))
            .collect();
        let face_count = file_ids.len();
        let Some(newest_file_id) = file_ids.iter().copied().max() else {
            continue;
        };
        if face_count < min_faces {
            continue;
        }
        listed.push(UnnamedCluster {
            cluster_id,
            face_count,
            file_count: file_ids.iter().collect::<HashSet<_>>().len(),
            newest_file_id,
        });
    }
    listed.sort_by(|a, b| {
        (
            Reverse(a.face_count),
            Reverse(a.file_count),
            Reverse(a.newest_file_id),
            &a.cluster_id,
        )
            .cmp(&(
                Reverse(b.face_count),
                Reverse(b.file_count),
                Reverse(b.newest_file_id),
                &b.cluster_id,
            ))
    });
    Ok(listed)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs;

    use ente_core::b64;
    use ente_core::crypto::{Key, secretbox};
    use ente_photos::ml_db::{FACE_EMBEDDING_DIMENSIONS, FACE_ML_VERSION, FaceRow};
    use ente_photos::ml_store::Index;
    use mockito::Server;
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::test_session;

    fn open_store() -> (TempDir, MlStore) {
        let dir = TempDir::new().unwrap();
        let store = MlStore::open(dir.path().join("ml.db")).unwrap();
        (dir, store)
    }

    fn face_embedding(degrees: f64) -> Vec<f64> {
        let radians = degrees.to_radians();
        let mut embedding = vec![0.0; FACE_EMBEDDING_DIMENSIONS];
        embedding[0] = radians.cos();
        embedding[1] = radians.sin();
        embedding
    }

    fn face_row(file_id: i64, degrees: f64) -> FaceRow {
        FaceRow {
            file_id,
            face_id: format!("{file_id}_0"),
            detection_json: r#"{"box":{"x":0.1,"y":0.1,"width":0.3,"height":0.3},"landmarks":[]}"#
                .to_owned(),
            embedding: face_embedding(degrees),
            score: 0.95,
            blur: 500.0,
            is_sideways: false,
            image_height: 1000,
            image_width: 1000,
            ml_version: FACE_ML_VERSION,
        }
    }

    fn synced_person(id: &str, updated_at: i64, value: Value) -> SyncedPerson {
        SyncedPerson::new(id.to_owned(), updated_at, value.to_string()).unwrap()
    }

    fn times(ids: impl IntoIterator<Item = i64>) -> HashMap<i64, i64> {
        ids.into_iter().map(|id| (id, id * 1000)).collect()
    }

    #[test]
    fn clusters_new_faces_into_named_person_and_respects_rejected_faces() {
        let (_dir, store) = open_store();
        store
            .bulk_insert_faces(&[
                face_row(1, 0.0),
                face_row(2, 1.0),
                face_row(3, 5.0),
                face_row(4, 90.0),
                face_row(5, 92.0),
            ])
            .unwrap();

        let ada = synced_person(
            "p_ada",
            100,
            json!({
                "name": "Ada",
                "avatarFaceID": "1_0",
                "isPinned": true,
                "customExtra": {"keep": 42},
                "assigned": [{"id": "c_ada", "faces": ["1_0"]}],
                "rejectedFaceIDs": ["3_0"],
                "manuallyAssigned": [2, 99],
            }),
        );

        let mut progress = Vec::new();
        let outcome = cluster(&store, std::slice::from_ref(&ada), &times(1..=5), |p| {
            progress.push(p);
        })
        .unwrap();
        assert_eq!(outcome.total_faces, 5);
        assert_eq!(outcome.unclustered_faces, 4);
        assert_eq!(outcome.newly_clustered_faces, 4);
        assert!(!outcome.restarted);
        assert!(progress.len() >= 2);
        assert_eq!(progress.last().unwrap().processed_faces, 5);

        // Face 2_0 joined c_ada, while rejected face 3_0 did NOT join c_ada.
        assert_eq!(
            store
                .db()
                .get_cluster_id_for_face_id("2_0")
                .unwrap()
                .as_deref(),
            Some("c_ada")
        );
        assert_ne!(
            store
                .db()
                .get_cluster_id_for_face_id("3_0")
                .unwrap()
                .as_deref(),
            Some("c_ada")
        );

        // People updates add 2_0, prune covered manual file 2, keep 99, and
        // preserve all unknown keys.
        let updates = people_updates(&store, &[ada]).unwrap();
        assert_eq!(updates.len(), 1);
        let update = &updates[0];
        assert_eq!(update.person_id, "p_ada");
        assert_eq!(update.expected_updated_at, 100);
        assert_eq!(update.added_faces, 1);
        assert_eq!(update.removed_manual_assignments, 1);

        let parsed_json: Value = serde_json::from_str(&update.new_raw_json).unwrap();
        assert_eq!(parsed_json["name"], "Ada");
        assert_eq!(parsed_json["avatarFaceID"], "1_0");
        assert_eq!(parsed_json["isPinned"], true);
        assert_eq!(parsed_json["customExtra"], json!({"keep": 42}));
        assert_eq!(parsed_json["rejectedFaceIDs"], json!(["3_0"]));
        assert_eq!(parsed_json["manuallyAssigned"], json!([99]));
        assert_eq!(
            parsed_json["assigned"],
            json!([{"id": "c_ada", "faces": ["1_0", "2_0"]}])
        );

        // Applying the updated person as remote state produces zero updates on
        // the second run.
        let updated_ada =
            SyncedPerson::new("p_ada".to_owned(), 200, update.new_raw_json.clone()).unwrap();
        let second = people_updates(&store, &[updated_ada]).unwrap();
        assert!(second.is_empty());
    }

    #[test]
    fn people_updates_handles_new_cluster_empty_remote_cluster_missing_and_unchanged_people() {
        let (_dir, store) = open_store();
        store
            .db()
            .update_face_id_to_cluster_id(&HashMap::from([
                ("1_0".to_owned(), "c1".to_owned()),
                ("2_0".to_owned(), "c1".to_owned()),
                ("3_0".to_owned(), "c_new".to_owned()),
                ("10_0".to_owned(), "c_unchanged".to_owned()),
                ("20_0".to_owned(), "c_orphan".to_owned()),
            ]))
            .unwrap();
        store
            .db()
            .bulk_assign_cluster_to_person_id(&HashMap::from([
                ("c1".to_owned(), "p1".to_owned()),
                ("c_new".to_owned(), "p1".to_owned()),
                ("c_unchanged".to_owned(), "p_same".to_owned()),
                ("c_orphan".to_owned(), "p_missing".to_owned()),
            ]))
            .unwrap();

        let p1 = synced_person(
            "p1",
            10,
            json!({
                "name": "One",
                "assigned": [
                    {"id": "c1", "faces": ["1_0"]},
                    {"id": "c_remote_empty", "faces": []},
                ],
                "manuallyAssigned": [3, 40],
            }),
        );
        let p_same = synced_person(
            "p_same",
            20,
            json!({
                "name": "Same",
                "assigned": [{"id": "c_unchanged", "faces": ["10_0"]}],
                "manuallyAssigned": [77],
            }),
        );

        let updates = people_updates(&store, &[p_same, p1]).unwrap();
        assert_eq!(updates.len(), 1);
        let update = &updates[0];
        assert_eq!(update.person_id, "p1");
        assert_eq!(update.added_faces, 2);
        assert_eq!(update.removed_manual_assignments, 1);

        let parsed: Person = Person::from_json(&update.new_raw_json).unwrap();
        assert_eq!(
            parsed.clusters,
            vec![
                Cluster {
                    id: "c1".to_owned(),
                    face_ids: vec!["1_0".to_owned(), "2_0".to_owned()],
                },
                Cluster {
                    id: "c_remote_empty".to_owned(),
                    face_ids: vec![],
                },
                Cluster {
                    id: "c_new".to_owned(),
                    face_ids: vec!["3_0".to_owned()],
                },
            ]
        );
        assert_eq!(parsed.manually_assigned, vec![40]);
    }

    #[test]
    fn manual_assignment_only_change_emits_update_and_ignores_rejected_faces() {
        let (_dir, store) = open_store();
        store
            .db()
            .update_face_id_to_cluster_id(&HashMap::from([
                ("10_0".to_owned(), "c1".to_owned()),
                ("11_0".to_owned(), "c1".to_owned()),
            ]))
            .unwrap();
        store.db().assign_cluster_to_person("p1", "c1").unwrap();

        let person = synced_person(
            "p1",
            55,
            json!({
                "name": "Grace",
                "assigned": [{"id": "c1", "faces": ["10_0"]}],
                "rejectedFaceIDs": ["11_0"],
                "manuallyAssigned": [10, 11, 12],
            }),
        );

        let updates = people_updates(&store, &[person]).unwrap();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].added_faces, 0);
        assert_eq!(updates[0].removed_manual_assignments, 1);
        let parsed = Person::from_json(&updates[0].new_raw_json).unwrap();
        // File 10 was covered by 10_0; file 11 was NOT covered because 11_0 is rejected.
        assert_eq!(parsed.manually_assigned, vec![11, 12]);
        assert_eq!(parsed.clusters[0].face_ids, vec!["10_0".to_owned()]);
    }

    #[test]
    fn restarts_once_on_stale_clustering_run_and_errors_if_stale_twice() {
        let (_dir, store) = open_store();
        store
            .bulk_insert_faces(&[face_row(1, 0.0), face_row(2, 0.0)])
            .unwrap();

        let mut invalidated_once = false;
        let outcome = cluster(&store, &[], &times(1..=2), |_| {
            if !invalidated_once {
                invalidated_once = true;
                store
                    .force_update_cluster_ids(&HashMap::from([(
                        "1_0".to_owned(),
                        "c_external".to_owned(),
                    )]))
                    .unwrap();
            }
        })
        .unwrap();
        assert!(outcome.restarted);
        assert_eq!(
            store
                .db()
                .get_cluster_id_for_face_id("1_0")
                .unwrap()
                .as_deref(),
            Some("c_external")
        );
        assert_eq!(
            store
                .db()
                .get_cluster_id_for_face_id("2_0")
                .unwrap()
                .as_deref(),
            Some("c_external")
        );
        let (_, count) = summary_direction_degrees(&store, "c_external");
        assert_eq!(count, 2);

        let (_dir2, store2) = open_store();
        store2
            .bulk_insert_faces(&[face_row(1, 0.0), face_row(2, 0.0)])
            .unwrap();
        let err = cluster(&store2, &[], &times(1..=2), |_| {
            store2
                .force_update_cluster_ids(&HashMap::from([(
                    "99_0".to_owned(),
                    "c_noise".to_owned(),
                )]))
                .unwrap();
        })
        .unwrap_err();
        assert!(matches!(err, ClusterError::Stale));
    }

    #[test]
    fn unnamed_clusters_filters_named_and_small_and_sorts_by_face_count() {
        let (_dir, store) = open_store();
        assert!(!has_any_clusters(&store).unwrap());

        store
            .db()
            .update_face_id_to_cluster_id(&HashMap::from([
                ("10_0".to_owned(), "c_named_db".to_owned()),
                ("11_0".to_owned(), "c_named_db".to_owned()),
                ("20_0".to_owned(), "c_named_remote".to_owned()),
                ("21_0".to_owned(), "c_named_remote".to_owned()),
                ("30_0".to_owned(), "c_singleton".to_owned()),
                ("40_0".to_owned(), "c_two".to_owned()),
                ("40_1".to_owned(), "c_two".to_owned()),
                ("50_0".to_owned(), "c_three".to_owned()),
                ("55_0".to_owned(), "c_three".to_owned()),
                ("52_0".to_owned(), "c_three".to_owned()),
                ("60_0".to_owned(), "c_two_newer".to_owned()),
                ("61_0".to_owned(), "c_two_newer".to_owned()),
            ]))
            .unwrap();
        store
            .db()
            .assign_cluster_to_person("p_db", "c_named_db")
            .unwrap();

        let remote_person = synced_person(
            "p_remote",
            10,
            json!({
                "name": "Remote",
                "assigned": [{"id": "c_named_remote", "faces": ["20_0", "21_0"]}],
            }),
        );

        assert!(has_any_clusters(&store).unwrap());
        let listed = unnamed_clusters(
            &store,
            std::slice::from_ref(&remote_person),
            MIN_UNNAMED_CLUSTER_FACES,
            None,
        )
        .unwrap();
        assert_eq!(
            listed,
            vec![
                UnnamedCluster {
                    cluster_id: "c_three".to_owned(),
                    face_count: 3,
                    file_count: 3,
                    newest_file_id: 55,
                },
                UnnamedCluster {
                    cluster_id: "c_two_newer".to_owned(),
                    face_count: 2,
                    file_count: 2,
                    newest_file_id: 61,
                },
                UnnamedCluster {
                    cluster_id: "c_two".to_owned(),
                    face_count: 2,
                    file_count: 1,
                    newest_file_id: 40,
                },
            ]
        );

        // Faces another app named under its own cluster ID are not unnamed.
        let renamed = synced_person(
            "p_other",
            11,
            json!({
                "name": "Other",
                "assigned": [{"id": "c_remote_other", "faces": ["50_0", "60_0"]}],
            }),
        );
        let listed = unnamed_clusters(
            &store,
            &[remote_person.clone(), renamed],
            MIN_UNNAMED_CLUSTER_FACES,
            None,
        )
        .unwrap();
        assert_eq!(
            listed,
            vec![
                UnnamedCluster {
                    cluster_id: "c_three".to_owned(),
                    face_count: 2,
                    file_count: 2,
                    newest_file_id: 55,
                },
                UnnamedCluster {
                    cluster_id: "c_two".to_owned(),
                    face_count: 2,
                    file_count: 1,
                    newest_file_id: 40,
                },
            ]
        );

        // Only faces in the given files count, and the minimum applies to them.
        let files = HashSet::from([50, 52, 60, 30]);
        let listed = unnamed_clusters(
            &store,
            &[remote_person],
            MIN_UNNAMED_CLUSTER_FACES,
            Some(&files),
        )
        .unwrap();
        assert_eq!(
            listed,
            vec![UnnamedCluster {
                cluster_id: "c_three".to_owned(),
                face_count: 2,
                file_count: 2,
                newest_file_id: 52,
            }]
        );
    }

    #[tokio::test]
    async fn apply_updates_uploads_handles_conflict_and_stops_on_error() {
        let mut api = Server::new_async().await;
        let session = test_session(api.url());
        let cgroup_key = Key::generate();
        let wrapped = secretbox::encrypt(cgroup_key.as_bytes(), &session.master_key);

        let _m_key = api
            .mock("GET", "/user-entity/key?type=cgroup")
            .with_body(
                json!({
                    "encryptedKey": b64::encode(&wrapped.encrypted_data),
                    "header": b64::encode(wrapped.nonce.as_bytes()),
                })
                .to_string(),
            )
            .expect(3)
            .create_async()
            .await;

        let expected_payload = r#"{"assigned":[{"faces":["1_0","2_0"],"id":"c1"}],"manuallyAssigned":[],"name":"Ada"}"#;
        let m_ok = api
            .mock("PUT", "/user-entity/entity")
            .match_body(mockito::Matcher::PartialJson(json!({
                "id": "p_ok",
                "type": "cgroup",
                "expectedUpdatedAt": 100,
            })))
            .with_status(200)
            .expect(1)
            .create_async()
            .await;
        let m_conflict = api
            .mock("PUT", "/user-entity/entity")
            .match_body(mockito::Matcher::PartialJson(json!({
                "id": "p_conflict",
                "type": "cgroup",
                "expectedUpdatedAt": 200,
            })))
            .with_status(409)
            .expect(1)
            .create_async()
            .await;
        let m_fail = api
            .mock("PUT", "/user-entity/entity")
            .match_body(mockito::Matcher::PartialJson(json!({
                "id": "p_fail",
                "type": "cgroup",
                "expectedUpdatedAt": 300,
            })))
            .with_status(400)
            .expect(1)
            .create_async()
            .await;

        let updates = vec![
            PersonUpdate {
                person_id: "p_ok".to_owned(),
                expected_updated_at: 100,
                new_raw_json: expected_payload.to_owned(),
                added_faces: 1,
                removed_manual_assignments: 0,
            },
            PersonUpdate {
                person_id: "p_conflict".to_owned(),
                expected_updated_at: 200,
                new_raw_json: expected_payload.to_owned(),
                added_faces: 1,
                removed_manual_assignments: 0,
            },
            PersonUpdate {
                person_id: "p_fail".to_owned(),
                expected_updated_at: 300,
                new_raw_json: expected_payload.to_owned(),
                added_faces: 1,
                removed_manual_assignments: 0,
            },
            PersonUpdate {
                person_id: "p_unreached".to_owned(),
                expected_updated_at: 400,
                new_raw_json: expected_payload.to_owned(),
                added_faces: 1,
                removed_manual_assignments: 0,
            },
        ];

        let outcome = apply_updates(&session, &updates).await;
        assert_eq!(outcome.updated, vec!["p_ok".to_owned()]);
        assert_eq!(outcome.conflicts, vec!["p_conflict".to_owned()]);
        assert!(!outcome.is_complete());
        assert_eq!(outcome.failed.as_ref().unwrap().person_id, "p_fail");

        m_ok.assert_async().await;
        m_conflict.assert_async().await;
        m_fail.assert_async().await;

        // Verify empty updates make no network calls.
        let empty = apply_updates(&session, &[]).await;
        assert!(empty.is_complete() && empty.updated.is_empty() && empty.conflicts.is_empty());
    }

    fn summary_direction_degrees(store: &MlStore, cluster_id: &str) -> (f64, i64) {
        let summaries = store
            .db()
            .get_cluster_to_cluster_summary(&[cluster_id.to_owned()])
            .unwrap();
        let summary = &summaries[cluster_id];
        assert_eq!(&summary.avg[..2], &[0x00, 0x01]);
        let x = f32::from_le_bytes(summary.avg[2..6].try_into().unwrap()) as f64;
        let y = f32::from_le_bytes(summary.avg[6..10].try_into().unwrap()) as f64;
        (y.atan2(x).to_degrees(), summary.count)
    }

    #[test]
    fn repeated_runs_preserve_unnamed_cluster_ids_and_prune_obsolete_summaries() {
        let (_dir, store) = open_store();
        store
            .bulk_insert_faces(&[
                face_row(1, 0.0),
                face_row(2, 2.0),
                face_row(3, 90.0),
                face_row(4, 92.0),
            ])
            .unwrap();

        let first = cluster(&store, &[], &times(1..=4), |_| {}).unwrap();
        assert_eq!(first.newly_clustered_faces, 4);
        assert_eq!(store.db().count_cluster_summaries().unwrap(), 2);
        let initial_clusters = store.db().get_all_cluster_id_to_face_ids().unwrap();

        let second = cluster(&store, &[], &times(1..=4), |_| {}).unwrap();
        assert_eq!(second.unclustered_faces, 0);
        assert_eq!(second.newly_clustered_faces, 0);
        assert_eq!(store.db().count_cluster_summaries().unwrap(), 2);
        assert_eq!(
            store.db().get_all_cluster_id_to_face_ids().unwrap(),
            initial_clusters
        );

        // Claiming cluster {3_0, 4_0} remotely under a new remote cluster ID
        // must prune the obsolete unnamed cluster summary while preserving the
        // untouched unnamed cluster {1_0, 2_0}.
        let untouched_id = store
            .db()
            .get_cluster_id_for_face_id("1_0")
            .unwrap()
            .unwrap();
        let bob = synced_person(
            "p_bob",
            50,
            json!({
                "name": "Bob",
                "assigned": [{"id": "c_bob", "faces": ["3_0", "4_0"]}],
            }),
        );
        let third = cluster(&store, &[bob], &times(1..=4), |_| {}).unwrap();
        assert_eq!(third.newly_clustered_faces, 0);
        assert_eq!(
            store
                .db()
                .get_cluster_id_for_face_id("1_0")
                .unwrap()
                .as_deref(),
            Some(untouched_id.as_str())
        );
        assert_eq!(
            store
                .db()
                .get_cluster_id_for_face_id("3_0")
                .unwrap()
                .as_deref(),
            Some("c_bob")
        );
        assert_eq!(store.db().count_cluster_summaries().unwrap(), 2);
    }

    #[test]
    fn seeded_remote_clusters_build_accurate_summaries_with_and_without_new_faces() {
        let (_dir, store) = open_store();
        store.bulk_insert_faces(&[face_row(1, 0.0)]).unwrap();
        let ada = synced_person(
            "p_ada",
            10,
            json!({
                "name": "Ada",
                "assigned": [{"id": "c_ada", "faces": ["1_0"]}],
            }),
        );

        // All faces already assigned remotely: summary must still be initialized.
        let first = cluster(&store, std::slice::from_ref(&ada), &times([1]), |_| {}).unwrap();
        assert_eq!(first.newly_clustered_faces, 0);
        let (angle, count) = summary_direction_degrees(&store, "c_ada");
        assert_eq!(count, 1);
        assert!(angle.abs() < 1e-4, "expected ~0 deg, got {angle}");

        // Now add face 2 at 20 deg and re-cluster: summary must fold A (0 deg) + B (20 deg) = 10 deg, count 2.
        store.bulk_insert_faces(&[face_row(2, 20.0)]).unwrap();
        let second = cluster(&store, &[ada], &times([1, 2]), |_| {}).unwrap();
        assert_eq!(second.newly_clustered_faces, 1);
        assert_eq!(
            store
                .db()
                .get_cluster_id_for_face_id("2_0")
                .unwrap()
                .as_deref(),
            Some("c_ada")
        );
        let (angle, count) = summary_direction_degrees(&store, "c_ada");
        assert_eq!(count, 2);
        assert!((angle - 10.0).abs() < 1e-3, "expected ~10 deg, got {angle}");

        // Fresh store with seeded remote cluster AND unclustered joining face
        // in a single run: summary must reflect both faces (mean 10 deg, count 2).
        let (_dir2, fresh) = open_store();
        fresh
            .bulk_insert_faces(&[face_row(1, 0.0), face_row(2, 20.0)])
            .unwrap();
        let ada_fresh = synced_person(
            "p_ada",
            10,
            json!({
                "name": "Ada",
                "assigned": [{"id": "c_ada", "faces": ["1_0"]}],
            }),
        );
        let outcome = cluster(&fresh, &[ada_fresh], &times([1, 2]), |_| {}).unwrap();
        assert_eq!(outcome.newly_clustered_faces, 1);
        let (angle, count) = summary_direction_degrees(&fresh, "c_ada");
        assert_eq!(count, 2);
        assert!((angle - 10.0).abs() < 1e-3, "expected ~10 deg, got {angle}");
    }

    #[test]
    fn unusable_centroid_index_still_reports_committed_counts_and_progress() {
        let (_dir, store) = open_store();
        fs::create_dir(store.index_path(Index::ClusterCentroid)).unwrap();
        store
            .db()
            .set_meta("cluster_centroid.fill", "filled")
            .unwrap();
        store
            .bulk_insert_faces(&[face_row(1, 0.0), face_row(2, 1.0), face_row(3, 90.0)])
            .unwrap();

        let mut progress = Vec::new();
        let outcome = cluster(&store, &[], &times(1..=3), |p| progress.push(p)).unwrap();
        assert_eq!(outcome.total_faces, 3);
        assert_eq!(outcome.unclustered_faces, 3);
        assert_eq!(outcome.newly_clustered_faces, 3);
        assert_eq!(
            progress.last().copied(),
            Some(ClusterProgress {
                processed_faces: 3,
                total_faces: 3,
                clustered_faces: 3,
            })
        );
        assert_eq!(store.db().count_cluster_summaries().unwrap(), 2);
    }
}
