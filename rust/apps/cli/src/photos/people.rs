use std::{
    cmp::Reverse,
    collections::{BTreeSet, HashMap, HashSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use ente_core::Session;
use ente_photos::{
    people::{self, Person},
    similar_images::People,
};
use ente_photos_ml::{
    cluster::{self, MIN_UNNAMED_CLUSTER_FACES, SyncedPerson, UnnamedCluster},
    convert::JpegConverter,
    crop,
    select::IndexableFile,
    source,
};
use serde_json::{Map, Value};

use crate::{
    args::{ListArgs, Options, PeopleClustersArgs},
    core_db::{self, Db, OptionalExtension, SqliteResult, params},
    output::{self, ClusterView, PersonView, escape_controls, select},
};

use super::{ml, replica::Replica, upload::tools::InstalledTools};

const NO_CLUSTERS: &str = "No unnamed clusters on this device; run ente photos ml cluster or ente photos ml index to group new faces.";

pub const SCHEMA: &str = "
    CREATE TABLE photos_people_sync (id INTEGER PRIMARY KEY CHECK(id=1), cursor INTEGER NOT NULL);
    CREATE TABLE photos_people (id TEXT PRIMARY KEY, updated_at INTEGER NOT NULL, record TEXT NOT NULL);
";

struct Entry {
    id: String,
    updated_at: i64,
    name: Option<String>,
    person: Result<Person>,
}

pub fn forget(db: &mut Db) -> Result<()> {
    db.write(|tx| {
        tx.execute("DELETE FROM photos_people", [])?;
        tx.execute("DELETE FROM photos_people_sync", [])?;
        Ok(())
    })?;
    Ok(())
}

pub async fn sync(db: &mut Db, session: &Session, options: &Options) -> Result<()> {
    if options.offline {
        ensure!(
            cursor(db)?.is_some(),
            "no local people data; run the command online first"
        );
        return Ok(());
    }
    let synced_before = cursor(db)?;
    let mut since = synced_before.unwrap_or(0);
    loop {
        let page = people::diff(session, since).await?;
        db.write(|tx| {
            let mut delete = tx.prepare_cached("DELETE FROM photos_people WHERE id=?1")?;
            for id in &page.deleted {
                delete.execute([id])?;
            }
            let mut upsert = tx.prepare_cached(
                "INSERT INTO photos_people(id,updated_at,record) VALUES(?1,?2,?3)
                 ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at,record=excluded.record",
            )?;
            for person in &page.updated {
                upsert.execute(params![person.id, person.updated_at, person.data])?;
            }
            if synced_before.is_some() || !page.has_more {
                tx.execute(
                    "INSERT INTO photos_people_sync VALUES(1,?1) ON CONFLICT(id) DO UPDATE SET cursor=excluded.cursor",
                    [page.cursor],
                )?;
            }
            Ok(())
        })?;
        if !page.has_more {
            return Ok(());
        }
        since = page.cursor;
    }
}

pub fn list(
    replica: &Replica<'_>,
    album: Option<i64>,
    mut incomplete: bool,
    args: &ListArgs,
    as_json: bool,
) -> Result<()> {
    let library = replica.file_ids(album)?;
    let mut people = Vec::new();
    for entry in read(replica.db)? {
        match entry.person {
            Ok(person) => {
                let file_count = person
                    .file_ids()
                    .iter()
                    .filter(|id| library.contains(id))
                    .count();
                if file_count > 0 {
                    people.push(PersonView::new(entry.id, person, file_count));
                }
            }
            Err(error) => {
                eprintln!("person {}: {error:#}", escape_controls(&entry.id));
                incomplete = true;
            }
        }
    }
    people.sort_by(|a, b| {
        (Reverse(a.file_count), &a.name, &a.id).cmp(&(Reverse(b.file_count), &b.name, &b.id))
    });
    output::people(people.into_iter(), args, as_json)?;
    ensure!(!incomplete, "people list is incomplete");
    Ok(())
}

/// Lists the unnamed clusters of two or more faces, writing a crop of each
/// listed one with `--crop`.
pub async fn clusters(
    args: &PeopleClustersArgs,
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
    let people = synced(replica.db, &mut incomplete)?;
    let listed = cluster::unnamed_clusters(
        cache.store(),
        &people,
        MIN_UNNAMED_CLUSTER_FACES,
        Some(&scope),
    )
    .context("cannot list the unnamed clusters")?;
    let crops = match &args.crop {
        Some(directory) => {
            // Only the listed clusters are cropped.
            let shown = args.list.limit().map_or(listed.len(), |n| n as usize);
            let shown = &listed[..listed.len().min(shown)];
            let crops =
                write_crops(directory, shown, &people, cache, session, replica, &scope).await?;
            incomplete |= crops.iter().any(Option::is_none);
            Some(crops)
        }
        None => None,
    };
    let written = crops.iter().flatten().flatten().count();
    let mut crops = crops.map(Vec::into_iter);
    let views = listed.into_iter().map(|cluster| ClusterView {
        id: cluster.cluster_id,
        face_count: cluster.face_count,
        file_count: cluster.file_count,
        newest_file_id: cluster.newest_file_id.to_string(),
        crop: crops.as_mut().map(|crops| {
            crops
                .next()
                .flatten()
                .map(|path| path.to_string_lossy().into_owned())
        }),
    });
    output::clusters(views, &args.list, options.json, NO_CLUSTERS)?;
    if let Some(directory) = &args.crop {
        eprintln!(
            "Wrote {} to {}.",
            output::count(written, "face crop", "face crops"),
            directory.display()
        );
    }
    ensure!(!incomplete, "people clusters is incomplete");
    Ok(())
}

/// Writes the best face of each cluster to `directory`, returning where each
/// one went, or `None` when it could not be cropped.
async fn write_crops(
    directory: &Path,
    clusters: &[UnnamedCluster],
    people: &[SyncedPerson],
    cache: &ml::Cache,
    session: &Session,
    replica: &Replica<'_>,
    scope: &HashSet<i64>,
) -> Result<Vec<Option<PathBuf>>> {
    fs::create_dir_all(directory)
        .with_context(|| format!("cannot create {}", directory.display()))?;
    let assigned = cluster::assigned_face_ids(people);
    let mut faces = Vec::with_capacity(clusters.len());
    for cluster in clusters {
        let id = &cluster.cluster_id;
        let face = if !is_file_name(id) {
            eprintln!(
                "cluster {}: its ID can't be used as a file name",
                escape_controls(id)
            );
            None
        } else {
            let unnamed =
                |face_id: &str, file_id| scope.contains(&file_id) && !assigned.contains(face_id);
            match crop::best_face_for_cluster_where(cache.store(), id, unnamed) {
                Ok(face) => Some(face),
                Err(error) => {
                    eprintln!("cluster {}: {error}", escape_controls(id));
                    None
                }
            }
        };
        faces.push(face);
    }
    let ids: HashSet<i64> = faces.iter().flatten().map(|face| face.file_id).collect();
    let files: HashMap<i64, IndexableFile> = replica.files_with_ids(None, &ids, |rows| {
        let mut files = HashMap::new();
        for row in rows {
            let entry = row?;
            match entry.file {
                Ok(file) => {
                    files.insert(entry.id, IndexableFile::from(file));
                }
                Err(error) => eprintln!("file {}: {error:#}", entry.id),
            }
        }
        Ok(files)
    })?;
    let http = source::download_http()?;
    let converter: Arc<dyn JpegConverter> = Arc::new(InstalledTools::default());
    let mut written = Vec::with_capacity(clusters.len());
    for (cluster, face) in clusters.iter().zip(faces) {
        let id = escape_controls(&cluster.cluster_id);
        let Some(face) = face else {
            written.push(None);
            continue;
        };
        let Some(file) = files.get(&face.file_id) else {
            eprintln!("cluster {id}: file {} can't be read", face.file_id);
            written.push(None);
            continue;
        };
        match crop::crop_face(session, &http, file, &face, Some(converter.clone())).await {
            Ok(jpeg) => {
                let path = directory.join(format!("{}.jpg", cluster.cluster_id));
                replace(&path, &jpeg)?;
                written.push(Some(path));
            }
            Err(error) => {
                eprintln!(
                    "cluster {id}: cannot crop a face from file {}: {error}",
                    file.id
                );
                written.push(None);
            }
        }
    }
    Ok(written)
}

/// Writes `bytes` to `path` through a new file in the same directory, so
/// that an existing file or link there is replaced, never written through.
fn replace(path: &Path, bytes: &[u8]) -> Result<()> {
    let cannot = || format!("cannot write {}", path.display());
    let directory = path.parent().unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(directory).with_context(cannot)?;
    file.write_all(bytes).with_context(cannot)?;
    file.persist(path)
        .map_err(|error| error.error)
        .with_context(cannot)?;
    Ok(())
}

/// Whether `id` is safe as a file name on every platform.
fn is_file_name(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

pub fn file_ids(db: &Db, selector: &str) -> Result<BTreeSet<i64>> {
    let entries = read(db)?;
    let by_id = entries.iter().any(|entry| entry.id == selector);
    let matches = entries
        .into_iter()
        .filter(|entry| {
            if by_id {
                entry.id == selector
            } else {
                entry.name.as_deref() == Some(selector)
            }
        })
        .collect();
    let entry = select(matches, selector, "person", "Use an ID.", |entry| {
        (
            escape_controls(&entry.id),
            entry
                .name
                .clone()
                .unwrap_or_else(|| "unavailable".to_owned()),
        )
    })?;
    let person = entry
        .person
        .with_context(|| format!("person {}", escape_controls(&entry.id)))?;
    Ok(person.file_ids())
}

pub struct Record {
    pub id: String,
    pub updated_at: i64,
    pub person: Person,
}

pub fn by_file(db: &Db, incomplete: &mut bool) -> Result<People> {
    let records = records(db, incomplete)?;
    Ok(people::face_people(records.iter().map(Record::entry)))
}

pub fn records(db: &Db, incomplete: &mut bool) -> Result<Vec<Record>> {
    let mut records = Vec::new();
    for entry in read(db)? {
        match entry.person {
            Ok(person) => records.push(Record {
                id: entry.id,
                updated_at: entry.updated_at,
                person,
            }),
            Err(error) => {
                eprintln!("person {}: {error:#}", escape_controls(&entry.id));
                *incomplete = true;
            }
        }
    }
    Ok(records)
}

/// The people with the JSON they were synced with, which clustering updates.
pub fn synced(db: &Db, incomplete: &mut bool) -> Result<Vec<SyncedPerson>> {
    let mut people = Vec::new();
    for (id, updated_at, record) in rows(db)? {
        match SyncedPerson::new(id.clone(), updated_at, record) {
            Ok(person) => people.push(person),
            Err(error) => {
                eprintln!("person {}: {error:#}", escape_controls(&id));
                *incomplete = true;
            }
        }
    }
    Ok(people)
}

impl Record {
    pub fn entry(&self) -> (&str, i64, &Person) {
        (&self.id, self.updated_at, &self.person)
    }
}

fn rows(db: &Db) -> Result<Vec<(String, i64, String)>> {
    Ok(db.read(|db| {
        let mut statement =
            db.prepare("SELECT id,updated_at,record FROM photos_people ORDER BY id")?;
        Ok(statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .collect::<SqliteResult<_>>()?)
    })?)
}

fn read(db: &Db) -> Result<Vec<Entry>> {
    Ok(rows(db)?
        .into_iter()
        .map(|(id, updated_at, record)| {
            let person = Person::from_json(&record).map_err(anyhow::Error::from);
            let name = match &person {
                Ok(person) => Some(person.name.clone()),
                Err(_) => recorded_name(&record),
            };
            Entry {
                id,
                updated_at,
                name,
                person,
            }
        })
        .collect())
}

fn recorded_name(record: &str) -> Option<String> {
    match serde_json::from_str::<Map<String, Value>>(record)
        .ok()?
        .remove("name")
    {
        None | Some(Value::Null) => Some(String::new()),
        Some(Value::String(name)) => Some(name),
        Some(_) => None,
    }
}

fn cursor(db: &Db) -> core_db::Result<Option<i64>> {
    db.read(|db| {
        Ok(db
            .query_row(
                "SELECT cursor FROM photos_people_sync WHERE id=1",
                [],
                |r| r.get(0),
            )
            .optional()?)
    })
}
