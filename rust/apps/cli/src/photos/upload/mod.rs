mod ledger;
mod log;
mod progress;
mod scan;
mod tools;

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::{Context, Result, ensure};
use chrono::{Local, Utc};
use dialoguer::{Confirm, console::Term};
use ente_core::{Session, http::Http};
use ente_photos::{
    collections::{Collection, Kind as AlbumKind, Visibility},
    files::Kind,
};
use ente_photos_upload::{
    albums::{self, TargetAlbum},
    error::{Error, Fatal},
    existing::{ExistingFiles, SharedExistingFiles},
    favorites::{self, Favorites},
    kind::{Classification, MediaKind, classify},
    live::{Candidate, Cluster, cluster_live_photos},
    owning_folder,
    plan::{Mapping, plan_albums},
    takeout::SidecarSource,
    upload::{Destination, Item, MediaFile, Outcome, upload_item},
    video::VideoTools,
};
use tokio::{sync::watch, task::JoinSet};

use crate::{
    args::{Options, PhotosUploadArgs},
    core_db::Db,
    home::LockedAccountHome,
    logging,
    output::{
        self, SkipReason, UploadAlbumView, UploadCounts, UploadFailureView, UploadSkipView,
        UploadView, count,
    },
};

use super::replica::Replica;
pub use ledger::SCHEMA;
pub use log::Report;
use log::UploadLog;
use progress::{ItemProgress, Progress};
use scan::FoundFile;
use tools::InstalledTools;

/// Skipped files the plan lists on stderr.
const SKIPS_SHOWN: usize = 10;

/// A file planned for an album.
struct Planned {
    /// Index of the album in the plan.
    album: usize,
    file: FoundFile,
    /// Whether an earlier run uploaded it, not as half of a Live Photo, and
    /// it's still in the album.
    uploaded_alone: bool,
}

/// One upload: a file, or the two halves of a Live Photo.
struct Pending {
    /// Index of its album in the plan.
    album: usize,
    item: Item,
    files: Vec<FoundFile>,
}

impl Pending {
    fn path(&self) -> String {
        self.files[0].path.to_string_lossy().into_owned()
    }

    /// The paths of its files, for the log.
    fn paths(&self) -> String {
        let paths = self.files.iter().map(|file| file.path.to_string_lossy());
        output::escape_controls(&paths.collect::<Vec<_>>().join(" + "))
    }

    fn size(&self) -> u64 {
        self.files.iter().map(|file| file.size).sum()
    }
}

/// Why a run stopped with files left to upload.
#[derive(Clone, Copy)]
enum Stop {
    Interrupted,
    Fatal(Fatal),
}

impl Stop {
    fn name(self) -> &'static str {
        match self {
            Self::Interrupted => "interrupted",
            Self::Fatal(Fatal::SessionExpired) => "sessionExpired",
            Self::Fatal(Fatal::SubscriptionExpired) => "subscriptionExpired",
            Self::Fatal(Fatal::StorageFull) => "storageLimitExceeded",
        }
    }

    fn message(self) -> &'static str {
        match self {
            Self::Interrupted => "upload interrupted; the next run continues where it left off",
            Self::Fatal(Fatal::SessionExpired) => {
                "this login has ended; run ente account login --app photos, then upload again to continue"
            }
            Self::Fatal(Fatal::SubscriptionExpired) => {
                "your subscription has expired; renew it, then upload again to continue"
            }
            Self::Fatal(Fatal::StorageFull) => {
                "storage limit exceeded; free up space or upgrade your plan, then upload again to continue"
            }
        }
    }
}

pub fn validate(args: &PhotosUploadArgs, options: &Options) -> Result<()> {
    ensure!(
        !options.offline,
        "upload requires network access; remove --offline"
    );
    ensure!(
        args.dry_run || args.yes || options.can_prompt(),
        "upload requires confirmation; supply --yes when running without interactive prompts"
    );
    roots(args).map(drop)
}

/// The paths to upload, with links and relative parts resolved.
fn roots(args: &PhotosUploadArgs) -> Result<Vec<PathBuf>> {
    args.paths
        .iter()
        .map(|path| {
            fs::canonicalize(path).with_context(|| format!("cannot read {}", path.display()))
        })
        .collect()
}

/// Where an upload reports, from before the CLI logs in until the command
/// ends, so that the log records every way a run can end.
pub struct Started {
    report: Arc<Report>,
    _sink: logging::SinkGuard,
}

impl Started {
    /// Opens the `--log` file, if there is one, and starts the log.
    pub fn new(args: &PhotosUploadArgs) -> Result<Self> {
        let log = match &args.log {
            Some(path) => {
                check_log_path(path, args)?;
                Some(UploadLog::open(path)?)
            }
            None => None,
        };
        let report = Report::new(log);
        let sink = logging::add_sink(report.clone());
        report.log(&header(args));
        Ok(Self {
            report,
            _sink: sink,
        })
    }

    pub fn report(&self) -> Arc<Report> {
        self.report.clone()
    }

    /// Logs how the command ended.
    pub fn end(self, result: &Result<()>) {
        match result {
            Ok(()) => self.report.log("Finished."),
            Err(error) => self.report.log(&format!("Error: {error:#}")),
        }
    }
}

/// Refuses a log that would be written into a file an upload reads: a photo,
/// video or sidecar, or a file given to upload.
fn check_log_path(log: &Path, args: &PhotosUploadArgs) -> Result<()> {
    let target = fs::canonicalize(log).ok();
    let names = [Some(log), target.as_deref()]
        .into_iter()
        .flatten()
        .filter_map(|path| path.file_name()?.to_str());
    for name in names {
        ensure!(
            matches!(
                classify(name),
                Classification::NonMedia | Classification::Unsupported
            ),
            "{} is a photo, video or JSON file; choose another --log file, such as upload.log",
            log.display()
        );
    }
    if target.is_some() {
        let being_uploaded = roots(args)?
            .iter()
            .any(|root| same_file::is_same_file(log, root).unwrap_or(false));
        ensure!(
            !being_uploaded,
            "{} is being uploaded; choose another --log file, such as upload.log",
            log.display()
        );
        // Another name for the file could be in a folder being uploaded.
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            ensure!(
                fs::metadata(log).map_or(true, |file| !file.is_file() || file.nlink() == 1),
                "{} has other hard links; choose another --log file, such as upload.log",
                log.display()
            );
        }
    }
    Ok(())
}

/// The log's first lines for a run.
fn header(args: &PhotosUploadArgs) -> String {
    let paths = args.paths.iter().map(|path| path.to_string_lossy());
    let albums = match &args.album {
        Some(name) => format!("Album: {}", output::escape_controls(name)),
        None => "Albums: one per folder".into(),
    };
    format!(
        "Starting ente photos upload, CLI {}.\nPaths: {}\n{albums}; up to {} files at once.",
        env!("CARGO_PKG_VERSION"),
        output::escape_controls(&paths.collect::<Vec<_>>().join(", ")),
        args.jobs,
    )
}

pub async fn run(
    args: PhotosUploadArgs,
    session: Session,
    db: Db,
    home: LockedAccountHome,
    options: &Options,
    report: Arc<Report>,
) -> Result<()> {
    // Declared first so that the database closes before these locks go.
    let _storage_use = home.storage_use()?;
    let _uploads = (!args.dry_run).then(|| home.lock_uploads()).transpose()?;
    let mut db = db;

    report.both("Looking for photos and videos.");
    let scan = scan::scan(&roots(&args)?);
    let mapping = match &args.album {
        Some(name) => Mapping::Single(name),
        None => Mapping::Folders {
            album_names: &scan.album_names,
            sidecars: &scan.sidecars,
            archives: &scan.archives,
        },
    };
    let planned = plan_albums(scan.files, mapping);
    let mut replica = Replica::new(&mut db, session.user_id);
    // Another upload may have created albums since the last sync, before this
    // one got the lock.
    replica.sync_collections(&session).await?;
    let collections = visible_albums(&replica)?;
    if !planned.is_empty() {
        report.both("Checking what is already on Ente.");
        replica.sync_files(&session, &collections).await?;
    }
    let targets: Vec<Option<i64>> = planned
        .iter()
        .map(|album| albums::find(&album.name, &collections, session.user_id).map(|c| c.id))
        .collect();
    let favorites_album = favorites::find(&collections, session.user_id);
    let favorites_id = favorites_album.map(|album| album.id);
    let indexed: Vec<Option<i64>> = targets.iter().copied().chain([favorites_id]).collect();
    let (existing, members) = index_files(&replica, &collections, &indexed, session.user_id)?;
    let favorite_files = members
        .keys()
        .filter(|(album, _)| Some(*album) == favorites_id)
        .map(|&(_, file)| file);
    let favorites = Arc::new(Favorites::new(favorites_album, favorite_files));

    let mut view = UploadView {
        dry_run: args.dry_run,
        complete: false,
        stopped: None,
        albums: Vec::with_capacity(planned.len()),
        files: UploadCounts::default(),
        skipped: scan.skipped,
        hidden: scan.hidden,
        links: scan.links,
        failures: scan.failures,
        to_favorite: 0,
        to_archive: 0,
    };
    let mut files = Vec::new();
    for (index, (album, target)) in planned.into_iter().zip(&targets).enumerate() {
        let live_photos = match target {
            Some(id) => take_unchanged(index, album.items, *id, &members, &db, &mut files)?,
            None => {
                files.extend(album.items.into_iter().map(|file| Planned {
                    album: index,
                    file,
                    uploaded_alone: false,
                }));
                0
            }
        };
        view.albums.push(UploadAlbumView {
            id: target.map(|id| id.to_string()),
            name: album.name,
            new: target.is_none(),
            files: live_photos,
            completed: live_photos,
        });
    }
    // The database is only used to record uploads from here on, so other
    // commands for this account don't have to wait for the upload.
    drop(home);

    let installed = Arc::new(InstalledTools::default());
    let missing = if files.iter().all(|planned| planned.uploaded_alone) {
        Vec::new()
    } else {
        installed.missing()
    };
    let tools = (missing.len() < 2).then(|| installed.clone() as Arc<dyn VideoTools>);
    let (unchanged, mut pending) = pair(files, &scan.sidecars, tools.as_deref(), args.jobs);
    take_unreadable(&mut pending, &mut view.failures);
    for album in unchanged {
        view.albums[album].files += 1;
        view.albums[album].completed += 1;
    }
    for upload in &pending {
        view.albums[upload.album].files += 1;
    }
    // A file planned for several albums is uploaded once.
    let unique = |wanted: fn(&Item) -> bool| {
        let paths = pending.iter().filter(|upload| wanted(&upload.item));
        let paths: HashSet<_> = paths.map(|upload| &upload.item.main().path).collect();
        paths.len()
    };
    view.to_favorite = unique(Item::favorited);
    view.to_archive = unique(Item::archived);
    view.files.unchanged = view.albums.iter().map(|album| album.completed).sum();
    view.files.remaining = pending.len();
    view.files.total = view.files.unchanged + pending.len();
    view.files.failed = view.failures.len();

    output::upload_plan(&mut std::io::stderr().lock(), &view, SKIPS_SHOWN)?;
    if report.logging() {
        let mut plan = Vec::new();
        output::upload_plan(&mut plan, &view, usize::MAX)?;
        report.log(&String::from_utf8_lossy(&plan));
    }
    if let Some(warning) = missing_tools_warning(&missing, &pending) {
        report.both(&warning);
    }

    let mut stopped = None;
    if !args.dry_run && !pending.is_empty() {
        if !args.yes {
            let albums = view.albums.iter().filter(|a| a.completed < a.files);
            ensure!(
                Confirm::new()
                    .with_prompt(format!(
                        "Upload {} to {}?",
                        count(pending.len(), "file", "files"),
                        count(albums.count(), "album", "albums"),
                    ))
                    .default(false)
                    .interact_on(&Term::stderr())?,
                "cancelled"
            );
        }
        let uploader = Uploader {
            session: Arc::new(session),
            storage: Arc::new(Http::for_uploads()?),
            existing: Arc::new(SharedExistingFiles::new(existing)),
            favorites: favorites.clone(),
            tools,
            installed,
            collections,
            jobs: args.jobs.get(),
            report: report.clone(),
        };
        let run = uploader.run(pending, &mut db, &mut view).await;
        if let Some(progress) = report.progress() {
            progress.finish();
        }
        stopped = run?;
        view.files.favorited = favorites.added();
    }

    view.stopped = stopped.map(Stop::name);
    view.complete = view.files.failed == 0 && view.files.remaining == 0;
    if report.logging() {
        let mut summary = Vec::new();
        output::upload_summary(&mut summary, &view)?;
        report.log(&String::from_utf8_lossy(&summary));
    }
    output::upload(&view, options.json)?;
    if let Some(stop) = stopped {
        anyhow::bail!(stop.message());
    }
    ensure!(
        view.files.failed == 0 && (view.complete || view.dry_run),
        "upload is incomplete"
    );
    Ok(())
}

/// Every album that isn't hidden. As on Ente Desktop, hidden albums are not
/// uploaded to, and copies that are only in them don't count.
fn visible_albums(replica: &Replica<'_>) -> Result<Vec<Collection>> {
    replica.collections(None, None, |rows| {
        let mut albums = Vec::new();
        for entry in rows {
            let entry = entry?;
            match entry.value {
                Ok(album) => {
                    if !matches!(album.visibility, Visibility::Hidden)
                        && album.kind != AlbumKind::DefaultHidden
                    {
                        albums.push(album);
                    }
                }
                Err(error) => eprintln!("album {}: {error:#}", entry.id),
            }
        }
        Ok(albums)
    })
}

/// The files in the albums being uploaded to, by album and file ID.
type Members = HashMap<(i64, i64), Kind>;

fn index_files(
    replica: &Replica<'_>,
    collections: &[Collection],
    targets: &[Option<i64>],
    user_id: i64,
) -> Result<(ExistingFiles, Members)> {
    let targets: HashSet<i64> = targets.iter().flatten().copied().collect();
    let mut existing = ExistingFiles::new(user_id);
    let mut members = Members::new();
    for album in collections {
        replica.files(Some(album.id), None, None, |rows| {
            for entry in rows {
                let entry = entry?;
                let kind = match &entry.file {
                    Ok(file) => {
                        existing.insert(album.id, file);
                        file.kind
                    }
                    Err(_) => Kind::Unknown,
                };
                if targets.contains(&album.id) {
                    members.insert((album.id, entry.id), kind);
                }
            }
            Ok(())
        })?;
    }
    Ok((existing, members))
}

/// Adds the files planned for an album that's already on Ente to `planned`,
/// except for the Live Photos an earlier run uploaded that are still in the
/// album. Returns how many of those there are.
fn take_unchanged(
    album: usize,
    files: Vec<FoundFile>,
    album_id: i64,
    members: &Members,
    db: &Db,
    planned: &mut Vec<Planned>,
) -> Result<usize> {
    let mut uploaded = Vec::with_capacity(files.len());
    // Halves of Live Photos found, by folder and file ID.
    let mut halves: HashMap<(PathBuf, i64), HashSet<MediaKind>> = HashMap::new();
    for file in &files {
        let member = ledger::find(db, file, album_id)?
            .and_then(|id| members.get(&(album_id, id)).map(|&kind| (id, kind)));
        if let Some((id, Kind::LivePhoto)) = member {
            halves
                .entry((owning_folder(&file.path).to_owned(), id))
                .or_default()
                .insert(file.kind);
        }
        uploaded.push(member);
    }
    let mut live_photos = 0;
    for (file, member) in files.into_iter().zip(uploaded) {
        if let Some((id, Kind::LivePhoto)) = member {
            // When one half changed or is gone, the other one has to be
            // looked at again.
            let folder = owning_folder(&file.path).to_owned();
            if halves
                .get(&(folder, id))
                .is_some_and(|kinds| kinds.len() == 2)
            {
                live_photos += usize::from(file.kind == MediaKind::Image);
                continue;
            }
        }
        planned.push(Planned {
            album,
            file,
            uploaded_alone: member.is_some_and(|(_, kind)| kind != Kind::LivePhoto),
        });
    }
    Ok(live_photos)
}

/// Moves the uploads whose files can't be opened to `failures`, so that a dry
/// run reports them too.
fn take_unreadable(pending: &mut VecDeque<Pending>, failures: &mut Vec<UploadFailureView>) {
    pending.retain(|upload| {
        let failure = upload.files.iter().find_map(|file| {
            let error = fs::File::open(&file.path).err()?;
            Some(UploadFailureView {
                path: file.path.to_string_lossy().into_owned(),
                reason: format!("cannot read: {error}"),
            })
        });
        let readable = failure.is_none();
        failures.extend(failure);
        readable
    });
}

/// Pairs Live Photos among `files`. Returns the albums of files that need no
/// upload, once for each, and the uploads.
fn pair(
    files: Vec<Planned>,
    sidecars: &ente_photos_upload::takeout::Sidecars,
    tools: Option<&dyn VideoTools>,
    jobs: NonZeroUsize,
) -> (Vec<usize>, VecDeque<Pending>) {
    let media: Vec<MediaFile> = files
        .iter()
        .map(|Planned { file, .. }| MediaFile {
            path: file.path.clone(),
            sidecar: sidecars.find(&file.path).cloned(),
        })
        .collect();
    let candidates: Vec<Candidate<'_>> = files
        .iter()
        .zip(&media)
        .map(|(planned, media)| Candidate {
            album: planned.album,
            path: &planned.file.path,
            size: planned.file.size,
            // immich-go, unlike Takeout, writes a sidecar for both halves.
            has_sidecar: media
                .sidecar
                .as_ref()
                .is_some_and(|sidecar| sidecar.source == SidecarSource::Takeout),
            uploaded_alone: planned.uploaded_alone,
        })
        .collect();

    // Reading the times takes a while in a large library, so find out which
    // ones are needed and read those in parallel.
    let mut needed = Vec::new();
    cluster_live_photos(&candidates, |index| {
        needed.push(index);
        None
    });
    let times = creation_times(&media, &needed, tools, jobs);
    let clusters = cluster_live_photos(&candidates, |index| {
        times
            .get(&index)
            .copied()
            .unwrap_or_else(|| media[index].creation_time(tools, &Local))
    });

    let mut files: Vec<_> = files.into_iter().zip(media).map(Some).collect();
    let mut unchanged = Vec::new();
    let mut pending = VecDeque::with_capacity(clusters.len());
    for cluster in clusters {
        match cluster {
            Cluster::Single(index) => {
                let Some((planned, media)) = files[index].take() else {
                    continue;
                };
                if planned.uploaded_alone {
                    unchanged.push(planned.album);
                    continue;
                }
                pending.push_back(Pending {
                    album: planned.album,
                    item: Item::File(media),
                    files: vec![planned.file],
                });
            }
            Cluster::LivePhoto { image, video } => {
                let (Some((planned, image)), Some((other, video))) =
                    (files[image].take(), files[video].take())
                else {
                    continue;
                };
                pending.push_back(Pending {
                    album: planned.album,
                    item: Item::LivePhoto { image, video },
                    files: vec![planned.file, other.file],
                });
            }
        }
    }
    (unchanged, pending)
}

fn creation_times(
    media: &[MediaFile],
    needed: &[usize],
    tools: Option<&dyn VideoTools>,
    jobs: NonZeroUsize,
) -> HashMap<usize, Option<i64>> {
    let next = AtomicUsize::new(0);
    let times = Mutex::new(HashMap::with_capacity(needed.len()));
    std::thread::scope(|scope| {
        for _ in 0..jobs.get().min(needed.len()) {
            scope.spawn(|| {
                while let Some(&index) = needed.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let time = media[index].creation_time(tools, &Local);
                    times
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(index, time);
                }
            });
        }
    });
    times.into_inner().unwrap_or_else(PoisonError::into_inner)
}

fn missing_tools_warning(missing: &[&str], pending: &VecDeque<Pending>) -> Option<String> {
    let videos = pending
        .iter()
        .filter(|upload| upload.files.iter().all(|f| f.kind == MediaKind::Video))
        .count();
    if missing.is_empty() || videos == 0 {
        return None;
    }
    let mut effects = Vec::new();
    if missing.contains(&"ffmpeg") {
        effects.push("a placeholder thumbnail");
    }
    if missing.contains(&"ffprobe") {
        effects.push("no duration, recorded date or location");
    }
    Some(format!(
        "Warning: {} not found on PATH. {} will get {}.{} Install ffmpeg to avoid this.",
        missing.join(" and "),
        count(videos, "video", "videos"),
        effects.join(" and "),
        if missing.contains(&"ffprobe") {
            " Most Live Photos will be uploaded as separate photos and videos."
        } else {
            ""
        },
    ))
}

struct Uploader {
    session: Arc<Session>,
    storage: Arc<Http>,
    existing: Arc<SharedExistingFiles>,
    favorites: Arc<Favorites>,
    tools: Option<Arc<dyn VideoTools>>,
    /// What `tools` runs, to stop it when the command is stopped right away.
    installed: Arc<InstalledTools>,
    collections: Vec<Collection>,
    jobs: usize,
    report: Arc<Report>,
}

type Finished = (Pending, i64, Result<Outcome, Fatal>, ItemProgress);

impl Uploader {
    /// Uploads `pending`, counting results in `view`, until everything was
    /// tried or something stops the run.
    async fn run(
        &self,
        mut pending: VecDeque<Pending>,
        db: &mut Db,
        view: &mut UploadView,
    ) -> Result<Option<Stop>> {
        let bytes = pending.iter().map(Pending::size).sum();
        let progress = Arc::new(Progress::new(pending.len(), bytes));
        let progress = self.report.show(progress);
        let (send_interrupt, mut interrupt) = watch::channel(false);
        let installed = self.installed.clone();
        let report = self.report.clone();
        let signals = tokio::spawn(async move {
            while tokio::signal::ctrl_c().await.is_ok() {
                if send_interrupt.send_replace(true) {
                    installed.stop();
                    if let Some(progress) = report.progress() {
                        progress.finish();
                    }
                    report.both(&format!("Error: {}", Stop::Interrupted.message()));
                    std::process::exit(1);
                }
                report.both(
                    "Stopping once the files being uploaded are done; press Ctrl-C again to stop now.",
                );
            }
        });

        let mut target: Option<(usize, Arc<TargetAlbum>)> = None;
        let mut uploads: JoinSet<Finished> = JoinSet::new();
        let mut stopped = None;
        loop {
            while stopped.is_none() && uploads.len() < self.jobs {
                if *interrupt.borrow() {
                    stopped = Some(Stop::Interrupted);
                    break;
                }
                let Some(index) = pending.front().map(|upload| upload.album) else {
                    break;
                };
                // Uploads come album by album; each album is created when its
                // turn comes, so stopping early leaves no empty ones behind.
                let album = match &target {
                    Some((current, album)) if *current == index => album.clone(),
                    _ => match self.album(&view.albums[index].name).await {
                        Ok(album) => {
                            let album = Arc::new(album);
                            view.albums[index].id = Some(album.id.to_string());
                            target = Some((index, album.clone()));
                            album
                        }
                        Err(Error::Fatal(fatal)) => {
                            stopped = Some(Stop::Fatal(fatal));
                            break;
                        }
                        Err(error) => {
                            let reason = format!(
                                "cannot create the album: {:#}",
                                anyhow::Error::from(error)
                            );
                            while let Some(upload) = pending.pop_front_if(|u| u.album == index) {
                                progress.item(upload.size()).finished(false);
                                fail(view, &self.report, &upload, reason.clone());
                            }
                            continue;
                        }
                    },
                };
                if let Some(upload) = pending.pop_front() {
                    let item = progress.item(upload.size());
                    self.start(&mut uploads, upload, album, item);
                }
            }
            tokio::select! {
                finished = uploads.join_next() => {
                    let Some(finished) = finished else { break };
                    let (upload, album_id, outcome, item) =
                        finished.context("upload task failed")?;
                    match outcome {
                        Ok(outcome) => {
                            let on_ente = settle(db, view, &self.report, &upload, album_id, outcome);
                            item.finished(on_ente);
                        }
                        Err(fatal) => {
                            stopped.get_or_insert(Stop::Fatal(fatal));
                        }
                    }
                }
                Ok(()) = interrupt.changed(), if stopped.is_none() => {
                    stopped = Some(Stop::Interrupted);
                }
            }
        }
        signals.abort();
        // An interruption after the last file changes nothing.
        Ok(stopped.filter(|_| view.files.remaining > 0))
    }

    async fn album(&self, name: &str) -> Result<TargetAlbum, Error> {
        albums::find_or_create(&self.session, name, &self.collections).await
    }

    fn start(
        &self,
        uploads: &mut JoinSet<Finished>,
        upload: Pending,
        album: Arc<TargetAlbum>,
        progress: ItemProgress,
    ) {
        let (session, storage) = (self.session.clone(), self.storage.clone());
        let (existing, tools) = (self.existing.clone(), self.tools.clone());
        let favorites = self.favorites.clone();
        uploads.spawn(async move {
            let item = upload.item.clone();
            let sent = |sent, of| progress.sent(sent, of);
            let to = Destination {
                album: &album,
                favorites: Some(&favorites),
                progress: Some(&sent),
            };
            let outcome = upload_item(&session, &storage, item, to, &existing, tools, Local).await;
            (upload, album.id, outcome, progress)
        });
    }
}

/// Counts and logs what became of `upload`, and records it when it's in the
/// album, and in Favorites if it's a favourite. Returns whether it's in the
/// album.
fn settle(
    db: &mut Db,
    view: &mut UploadView,
    report: &Report,
    upload: &Pending,
    album_id: i64,
    outcome: Outcome,
) -> bool {
    let files = &mut view.files;
    let archived = usize::from(upload.item.archived());
    let album = output::escape_controls(&view.albums[upload.album].name);
    let paths = upload.paths();
    let (file_id, line) = match outcome {
        Outcome::Uploaded { file_id } => {
            files.uploaded += 1;
            files.archived += archived;
            let line = format!("Uploaded {paths} to \"{album}\" as file {file_id}.");
            (file_id, line)
        }
        Outcome::UploadedWithStaticThumbnail { file_id } => {
            files.uploaded += 1;
            files.placeholder_thumbnails += 1;
            files.archived += archived;
            let line = format!(
                "Uploaded {paths} to \"{album}\" as file {file_id}, with a placeholder thumbnail."
            );
            (file_id, line)
        }
        Outcome::AlreadyUploaded { file_id } => {
            files.already_uploaded += 1;
            let line = format!("Already uploaded {paths} to \"{album}\" as file {file_id}.");
            (file_id, line)
        }
        Outcome::AddedToAlbum { file_id } => {
            files.added_to_album += 1;
            let line =
                format!("Added {paths} to \"{album}\" from another album as file {file_id}.");
            (file_id, line)
        }
        Outcome::Unsupported => return skip(view, report, upload, SkipReason::Unsupported),
        Outcome::ZeroSize => return skip(view, report, upload, SkipReason::Empty),
        Outcome::TooLarge => return skip(view, report, upload, SkipReason::TooLarge),
        Outcome::LargerThanAvailableStorage => {
            return fail(
                view,
                report,
                upload,
                "larger than your available storage".into(),
            );
        }
        Outcome::Blocked => {
            let reason = "something on your network, such as a proxy, hides the storage server's response headers";
            return fail(view, report, upload, reason.into());
        }
        Outcome::Failed(error) => {
            let reason = format!("{:#}", anyhow::Error::from(error));
            return fail(view, report, upload, reason);
        }
        // Not recorded, so the next run tries again. It's on Ente all the
        // same.
        Outcome::NotAddedToFavorites { file_id, error } => {
            let error = anyhow::Error::from(error);
            let reason = format!(
                "uploaded to \"{album}\" as file {file_id}, but could not be added to Favorites: {error:#}"
            );
            fail(view, report, upload, reason);
            return true;
        }
    };
    report.log(&line);
    files.remaining -= 1;
    view.albums[upload.album].completed += 1;
    let now = Utc::now().timestamp_micros();
    // Without the record the next run reads the file again, and finds it on
    // Ente.
    if let Err(error) = ledger::record(db, &upload.files, album_id, file_id, now) {
        report.both(&format!(
            "cannot record the upload of {}; the next run checks it again: {error}",
            output::escape_controls(&upload.path())
        ));
    }
    true
}

fn skip(view: &mut UploadView, report: &Report, upload: &Pending, reason: SkipReason) -> bool {
    report.log(&format!("Skipped {}: {}.", upload.paths(), reason.label()));
    view.files.remaining -= 1;
    view.skipped.push(UploadSkipView {
        path: upload.path(),
        reason,
    });
    false
}

fn fail(view: &mut UploadView, report: &Report, upload: &Pending, reason: String) -> bool {
    report.log(&format!("Failed {}: {reason}", upload.paths()));
    let failure = UploadFailureView {
        path: upload.path(),
        reason,
    };
    report.eprintln(&output::upload_failure(&failure));
    view.files.remaining -= 1;
    view.files.failed += 1;
    view.failures.push(failure);
    false
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use ente_core::{
        crypto::{Key, SecretKey},
        http::ApiConfig,
    };
    use ente_photos_upload::takeout::{Sidecar, Sidecars};
    use mockito::{Matcher, Server};
    use serde_json::json;

    use super::*;
    use crate::core_db::Connection;

    const USER: i64 = 7;

    fn database() -> Db {
        let mut db = Db::new(Connection::open_in_memory().unwrap());
        db.migrate(&[SCHEMA]).unwrap();
        db
    }

    fn found(path: &str, kind: MediaKind) -> FoundFile {
        FoundFile {
            path: path.into(),
            kind,
            size: 1,
            modified: Some(1),
        }
    }

    fn paths(files: &[FoundFile]) -> Vec<String> {
        let path = |file: &FoundFile| file.path.to_str().unwrap().to_owned();
        files.iter().map(path).collect()
    }

    /// What's uploaded from `files`, already recorded ones included, in the
    /// first album, and how many need no upload.
    fn plan(db: &Db, members: &Members, files: Vec<FoundFile>) -> (usize, Vec<Vec<String>>) {
        let mut planned = Vec::new();
        let live_photos = take_unchanged(0, files, 1, members, db, &mut planned).unwrap();
        let (unchanged, pending) = pair(planned, &sidecars(), None, NonZeroUsize::MIN);
        let uploads = pending.iter().map(|upload| paths(&upload.files)).collect();
        (live_photos + unchanged.len(), uploads)
    }

    /// For the images, which pairs them with videos that have none.
    fn sidecars() -> Sidecars {
        let mut sidecars = Sidecars::new();
        for name in ["live", "half", "alone"] {
            let path = format!("/a/{name}.heic.json");
            sidecars.insert(Path::new(&path), Sidecar::default());
        }
        sidecars
    }

    #[test]
    fn unchanged_files_still_in_the_album_are_not_uploaded() {
        let mut db = database();
        let image = |path| found(path, MediaKind::Image);
        let video = |path| found(path, MediaKind::Video);
        for (id, files) in [
            (10, vec![image("/a/kept.jpg")]),
            (11, vec![image("/a/deleted.jpg")]),
            (12, vec![image("/a/live.heic"), video("/a/live.mov")]),
            (13, vec![image("/a/half.heic"), video("/a/half.mov")]),
            (14, vec![image("/a/alone.heic")]),
        ] {
            ledger::record(&mut db, &files, 1, id, 0).unwrap();
        }
        let members = Members::from([
            ((1, 10), Kind::Image),
            ((2, 11), Kind::Image),
            ((1, 12), Kind::LivePhoto),
            ((1, 13), Kind::LivePhoto),
            ((1, 14), Kind::Image),
            ((1, 15), Kind::Video),
        ]);
        let mut changed = video("/a/half.mov");
        changed.size = 2;
        let files = || vec![image("/a/alone.heic"), video("/a/alone.mov")];
        let mut all = vec![
            image("/a/kept.jpg"),
            image("/a/deleted.jpg"),
            image("/a/live.heic"),
            video("/a/live.mov"),
            image("/a/half.heic"),
            changed,
        ];
        all.extend(files());

        let (unchanged, uploads) = plan(&db, &members, all);

        // The kept photo and the Live Photo.
        assert_eq!(unchanged, 2);
        assert_eq!(
            uploads,
            [
                // Its video is new.
                vec!["/a/alone.heic", "/a/alone.mov"],
                vec!["/a/deleted.jpg"],
                vec!["/a/half.heic", "/a/half.mov"],
            ]
        );

        // Halves that were both uploaded alone stay that way.
        ledger::record(&mut db, &[video("/a/alone.mov")], 1, 15, 0).unwrap();
        assert_eq!(plan(&db, &members, files()), (2, Vec::new()));
    }

    #[test]
    fn immich_go_halves_need_close_dates_to_pair() {
        const DAY: i64 = 24 * 60 * 60 * 1_000_000;
        let planned = |path: &str, kind| Planned {
            album: 0,
            file: found(path, kind),
            uploaded_alone: false,
        };
        for (source, video_time, pairs) in [
            (SidecarSource::ImmichGo, 2 * DAY, false),
            (SidecarSource::ImmichGo, DAY / 2, true),
            // Takeout leaves out the video's sidecar, so its date is unknown.
            (SidecarSource::Takeout, 2 * DAY, true),
        ] {
            let mut sidecars = Sidecars::new();
            let sidecar = |creation_time| Sidecar {
                source,
                creation_time: Some(creation_time),
                ..Sidecar::default()
            };
            sidecars.insert(Path::new("/a/IMG_1.heic.JSON"), sidecar(DAY));
            if source == SidecarSource::ImmichGo {
                sidecars.insert(Path::new("/a/IMG_1.mov.JSON"), sidecar(video_time));
            }
            let files = vec![
                planned("/a/IMG_1.heic", MediaKind::Image),
                planned("/a/IMG_1.mov", MediaKind::Video),
            ];
            let (_, pending) = pair(files, &sidecars, None, NonZeroUsize::MIN);
            assert_eq!(pending.len() == 1, pairs, "{source:?} {video_time}");
        }
    }

    #[test]
    fn files_that_cannot_be_opened_are_reported_before_the_upload() {
        let folder = tempfile::tempdir().unwrap();
        let path = |name: &str| folder.path().join(name).to_str().unwrap().to_owned();
        for name in ["new.jpg", "live.mov"] {
            fs::write(path(name), name).unwrap();
        }
        let planned = |name, kind, uploaded_alone| Planned {
            album: 0,
            file: found(&path(name), kind),
            uploaded_alone,
        };
        let mut sidecars = Sidecars::new();
        sidecars.insert(Path::new(&path("live.heic.json")), Sidecar::default());
        let files = vec![
            planned("new.jpg", MediaKind::Image, false),
            planned("missing.jpg", MediaKind::Image, false),
            // Not uploaded, so it doesn't have to be readable.
            planned("uploaded.jpg", MediaKind::Image, true),
            // Uploaded before, but needed again for its new video.
            planned("live.heic", MediaKind::Image, true),
            planned("live.mov", MediaKind::Video, false),
        ];
        let (unchanged, mut pending) = pair(files, &sidecars, None, NonZeroUsize::MIN);
        let mut failures = Vec::new();

        take_unreadable(&mut pending, &mut failures);

        assert_eq!(unchanged, [0]);
        let uploads: Vec<_> = pending.iter().map(|upload| paths(&upload.files)).collect();
        assert_eq!(uploads, [[path("new.jpg")]]);
        let failed: Vec<_> = failures.iter().map(|f| f.path.clone()).collect();
        assert_eq!(failed, [path("live.heic"), path("missing.jpg")]);
        assert!(failures[0].reason.starts_with("cannot read: "));
    }

    struct Run {
        stopped: Option<Stop>,
        view: UploadView,
        db: Db,
        files: Vec<PathBuf>,
        /// What the run wrote to its log, without the times.
        log: Vec<String>,
        _folder: tempfile::TempDir,
    }

    /// Uploads one file to each of two new albums, one at a time.
    async fn upload_two_albums(server: &Server) -> Run {
        let folder = tempfile::tempdir().unwrap();
        let names = ["One", "Two"];
        let mut pending = VecDeque::new();
        for (album, name) in names.iter().enumerate() {
            let path = folder.path().join(format!("{name}.mp4"));
            fs::write(&path, name).unwrap();
            let item = Item::File(MediaFile {
                path: path.clone(),
                sidecar: None,
            });
            let mut file = found("", MediaKind::Video);
            file.path = path;
            pending.push_back(Pending {
                album,
                item,
                files: vec![file],
            });
        }
        let key = || Key::from_bytes([1; 32]);
        let secret = SecretKey::try_from_slice(&[0; 32]).unwrap();
        let config = ApiConfig::new(server.url());
        let uploader = Uploader {
            session: Arc::new(Session::new(config, USER, key(), key(), secret, None).unwrap()),
            storage: Arc::new(Http::for_uploads().unwrap()),
            existing: Arc::new(SharedExistingFiles::new(ExistingFiles::new(USER))),
            favorites: Arc::new(Favorites::new(None, [])),
            tools: None,
            installed: Arc::default(),
            collections: Vec::new(),
            jobs: 1,
            report: Report::new(Some(UploadLog::open(&folder.path().join("log")).unwrap())),
        };
        let mut view = UploadView {
            dry_run: false,
            complete: false,
            stopped: None,
            albums: names
                .map(|name| UploadAlbumView {
                    id: None,
                    name: name.into(),
                    new: true,
                    files: 1,
                    completed: 0,
                })
                .into(),
            files: UploadCounts {
                total: 2,
                remaining: 2,
                ..UploadCounts::default()
            },
            skipped: Vec::new(),
            hidden: 0,
            links: 0,
            failures: Vec::new(),
            to_favorite: 0,
            to_archive: 0,
        };
        let files = pending.iter().map(|u| u.files[0].path.clone()).collect();
        let mut db = database();
        let stopped = uploader.run(pending, &mut db, &mut view).await.unwrap();
        let log = fs::read_to_string(folder.path().join("log")).unwrap();
        // `2026-12-20 14:03:11 `
        let log = log.lines().map(|line| line[20..].to_owned()).collect();
        Run {
            stopped,
            view,
            db,
            files,
            log,
            _folder: folder,
        }
    }

    fn created_album(id: i64) -> String {
        json!({"collection": {
            "id": id, "owner": {"id": USER}, "encryptedKey": "", "type": "album", "updationTime": 1
        }})
        .to_string()
    }

    #[tokio::test]
    async fn failed_albums_fail_their_files_and_the_rest_is_uploaded_and_recorded() {
        let mut server = Server::new_async().await;
        let url = json!({"url": format!("{}/bucket", server.url()), "objectKey": "key"});
        let mocks = [
            // Used up by the first album.
            server
                .mock("POST", "/collections")
                .with_status(403)
                .create_async()
                .await,
            server
                .mock("POST", "/collections")
                .with_body(created_album(5))
                .create_async()
                .await,
            server
                .mock("POST", "/files/upload-url")
                .with_body(url.to_string())
                .expect(2)
                .create_async()
                .await,
            server.mock("PUT", "/bucket").expect(2).create_async().await,
            server
                .mock("POST", "/files")
                .match_body(Matcher::PartialJson(json!({"collectionID": 5})))
                .with_body(json!({"id": 50}).to_string())
                .create_async()
                .await,
        ];

        let run = upload_two_albums(&server).await;

        for mock in &mocks {
            mock.assert_async().await;
        }
        assert!(run.stopped.is_none());
        let files = &run.view.files;
        assert_eq!((files.uploaded, files.failed, files.remaining), (1, 1, 0));
        assert_eq!(files.placeholder_thumbnails, 1);
        assert!(run.view.failures[0].path.ends_with("One.mp4"));
        assert!(
            run.view.failures[0]
                .reason
                .starts_with("cannot create the album")
        );
        assert_eq!(run.view.albums[0].id, None);
        assert_eq!(run.view.albums[1].id.as_deref(), Some("5"));
        assert_eq!(run.view.albums[1].completed, 1);
        let mut uploaded = found("", MediaKind::Video);
        uploaded.path = run.files[1].clone();
        assert_eq!(ledger::find(&run.db, &uploaded, 5).unwrap(), Some(50));
        let [one, two] = [0, 1].map(|index| run.files[index].display().to_string());
        assert_eq!(
            run.log,
            [
                format!("Failed {one}: {}", run.view.failures[0].reason),
                format!("Uploaded {two} to \"Two\" as file 50, with a placeholder thumbnail."),
            ]
        );
    }

    #[tokio::test]
    async fn account_errors_stop_the_run() {
        let mut server = Server::new_async().await;
        let albums = server
            .mock("POST", "/collections")
            .with_body(created_album(5))
            .expect(1)
            .create_async()
            .await;
        server
            .mock("POST", "/files/upload-url")
            .with_status(426)
            .create_async()
            .await;

        let run = upload_two_albums(&server).await;

        // The second album isn't created.
        albums.assert_async().await;
        assert_eq!(run.stopped.map(Stop::name), Some("storageLimitExceeded"));
        assert_eq!((run.view.files.failed, run.view.files.remaining), (0, 2));
    }
}
