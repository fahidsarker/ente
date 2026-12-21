//! `ente photos ml index`: indexes the files you own for faces and CLIP the
//! way Ente Desktop does, saves the results to the account, then clusters
//! faces and adds new faces to the named people.

mod convert;
mod progress;

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::Arc,
};

use anyhow::{Context, Result, bail, ensure};
use chrono::Utc;
use ente_core::{Session, http::Http};
use ente_photos::{ml_consent, ml_data};
use ente_photos_ml::{
    AssetDownloadProgress, CancellationToken, Runtime, Selection,
    batch::{self, BatchRemoteData},
    cluster,
    convert::JpegConverter,
    index::{self, FatalError, IndexOptions, NetworkError, Outcome, PermanentFailure},
    runtime,
    select::{self, IndexableFile},
    source::{self, Source, SourceError},
};
use tokio::{sync::watch, task::JoinSet};

use crate::{
    api,
    args::{App, MlIndexArgs, Options},
    db, home, logging,
    output::{self, MlIndexView, escape_controls},
};

use super::{
    NOT_REMOVED, forget_ml, ml, people,
    replica::Replica,
    sync_files,
    upload::{
        log::{LogFile, Report},
        tools::InstalledTools,
    },
};
use progress::Progress;

/// Files downloaded at a time, as on Ente Desktop. One is analysed at a time.
const JOBS: usize = 4;
/// Files in a row that fail with network errors before the run stops.
const NETWORK_STREAK: usize = 10;
const CLIENT: &str = concat!("io.ente.cli/", env!("CARGO_PKG_VERSION"));
const STATIC_BUILD: &str = "this build of ente can't load the machine learning runtime (static Linux builds can't); build ente from source, or use a build linked against glibc";
const CONSENT_OFF: &str = "machine learning is off for this account; turn it on in the Ente Photos app under Settings > Machine learning to index your photos, or run `ente photos ml enable`";

/// Why a run stopped before every file was tried.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Stop {
    Interrupted,
    Unreachable,
    SessionExpired,
    StorageFull,
    Failed(String),
}

impl Stop {
    fn name(&self) -> &'static str {
        match self {
            Self::Interrupted => "interrupted",
            Self::Unreachable => "serverUnreachable",
            Self::SessionExpired => "sessionExpired",
            Self::StorageFull => "storageFull",
            Self::Failed(_) => "failed",
        }
    }

    fn message(&self) -> String {
        match self {
            Self::Interrupted => {
                "machine learning indexing interrupted; the next run continues where it left off"
                    .into()
            }
            Self::Unreachable => "server unreachable, run again later".into(),
            Self::SessionExpired => "this login has ended; run ente account login --app photos, then ente photos ml index again to continue".into(),
            Self::StorageFull => "the disk is full; free up space, then run ente photos ml index again to continue".into(),
            Self::Failed(error) => format!("machine learning indexing stopped: {error}"),
        }
    }

    fn from_fatal(error: FatalError) -> Self {
        match error {
            FatalError::Unauthorized => Self::SessionExpired,
            FatalError::StorageFull => Self::StorageFull,
            error @ (FatalError::Init(_) | FatalError::Store(_)) => Self::Failed(error.to_string()),
        }
    }
}

/// Counts files in a row that failed with network errors.
#[derive(Default)]
struct Streak(usize);

impl Streak {
    /// Counts one more file; returns whether the run should stop.
    fn record(&mut self, outcome: &Outcome) -> bool {
        match outcome {
            // `RemoteDataUnavailable` means the server answered.
            Outcome::Retry(
                NetworkError::Http(_) | NetworkError::Stalled { .. } | NetworkError::Io(_),
            ) => self.0 += 1,
            _ => self.0 = 0,
        }
        self.0 >= NETWORK_STREAK
    }
}

pub async fn run(
    args: &MlIndexArgs,
    album: Option<&str>,
    selected: Option<&str>,
    options: &Options,
) -> Result<()> {
    ensure!(
        !options.offline,
        "ml index requires network access; remove --offline"
    );
    ensure!(!runtime::is_static_build(), STATIC_BUILD);
    // Before logging in, so that the log also records failures there.
    let log = args.log.as_deref().map(LogFile::open).transpose()?;
    let report = Report::new(log);
    let _sink = logging::add_sink(report.clone());
    report.log(&format!(
        "Starting ente photos ml index, CLI {}.{}{}{}",
        env!("CARGO_PKG_VERSION"),
        album.map_or_else(String::new, |album| format!(
            " Album: {}.",
            escape_controls(album)
        )),
        if args.cpu { " CPU only." } else { "" },
        if args.pets { " With pets." } else { "" },
    ));
    let result = index(args, album, selected, options, &report).await;
    match &result {
        Ok(()) => report.log("Finished."),
        Err(error) => report.log(&format!("Error: {error:#}")),
    }
    result
}

/// Owned files to index, and when each file in the library was created.
struct Library {
    files: Vec<IndexableFile>,
    creation_times: HashMap<i64, i64>,
}

async fn index(
    args: &MlIndexArgs,
    album: Option<&str>,
    selected: Option<&str>,
    options: &Options,
    report: &Arc<Report>,
) -> Result<()> {
    // Declared first so that the account is unlocked before it.
    let (_indexing, locked) = home::lock_ml(selected)?;
    // The account stays locked for the whole run: another process writing to
    // the machine learning store would hold its index's writer lock, and the
    // run would stop.
    let (account, home) = home::open_account_id(locked, true)?;
    let session = api::session(&account, App::Photos, true).await?;
    if !ml_consent::granted(&session).await? {
        let failures = forget_ml(&home.path, &account.db_key);
        ensure!(failures.is_empty(), NOT_REMOVED);
        bail!(CONSENT_OFF);
    }
    let mut db = db::open(&home.path, &account.db_key, true)?;
    people::sync(&mut db, &session, options).await?;
    let mut cache = ml::sync(&home.path, &account.db_key, &session, options).await?;
    let mut replica = Replica::new(&mut db, session.user_id);
    replica.sync_collections(&session).await?;
    replica.retry_failed_albums(&session)?;
    let (album_id, mut incomplete) = sync_files(album, &session, &mut replica, options).await?;
    if album.is_some() {
        // Clustering covers every file, so they all need to be known.
        sync_files(None, &session, &mut replica, options).await?;
    }
    let library = library(&replica, album_id, session.user_id, &mut incomplete)?;
    let scope = library.files.iter().map(|file| file.id).collect();
    cache.download(&replica, &scope, &session, options).await?;

    if args.retry_failed {
        let cleared = cache.clear_failures(&scope)?;
        if cleared > 0 {
            report.both(&format!(
                "Trying {} that failed before again.",
                output::count(cleared, "file", "files")
            ));
        }
    }
    let failed: HashSet<i64> = cache.failures()?.into_iter().map(|f| f.id).collect();
    let covered = cache.store().db().get_fully_indexed_file_ids(args.pets)?;
    let eligible = select::eligible_owned(library.files, session.user_id);
    let mut view = MlIndexView::default();
    view.files = eligible.len();
    view.already_indexed = eligible.iter().filter(|f| covered.contains(&f.id)).count();
    view.skipped_failed = eligible
        .iter()
        .filter(|f| failed.contains(&f.id) && !covered.contains(&f.id))
        .count();
    let selected = select::select_files(eligible, session.user_id, &covered, &failed);
    view.selected = selected.len();

    let progress = Arc::new(Progress::new());
    report.show(progress.clone());
    let indexer = Indexer {
        session: Arc::new(session),
        http: Arc::new(source::download_http()?),
        tools: Arc::new(InstalledTools::default()),
        report: report.clone(),
        progress: progress.clone(),
        args,
    };
    let (send_interrupt, interrupt) = watch::channel(false);
    let signals = indexer.handle_signals(send_interrupt);
    let mut stopped = if selected.is_empty() {
        report.both(&format!(
            "Nothing to index; {} already indexed.",
            output::count(view.already_indexed, "file is", "files are")
        ));
        None
    } else {
        report.both(&format!(
            "Indexing {}.",
            output::count(selected.len(), "file", "files")
        ));
        indexer
            .index(selected, &mut cache, &mut view, interrupt.clone())
            .await?
    };

    // An interruption after the last file leaves out clustering only.
    if stopped.is_none() && *interrupt.borrow() {
        stopped = Some(Stop::Interrupted);
    }
    let people_error = if stopped.is_none() {
        let interrupted = || *interrupt.borrow();
        let clustered = async {
            people::sync(&mut db, &indexer.session, options).await?;
            if interrupted() {
                return Ok(());
            }
            let people = people::synced(&db, &mut incomplete)?;
            let clustered =
                cluster::cluster(cache.store(), &people, &library.creation_times, |step| {
                    progress.clustering(step.processed_faces, step.total_faces)
                })
                .context("cannot cluster faces")?;
            view.clustered_faces = clustered.newly_clustered_faces;
            if interrupted() {
                return Ok(());
            }
            let updates = cluster::people_updates(cache.store(), &people)
                .context("cannot work out the updates to named people")?;
            // One at a time, so that Ctrl-C sends no more.
            for update in &updates {
                if interrupted() {
                    break;
                }
                let applied =
                    cluster::apply_updates(&indexer.session, std::slice::from_ref(update)).await;
                view.people_updated += applied.updated.len();
                view.people_conflicts += applied.conflicts.len();
                let Some(failed) = applied.failed else {
                    continue;
                };
                bail!(
                    "cannot update person {}: {:#}",
                    escape_controls(&failed.person_id),
                    anyhow::Error::from(failed.error)
                );
            }
            Ok(())
        };
        // The summary of a long run is shown all the same.
        let error = clustered.await.err();
        if interrupted() {
            stopped = Some(Stop::Interrupted);
        }
        error
    } else {
        None
    };
    signals.abort();
    report.finish();

    view.stopped = stopped.as_ref().map(Stop::name);
    view.complete =
        stopped.is_none() && people_error.is_none() && !incomplete && view.retry_later == 0;
    if report.logging() {
        let mut summary = Vec::new();
        output::ml_index_summary(&mut summary, &view)?;
        report.log(&String::from_utf8_lossy(&summary));
    }
    output::ml_index(&view, options.json)?;
    if let Some(stop) = stopped {
        bail!(stop.message());
    }
    if let Some(error) = people_error {
        return Err(error);
    }
    ensure!(!incomplete, "machine learning indexing is incomplete");
    Ok(())
}

/// Reads the owned files in scope, and the creation time of every file.
fn library(
    replica: &Replica<'_>,
    album_id: Option<i64>,
    user_id: i64,
    incomplete: &mut bool,
) -> Result<Library> {
    replica.files(None, None, None, |rows| {
        let mut library = Library {
            files: Vec::new(),
            creation_times: HashMap::new(),
        };
        for row in rows {
            let entry = row?;
            let in_scope = entry.owner_id == user_id
                && album_id.is_none_or(|album| entry.album_ids.contains(&album));
            match entry.file {
                Ok(file) => {
                    library
                        .creation_times
                        .insert(file.id, file.created_at_micros);
                    if in_scope {
                        library.files.push(IndexableFile::from(file));
                    }
                }
                Err(error) if in_scope => {
                    eprintln!("file {}: {error:#}", entry.id);
                    *incomplete = true;
                }
                Err(_) => {}
            }
        }
        Ok(library)
    })
}

struct Indexer<'a> {
    session: Arc<Session>,
    http: Arc<Http>,
    /// What converts RAW files, to stop it when the command is stopped right
    /// away.
    tools: Arc<InstalledTools>,
    report: Arc<Report>,
    progress: Arc<Progress>,
    args: &'a MlIndexArgs,
}

type Fetched = (IndexableFile, Result<Source, SourceError>);

impl Indexer<'_> {
    fn handle_signals(&self, interrupt: watch::Sender<bool>) -> tokio::task::JoinHandle<()> {
        let tools = self.tools.clone();
        let report = self.report.clone();
        tokio::spawn(async move {
            while tokio::signal::ctrl_c().await.is_ok() {
                if interrupt.send_replace(true) {
                    tools.stop();
                    report.finish();
                    report.both(&format!("Error: {}", Stop::Interrupted.message()));
                    std::process::exit(1);
                }
                report.both(
                    "Stopping once the files in progress are done; press Ctrl-C again to stop now.",
                );
            }
        })
    }

    /// Indexes `files`, counting results in `view`, until every file was
    /// tried or something stops the run.
    async fn index(
        &self,
        files: Vec<IndexableFile>,
        cache: &mut ml::Cache,
        view: &mut MlIndexView,
        mut interrupt: watch::Receiver<bool>,
    ) -> Result<Option<Stop>> {
        let total = files.len();
        let mut files = VecDeque::from(files);
        let mut runtime: Option<Runtime> = None;
        let mut streak = Streak::default();
        let options = IndexOptions {
            client: CLIENT,
            pets: self.args.pets,
            converter: Some(self.tools.clone() as Arc<dyn JpegConverter>),
        };
        self.progress.indexing(total, 0);
        while !files.is_empty() {
            if *interrupt.borrow_and_update() {
                return Ok(Some(Stop::Interrupted));
            }
            let batch: Vec<IndexableFile> = files
                .drain(..files.len().min(ml_data::FETCH_LIMIT))
                .collect();
            let remote = match batch::fetch_batch(&self.session, &batch).await {
                Ok(remote) => remote,
                Err(ml_data::Error::Http(error)) if error.status_code() == Some(401) => {
                    return Ok(Some(Stop::SessionExpired));
                }
                Err(ml_data::Error::Http(error)) if index::is_network_http_error(&error) => {
                    for file in &batch {
                        let outcome = Outcome::Retry(NetworkError::Http(error.to_string()));
                        if let Some(stop) = self.settle(cache, view, file, outcome, &mut streak)? {
                            return Ok(Some(stop));
                        }
                    }
                    continue;
                }
                Err(error) => {
                    return Err(
                        anyhow::Error::from(error).context("cannot download machine learning data")
                    );
                }
            };
            let mut batch = VecDeque::from(batch);
            let mut fetches: JoinSet<Fetched> = JoinSet::new();
            let mut stopped = None;
            loop {
                while stopped.is_none() && fetches.len() < JOBS {
                    if *interrupt.borrow_and_update() {
                        stopped = Some(Stop::Interrupted);
                        break;
                    }
                    let Some(file) = batch.pop_front() else { break };
                    let Some(outcome) = self.plan(cache, &remote, &file) else {
                        if runtime.is_none() {
                            match self.prepare(&interrupt).await? {
                                Ok(prepared) => runtime = Some(prepared),
                                Err(stop) => {
                                    stopped = Some(stop);
                                    break;
                                }
                            }
                            self.progress.indexing(total, view.settled);
                        }
                        self.fetch(&mut fetches, file);
                        continue;
                    };
                    if let Some(stop) = self.settle(cache, view, &file, outcome, &mut streak)? {
                        stopped = Some(stop);
                    }
                }
                if stopped
                    .as_ref()
                    .is_some_and(|stop| *stop != Stop::Interrupted)
                {
                    // Only downloads are in flight; nothing is lost.
                    break;
                }
                let Some(fetched) = fetches.join_next().await else {
                    break;
                };
                let (file, source) = fetched.context("indexing task failed")?;
                let outcome = match (source, &runtime) {
                    (Ok(source), Some(runtime)) => {
                        let existing = remote.found.get(&file.id);
                        index::analyze_and_commit(
                            &self.session,
                            cache.store(),
                            runtime,
                            &file,
                            source,
                            existing,
                            &options,
                        )
                        .await
                    }
                    (Ok(_), None) => unreachable!("files are fetched once the models are ready"),
                    (Err(error), _) => index::classify_source_error(file.kind, error),
                };
                if let Some(stop) = self.settle(cache, view, &file, outcome, &mut streak)?
                    && stopped
                        .as_ref()
                        .is_none_or(|stopped| *stopped == Stop::Interrupted)
                {
                    stopped = Some(stop);
                }
            }
            if stopped.is_some() {
                return Ok(stopped);
            }
        }
        Ok(None)
    }

    /// The outcome of a file that needs no download: its results are on the
    /// server, or the server can't say yet. `None` when it has to be
    /// analysed.
    fn plan(
        &self,
        cache: &ml::Cache,
        remote: &BatchRemoteData,
        file: &IndexableFile,
    ) -> Option<Outcome> {
        if remote.unavailable.contains(&file.id) {
            return Some(Outcome::Retry(NetworkError::RemoteDataUnavailable));
        }
        let existing = remote.found.get(&file.id);
        let plan = match index::plan_file(cache.store(), file.id, existing, self.args.pets) {
            Ok(plan) => plan,
            Err(error) => return Some(Outcome::Fatal(FatalError::Store(error))),
        };
        if plan.needs_inference() {
            return None;
        }
        Some(
            match existing
                .map(|remote| index::store_reused_remote_parts(cache.store(), remote, plan))
            {
                Some(Err(error)) => Outcome::Fatal(error),
                _ => Outcome::AlreadyIndexed,
            },
        )
    }

    fn fetch(&self, fetches: &mut JoinSet<Fetched>, file: IndexableFile) {
        let (session, http) = (self.session.clone(), self.http.clone());
        fetches.spawn(async move {
            let source = source::fetch_source(&session, &http, &file).await;
            (file, source)
        });
    }

    /// Downloads the models and runtime when needed, and loads them.
    async fn prepare(&self, interrupt: &watch::Receiver<bool>) -> Result<Result<Runtime, Stop>> {
        self.report.both("Preparing the machine learning models.");
        let _assets = home::lock_assets()?;
        let root = home::application_home()?.join("assets");
        let cancellation = CancellationToken::new();
        let mut interrupted = interrupt.clone();
        let cancel = cancellation.clone();
        let canceller = tokio::spawn(async move {
            while !*interrupted.borrow_and_update() {
                if interrupted.changed().await.is_err() {
                    return;
                }
            }
            cancel.cancel();
        });
        let progress = self.progress.clone();
        let prepared = runtime::prepare_cancellable(
            &root,
            Selection::indexing(self.args.pets),
            !self.args.cpu,
            cancellation.clone(),
            move |step: AssetDownloadProgress| {
                progress.models(step.batch_downloaded_bytes, step.batch_total_bytes);
            },
        )
        .await;
        canceller.abort();
        match prepared {
            Ok(prepared) => Ok(Ok(prepared)),
            Err(_) if cancellation.is_cancelled() => Ok(Err(Stop::Interrupted)),
            Err(runtime::Error::StaticBuild) => bail!(STATIC_BUILD),
            Err(error) => {
                Err(anyhow::Error::from(error)
                    .context("cannot prepare the machine learning models"))
            }
        }
    }

    /// Counts and logs what became of `file`, and records it when it failed
    /// because of the file itself. Returns why the run has to stop, if it
    /// does.
    fn settle(
        &self,
        cache: &mut ml::Cache,
        view: &mut MlIndexView,
        file: &IndexableFile,
        outcome: Outcome,
        streak: &mut Streak,
    ) -> Result<Option<Stop>> {
        let unreachable = streak.record(&outcome);
        let name = escape_controls(&file.name);
        let id = file.id;
        let stop = match outcome {
            Outcome::Indexed(stats) => {
                view.indexed += 1;
                view.faces += stats.face_count;
                view.pets_indexed += usize::from(self.args.pets);
                view.used(stats.used_coreml, stats.used_webgpu);
                self.report.log(&format!(
                    "Indexed file {id} ({name}): {}.",
                    output::count(stats.face_count, "face", "faces")
                ));
                None
            }
            Outcome::AlreadyIndexed => {
                view.already_indexed += 1;
                self.report
                    .log(&format!("File {id} ({name}) is already indexed."));
                None
            }
            Outcome::Conflict => {
                view.conflicts += 1;
                self.report.log(&format!(
                    "File {id} ({name}) was indexed by another device at the same time."
                ));
                None
            }
            Outcome::Retry(error) => {
                view.retry_later += 1;
                self.report.both(&format!(
                    "file {id} ({name}): will be tried again in a later run: {error}"
                ));
                None
            }
            Outcome::Permanent(failure) => {
                let reason = reason(&failure);
                cache.record_failure(id, &reason, Utc::now().timestamp_micros())?;
                self.report
                    .both(&format!("file {id} ({name}) failed: {reason}"));
                self.report.log(&format!("Details: {failure}"));
                view.failed(&failure, reason);
                None
            }
            Outcome::Fatal(error) => Some(Stop::from_fatal(error)),
        };
        if stop.is_none() {
            view.settled += 1;
            self.progress.file_done();
        }
        Ok(stop.or(unreachable.then_some(Stop::Unreachable)))
    }
}

/// Why a file failed, as `ml status` lists it.
fn reason(failure: &PermanentFailure) -> String {
    match failure {
        PermanentFailure::TooLarge { .. } => "too large to index".into(),
        PermanentFailure::UnsupportedKind => "not a photo or video".into(),
        PermanentFailure::MissingThumbnail => "the video has no thumbnail".into(),
        PermanentFailure::InvalidLivePhoto(_) => "not a valid Live Photo".into(),
        PermanentFailure::Decrypt(_) => "cannot be decrypted".into(),
        PermanentFailure::DownloadRejected { status } => {
            format!("the server refused the download (HTTP {status})")
        }
        PermanentFailure::Decode(_) => "cannot be decoded".into(),
        PermanentFailure::ImageTooLarge(_) => "the image is too large to decode".into(),
        PermanentFailure::Image(_) => "cannot be processed".into(),
        PermanentFailure::ConversionUnavailable(tool) => {
            format!("needs {} to be converted", tool.binary_name())
        }
        PermanentFailure::ConversionFailed(_) => "cannot be converted to JPEG".into(),
        PermanentFailure::UploadRejected { status } => {
            format!("the server refused the results (HTTP {status})")
        }
        PermanentFailure::InvalidResult(_) => "the machine learning result is invalid".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ten_network_failures_in_a_row_stop_the_run() {
        let network = || Outcome::Retry(NetworkError::Http("HTTP 524".into()));
        let mut streak = Streak::default();
        for _ in 0..9 {
            assert!(!streak.record(&network()));
        }
        // Anything the server answered starts the count again.
        assert!(!streak.record(&Outcome::Retry(NetworkError::RemoteDataUnavailable)));
        for _ in 0..9 {
            assert!(!streak.record(&network()));
        }
        assert!(!streak.record(&Outcome::Conflict));
        for _ in 0..9 {
            assert!(!streak.record(&network()));
        }
        assert!(streak.record(&Outcome::Retry(NetworkError::Stalled {
            file_id: 1,
            timeout: std::time::Duration::from_secs(120),
        })));
    }

    #[test]
    fn fatal_errors_say_how_to_continue() {
        assert_eq!(
            Stop::from_fatal(FatalError::Unauthorized),
            Stop::SessionExpired
        );
        assert_eq!(Stop::from_fatal(FatalError::StorageFull), Stop::StorageFull);
        let stop = Stop::from_fatal(FatalError::Init("no session".into()));
        assert_eq!(stop.name(), "failed");
        assert!(stop.message().contains("no session"), "{}", stop.message());
        assert_eq!(
            Stop::Unreachable.message(),
            "server unreachable, run again later"
        );
    }

    #[test]
    fn reasons_leave_out_details_so_they_group() {
        assert_eq!(
            reason(&PermanentFailure::Decode("bad marker 0xd9".into())),
            "cannot be decoded"
        );
        assert_eq!(
            reason(&PermanentFailure::ConversionUnavailable(
                ente_photos_ml::convert::ConvertTool::Vips
            )),
            "needs vips to be converted"
        );
    }
}
