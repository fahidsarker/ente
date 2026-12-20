//! The CLI's logger: records go to stderr as `RUST_LOG` says, and to a sink a
//! command adds while it runs, such as the upload log.

use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use log::{LevelFilter, Log, Metadata, Record};

/// Where log records go besides stderr while a command runs.
pub trait Sink: Send + Sync {
    /// Whether the sink takes records like this one, whatever `RUST_LOG`
    /// says.
    fn wants(&self, metadata: &Metadata<'_>) -> bool;
    fn record(&self, record: &Record<'_>);
    /// Runs `print`, which writes to stderr, without mixing it up with what
    /// the sink draws there.
    fn print(&self, print: &mut dyn FnMut());
}

struct Logger {
    stderr: env_logger::Logger,
    sink: RwLock<Option<Arc<dyn Sink>>>,
}

static LOGGER: OnceLock<Logger> = OnceLock::new();

pub fn init() {
    let stderr =
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn"))
            .format(|out, record| {
                use std::io::Write;
                writeln!(out, "{}", record.args())
            })
            .build();
    let level = stderr.filter();
    let logger = LOGGER.get_or_init(|| Logger {
        stderr,
        sink: RwLock::new(None),
    });
    if log::set_logger(logger).is_ok() {
        log::set_max_level(level);
    }
}

/// Sends records to `sink` too until the guard is dropped.
pub fn add_sink(sink: Arc<dyn Sink>) -> SinkGuard {
    if let Some(logger) = LOGGER.get() {
        *logger.sink.write().unwrap_or_else(PoisonError::into_inner) = Some(sink);
        // Sinks take records `RUST_LOG` leaves out, up to info.
        log::set_max_level(logger.stderr.filter().max(LevelFilter::Info));
    }
    SinkGuard(())
}

/// Takes the sink away again when dropped.
pub struct SinkGuard(());

impl Drop for SinkGuard {
    fn drop(&mut self) {
        if let Some(logger) = LOGGER.get() {
            *logger.sink.write().unwrap_or_else(PoisonError::into_inner) = None;
            log::set_max_level(logger.stderr.filter());
        }
    }
}

impl Logger {
    fn sink(&self) -> Option<Arc<dyn Sink>> {
        self.sink
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Log for Logger {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        self.stderr.enabled(metadata) || self.sink().is_some_and(|sink| sink.wants(metadata))
    }

    fn log(&self, record: &Record<'_>) {
        let sink = self.sink();
        if self.stderr.matches(record) {
            match &sink {
                Some(sink) => sink.print(&mut || self.stderr.log(record)),
                None => self.stderr.log(record),
            }
        }
        if let Some(sink) = sink.filter(|sink| sink.wants(record.metadata())) {
            sink.record(record);
        }
    }

    fn flush(&self) {
        self.stderr.flush();
    }
}
