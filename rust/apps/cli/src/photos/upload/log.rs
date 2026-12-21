//! Where an upload or `ml index` reports to: stderr, kept clear of the
//! progress bar, and the file `--log FILE` names, which gets the plan, what
//! became of each file, and how the run ended, one timestamped line each.

use std::{
    fs::{File, OpenOptions},
    io::{self, LineWriter, Write},
    path::Path,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context, Result};
use chrono::Local;
use log::{Level, Metadata, Record};

use crate::logging::Sink;

/// What a run draws on stderr, such as a progress bar.
pub trait Bar: Send + Sync {
    /// Runs `print`, which writes to stderr, with the bar out of the way.
    fn suspend(&self, print: &mut dyn FnMut());
    /// Takes the bar away, for the summary.
    fn finish(&self);
}

/// The `--log` file. Runs add to the end of it.
pub struct LogFile {
    file: Mutex<LineWriter<File>>,
}

impl LogFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("cannot open the log file {}", path.display()))?;
        Ok(Self {
            file: Mutex::new(LineWriter::new(file)),
        })
    }

    /// Writes each line of `text` with the local time in front.
    fn write(&self, text: &str) -> io::Result<()> {
        let time = Local::now().format("%Y-%m-%d %H:%M:%S");
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        for line in text.lines() {
            writeln!(file, "{time} {line}")?;
        }
        file.flush()
    }
}

pub struct Report {
    log: Option<LogFile>,
    progress: OnceLock<Arc<dyn Bar>>,
    /// Whether a write to the log failed, which is reported once.
    log_failed: AtomicBool,
}

impl Report {
    pub fn new(log: Option<LogFile>) -> Arc<Self> {
        Arc::new(Self {
            log,
            progress: OnceLock::new(),
            log_failed: AtomicBool::new(false),
        })
    }

    /// Whether there's a log to write to.
    pub fn logging(&self) -> bool {
        self.log.is_some()
    }

    /// Writes `text` to the log, if there is one.
    pub fn log(&self, text: &str) {
        let Some(log) = &self.log else { return };
        if let Err(error) = log.write(text)
            && !self.log_failed.swap(true, Ordering::Relaxed)
        {
            self.eprintln(&format!("Warning: cannot write to the log file: {error}"));
        }
    }

    /// Prints a line on stderr, above the progress bar.
    pub fn eprintln(&self, line: &str) {
        match self.progress.get() {
            Some(progress) => progress.suspend(&mut || eprintln!("{line}")),
            None => eprintln!("{line}"),
        }
    }

    /// Prints a line on stderr and writes it to the log.
    pub fn both(&self, line: &str) {
        self.eprintln(line);
        self.log(line);
    }

    /// Shows `progress` from now on.
    pub fn show(&self, progress: Arc<dyn Bar>) {
        _ = self.progress.set(progress);
    }

    /// Takes the progress bar away, if there is one.
    pub fn finish(&self) {
        if let Some(progress) = self.progress.get() {
            progress.finish();
        }
    }
}

impl Sink for Report {
    fn wants(&self, metadata: &Metadata<'_>) -> bool {
        self.log.is_some()
            && metadata.level() <= Level::Info
            && metadata.target().starts_with("ente")
    }

    fn record(&self, record: &Record<'_>) {
        let label = match record.level() {
            Level::Error => "Error",
            Level::Warn => "Warning",
            Level::Info | Level::Debug | Level::Trace => "Note",
        };
        self.log(&format!("{label}: {}", record.args()));
    }

    fn print(&self, print: &mut dyn FnMut()) {
        match self.progress.get() {
            Some(progress) => progress.suspend(print),
            None => print(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_timestamped_and_appended() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let path = folder.path().join("upload.log");
        let report = Report::new(Some(LogFile::open(&path)?));
        report.log("first\nsecond");
        drop(report);
        let report = Report::new(Some(LogFile::open(&path)?));
        report.log("third");

        let text = std::fs::read_to_string(&path)?;
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        for (line, end) in lines.iter().zip(["first", "second", "third"]) {
            // `2026-12-20 14:03:11 first`
            assert_eq!(line.len(), 20 + end.len(), "{line}");
            assert!(line.ends_with(&format!(" {end}")), "{line}");
        }
        Ok(())
    }

    #[test]
    fn takes_ente_notes_only_with_a_log() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let path = folder.path().join("upload.log");
        let wants = |report: &Report, level, target| {
            report.wants(&Metadata::builder().level(level).target(target).build())
        };
        let report = Report::new(Some(LogFile::open(&path)?));
        assert!(wants(&report, Level::Info, "ente_photos_upload::live"));
        assert!(wants(&report, Level::Warn, "ente_photos_upload::takeout"));
        assert!(!wants(&report, Level::Debug, "ente_photos_upload::live"));
        assert!(!wants(&report, Level::Info, "hyper::client"));
        assert!(!wants(&Report::new(None), Level::Warn, "ente_core"));

        report.record(
            &Record::builder()
                .level(Level::Info)
                .target("ente_photos_upload::live")
                .args(format_args!("Not pairing"))
                .build(),
        );
        assert!(std::fs::read_to_string(&path)?.ends_with(" Note: Not pairing\n"));
        Ok(())
    }

    #[test]
    fn opening_a_folder_fails() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let error = LogFile::open(folder.path()).err().map(|e| format!("{e:#}"));
        assert!(
            error
                .as_deref()
                .is_some_and(|e| e.starts_with("cannot open the log file")),
            "{error:?}"
        );
        Ok(())
    }
}
