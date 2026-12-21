//! `ml index` progress on stderr: a bar for the model download, the files
//! indexed (with rate and time left) and face clustering on a terminal,
//! otherwise a line every few seconds.

use std::{
    sync::{Mutex, PoisonError},
    time::{Duration, Instant},
};

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressState, ProgressStyle};

use crate::photos::upload::log::Bar;

/// How often lines are printed when stderr isn't a terminal.
const LINE_INTERVAL: Duration = Duration::from_secs(10);

const MODELS: &str = "[{bar:30}] Downloading models · {bytes} / {total_bytes} · ETA {eta}";
const INDEXING: &str = "[{bar:30}] Indexing · {pos} / {len} files · {rate} · ETA {left}";
const CLUSTERING: &str = "[{bar:30}] Clustering faces · {pos} / {len}";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Models,
    Indexing,
    Clustering,
}

pub struct Progress {
    bar: ProgressBar,
    /// The stage shown, once one started.
    stage: Mutex<Option<Stage>>,
    /// When the last line was printed, without a bar.
    lines: Option<Mutex<Instant>>,
}

impl Progress {
    pub fn new() -> Self {
        Self::with_target(ProgressDrawTarget::stderr())
    }

    fn with_target(target: ProgressDrawTarget) -> Self {
        let bar = ProgressBar::with_draw_target(Some(0), target);
        let lines = bar.is_hidden().then(|| Mutex::new(Instant::now()));
        Self {
            bar,
            stage: Mutex::new(None),
            lines,
        }
    }

    /// `downloaded` of `total` bytes of the models and runtime are here.
    pub fn models(&self, downloaded: u64, total: Option<u64>) {
        self.enter(Stage::Models, total.unwrap_or(downloaded));
        self.bar.set_position(downloaded);
        self.print_line();
    }

    /// Indexing of `files` files starts, or goes on after the models were
    /// prepared, with `done` of them dealt with.
    pub fn indexing(&self, files: usize, done: usize) {
        self.enter(Stage::Indexing, files as u64);
        self.bar.reset();
        self.bar.set_position(done as u64);
        self.print_line();
    }

    /// One more file was dealt with, however it ended.
    pub fn file_done(&self) {
        self.bar.inc(1);
        self.print_line();
    }

    /// `processed` of `total` faces were clustered.
    pub fn clustering(&self, processed: usize, total: usize) {
        self.enter(Stage::Clustering, total as u64);
        self.bar.set_position(processed as u64);
        self.print_line();
    }

    fn enter(&self, stage: Stage, length: u64) {
        let mut current = self.stage.lock().unwrap_or_else(PoisonError::into_inner);
        if *current != Some(stage) {
            if self.lines.is_none() {
                self.bar.set_style(style(stage));
                if current.is_none() {
                    self.bar.enable_steady_tick(Duration::from_secs(1));
                }
            }
            *current = Some(stage);
        }
        self.bar.set_length(length);
    }

    fn print_line(&self) {
        let Some(lines) = &self.lines else { return };
        let mut printed = lines.lock().unwrap_or_else(PoisonError::into_inner);
        if printed.elapsed() < LINE_INTERVAL {
            return;
        }
        *printed = Instant::now();
        let stage = self.stage.lock().unwrap_or_else(PoisonError::into_inner);
        let stage = stage.unwrap_or(Stage::Models);
        eprintln!(
            "{}",
            line(
                stage,
                self.bar.position(),
                self.bar.length().unwrap_or_default(),
                self.bar.per_sec(),
                self.bar.eta()
            )
        );
    }
}

impl Bar for Progress {
    fn suspend(&self, print: &mut dyn FnMut()) {
        if self.lines.is_some() {
            print();
        } else {
            self.bar.suspend(print);
        }
    }

    fn finish(&self) {
        self.bar.finish_and_clear();
    }
}

fn style(stage: Stage) -> ProgressStyle {
    let template = match stage {
        Stage::Models => MODELS,
        Stage::Indexing => INDEXING,
        Stage::Clustering => CLUSTERING,
    };
    ProgressStyle::with_template(template)
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("=> ")
        .with_key(
            "rate",
            |state: &ProgressState, out: &mut dyn std::fmt::Write| {
                let _ = match per_minute(state.pos(), state.per_sec()) {
                    Some(rate) => write!(out, "{rate}/min"),
                    None => out.write_str("--/min"),
                };
            },
        )
        .with_key(
            "left",
            |state: &ProgressState, out: &mut dyn std::fmt::Write| {
                let left = per_minute(state.pos(), state.per_sec()).map(|_| state.eta());
                let _ = out.write_str(&left.map_or_else(|| "--".into(), short_duration));
            },
        )
}

/// Files a minute, once a file was done.
fn per_minute(position: u64, per_sec: f64) -> Option<u64> {
    let rate = per_sec * 60.0;
    (position > 0 && rate.is_finite() && rate >= 1.0).then_some(rate as u64)
}

/// `45s`, `4m 31s` or `2h 05m`.
fn short_duration(left: Duration) -> String {
    let seconds = left.as_secs();
    match seconds {
        0..60 => format!("{seconds}s"),
        60..3600 => format!("{}m {:02}s", seconds / 60, seconds % 60),
        _ => format!("{}h {:02}m", seconds / 3600, seconds / 60 % 60),
    }
}

/// The line printed without a bar.
fn line(stage: Stage, done: u64, all: u64, per_sec: f64, eta: Duration) -> String {
    match stage {
        Stage::Models => format!("Downloading models: {} MB of {} MB.", done >> 20, all >> 20),
        Stage::Indexing => match per_minute(done, per_sec) {
            Some(rate) => format!(
                "Indexed {done}/{all} files, {rate} a minute, {} left.",
                short_duration(eta)
            ),
            None => format!("Indexed {done}/{all} files."),
        },
        Stage::Clustering => format!("Clustered {done}/{all} faces."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_say_what_is_happening() {
        let mb = 1 << 20;
        assert_eq!(
            line(Stage::Models, 40 * mb, 250 * mb, 0.0, Duration::ZERO),
            "Downloading models: 40 MB of 250 MB."
        );
        assert_eq!(
            line(Stage::Indexing, 0, 40, 0.0, Duration::ZERO),
            "Indexed 0/40 files."
        );
        assert_eq!(
            line(Stage::Indexing, 12, 40, 1.5, Duration::from_secs(271)),
            "Indexed 12/40 files, 90 a minute, 4m 31s left."
        );
        assert_eq!(
            line(Stage::Clustering, 10, 70, 0.0, Duration::ZERO),
            "Clustered 10/70 faces."
        );
    }

    #[test]
    fn stages_move_the_bar() {
        let progress = Progress::with_target(ProgressDrawTarget::hidden());
        progress.models(10, Some(100));
        assert_eq!(progress.bar.position(), 10);
        progress.indexing(3, 0);
        assert_eq!(progress.bar.position(), 0);
        assert_eq!(progress.bar.length(), Some(3));
        progress.file_done();
        assert_eq!(progress.bar.position(), 1);
        progress.clustering(5, 8);
        assert_eq!(
            (progress.bar.position(), progress.bar.length()),
            (5, Some(8))
        );
    }
}
