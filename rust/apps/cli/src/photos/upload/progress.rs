//! Upload progress on stderr: a bar with files, bytes, speed and time left on
//! a terminal, otherwise a line every few seconds.

use std::{
    fmt::Write as _,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressState, ProgressStyle};

/// How often lines are printed when stderr isn't a terminal.
const LINE_INTERVAL: Duration = Duration::from_secs(10);

const TEMPLATE: &str = "[{bar:30}] {msg} · {done} / {all} · {speed} · ETA {left}";

/// Files and bytes uploaded so far. Bytes are those of the files on disk;
/// each file's share moves as object storage accepts its parts.
pub struct Progress {
    bar: ProgressBar,
    files: usize,
    on_ente: AtomicUsize,
    /// When the last line was printed, without a bar.
    lines: Option<Mutex<Instant>>,
}

impl Progress {
    pub fn new(files: usize, bytes: u64) -> Self {
        let bar = ProgressBar::with_draw_target(Some(bytes), ProgressDrawTarget::stderr());
        let lines = bar.is_hidden().then(|| Mutex::new(Instant::now()));
        if lines.is_none() {
            bar.set_style(style());
            bar.enable_steady_tick(Duration::from_secs(1));
        }
        let progress = Self {
            bar,
            files,
            on_ente: AtomicUsize::new(0),
            lines,
        };
        progress.update_message();
        progress
    }

    /// Progress for one upload of `bytes`.
    pub fn item(self: &Arc<Self>, bytes: u64) -> ItemProgress {
        ItemProgress {
            progress: self.clone(),
            bytes,
            counted: AtomicU64::new(0),
        }
    }

    /// Prints a line on stderr, above the bar.
    pub fn println(&self, line: &str) {
        self.suspend(&mut || eprintln!("{line}"));
    }

    /// Runs `print`, which writes to stderr, with the bar out of the way.
    pub fn suspend(&self, print: &mut dyn FnMut()) {
        if self.lines.is_some() {
            print();
        } else {
            self.bar.suspend(print);
        }
    }

    /// Takes the bar away, for the summary.
    pub fn finish(&self) {
        self.bar.finish_and_clear();
    }

    fn add(&self, bytes: u64) {
        if bytes > 0 {
            self.bar.inc(bytes);
            self.print_line();
        }
    }

    fn update_message(&self) {
        let on_ente = self.on_ente.load(Ordering::Relaxed);
        self.bar
            .set_message(format!("{on_ente}/{} files", self.files));
    }

    fn print_line(&self) {
        let Some(lines) = &self.lines else { return };
        let mut printed = lines.lock().unwrap_or_else(PoisonError::into_inner);
        if printed.elapsed() >= LINE_INTERVAL {
            *printed = Instant::now();
            eprintln!(
                "{}",
                line(
                    self.on_ente.load(Ordering::Relaxed),
                    self.files,
                    self.bar.position(),
                    self.bar.length().unwrap_or_default(),
                    left(self.bar.position(), self.bar.per_sec(), self.bar.eta()),
                )
            );
        }
    }
}

/// One upload's share of the bytes: all of it once it's done, however it
/// ended.
pub struct ItemProgress {
    progress: Arc<Progress>,
    bytes: u64,
    counted: AtomicU64,
}

impl ItemProgress {
    /// Object storage holds `sent` of the `of` bytes of the upload.
    pub fn sent(&self, sent: u64, of: u64) {
        if of == 0 {
            return;
        }
        let share = u128::from(self.bytes) * u128::from(sent.min(of)) / u128::from(of);
        let share = u64::try_from(share).unwrap_or(self.bytes);
        let before = self.counted.fetch_max(share, Ordering::Relaxed);
        self.progress.add(share.saturating_sub(before));
    }

    /// The upload ended; `on_ente` when the file is in the album.
    pub fn finished(&self, on_ente: bool) {
        if on_ente {
            self.progress.on_ente.fetch_add(1, Ordering::Relaxed);
            self.progress.update_message();
        }
        let before = self.counted.swap(self.bytes, Ordering::Relaxed);
        self.progress.add(self.bytes.saturating_sub(before));
    }
}

fn style() -> ProgressStyle {
    let template = ProgressStyle::with_template(TEMPLATE)
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("=> ");
    template
        .with_key(
            "done",
            |state: &ProgressState, out: &mut dyn std::fmt::Write| {
                let _ = out.write_str(&size(state.pos()));
            },
        )
        .with_key(
            "all",
            |state: &ProgressState, out: &mut dyn std::fmt::Write| {
                let _ = out.write_str(&size(state.len().unwrap_or_default()));
            },
        )
        .with_key(
            "speed",
            |state: &ProgressState, out: &mut dyn std::fmt::Write| {
                let _ = match speed(state.pos(), state.per_sec()) {
                    Some(speed) => write!(out, "{}/s", size(speed)),
                    None => out.write_str("--"),
                };
            },
        )
        .with_key(
            "left",
            |state: &ProgressState, out: &mut dyn std::fmt::Write| {
                let left = left(state.pos(), state.per_sec(), state.eta());
                let _ = out.write_str(&left.map_or_else(|| "--".into(), short_duration));
            },
        )
}

/// A size in powers of 1024, as elsewhere in the CLI.
fn size(bytes: u64) -> String {
    for (unit, divisor) in [
        ("TB", 1u64 << 40),
        ("GB", 1 << 30),
        ("MB", 1 << 20),
        ("KB", 1 << 10),
    ] {
        if bytes >= divisor {
            return format!("{:.1} {unit}", bytes as f64 / divisor as f64);
        }
    }
    format!("{bytes} B")
}

/// Bytes a second, once anything was sent.
fn speed(position: u64, per_sec: f64) -> Option<u64> {
    (position > 0 && per_sec.is_finite() && per_sec >= 1.0).then_some(per_sec as u64)
}

/// The time left, once there's a speed to tell it by.
fn left(position: u64, per_sec: f64, eta: Duration) -> Option<Duration> {
    speed(position, per_sec).map(|_| eta)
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

/// `less than a minute`, `about 4 min` or `about 2 h 5 min`.
fn long_duration(left: Duration) -> String {
    let minutes = left.as_secs().div_ceil(60);
    match minutes {
        0..=1 => "less than a minute".into(),
        2..60 => format!("about {minutes} min"),
        _ if minutes.is_multiple_of(60) => format!("about {} h", minutes / 60),
        _ => format!("about {} h {} min", minutes / 60, minutes % 60),
    }
}

/// The line printed without a bar.
fn line(on_ente: usize, files: usize, done: u64, all: u64, left: Option<Duration>) -> String {
    let mut line = format!(
        "Uploaded {on_ente}/{files} files, {} of {}",
        size(done),
        size(all)
    );
    if let Some(left) = left {
        let _ = write!(line, ", {} left", long_duration(left));
    }
    line.push('.');
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hidden(files: usize, bytes: u64) -> Arc<Progress> {
        Arc::new(Progress {
            bar: ProgressBar::with_draw_target(Some(bytes), ProgressDrawTarget::hidden()),
            files,
            on_ente: AtomicUsize::new(0),
            lines: None,
        })
    }

    #[test]
    fn sizes_use_powers_of_1024() {
        assert_eq!(size(0), "0 B");
        assert_eq!(size(1023), "1023 B");
        assert_eq!(size(1536), "1.5 KB");
        assert_eq!(size(1_288_490_189), "1.2 GB");
        assert_eq!(size(3 << 40), "3.0 TB");
    }

    #[test]
    fn durations_read_well() {
        assert_eq!(short_duration(Duration::from_secs(45)), "45s");
        assert_eq!(short_duration(Duration::from_secs(271)), "4m 31s");
        assert_eq!(short_duration(Duration::from_secs(7500)), "2h 05m");
        assert_eq!(long_duration(Duration::from_secs(20)), "less than a minute");
        assert_eq!(long_duration(Duration::from_secs(230)), "about 4 min");
        assert_eq!(long_duration(Duration::from_secs(7200)), "about 2 h");
        assert_eq!(long_duration(Duration::from_secs(7500)), "about 2 h 5 min");
    }

    #[test]
    fn lines_leave_out_the_time_until_there_is_a_speed() {
        let gb = 1 << 30;
        assert_eq!(
            line(
                212,
                476,
                gb + gb / 5,
                3 * gb + 2 * gb / 5,
                Some(Duration::from_secs(230))
            ),
            "Uploaded 212/476 files, 1.2 GB of 3.4 GB, about 4 min left."
        );
        assert_eq!(line(0, 2, 0, 10, None), "Uploaded 0/2 files, 0 B of 10 B.");
        assert_eq!(left(0, 100.0, Duration::from_secs(5)), None);
        assert_eq!(left(10, 0.0, Duration::from_secs(5)), None);
        assert_eq!(left(10, f64::INFINITY, Duration::from_secs(5)), None);
        assert_eq!(
            left(10, 100.0, Duration::from_secs(5)),
            Some(Duration::from_secs(5))
        );
    }

    #[test]
    fn each_upload_adds_its_size_once() {
        let progress = hidden(3, 350);
        let video = progress.item(200);
        video.sent(50, 100);
        assert_eq!(progress.bar.position(), 100);
        // Repeated or late reports don't count twice or go back.
        video.sent(50, 100);
        video.sent(10, 100);
        assert_eq!(progress.bar.position(), 100);
        video.sent(100, 100);
        video.finished(true);
        assert_eq!(progress.bar.position(), 200);

        // A file that's already on Ente sends nothing, and counts in full.
        let photo = progress.item(100);
        photo.finished(true);
        assert_eq!(progress.bar.position(), 300);
        assert_eq!(progress.on_ente.load(Ordering::Relaxed), 2);

        // So does a failure, which isn't on Ente.
        let failed = progress.item(50);
        failed.sent(1, 0);
        failed.finished(false);
        assert_eq!(progress.bar.position(), 350);
        assert_eq!(progress.on_ente.load(Ordering::Relaxed), 2);
    }
}
