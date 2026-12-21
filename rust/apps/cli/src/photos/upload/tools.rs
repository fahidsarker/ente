//! Running `ffmpeg` and `ffprobe`.

use std::{
    collections::HashMap,
    ffi::OsString,
    io::{self, Read, Seek},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

use ente_photos_upload::video::{Tool, VideoTools};

const TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Default)]
pub struct InstalledTools {
    processes: Mutex<Processes>,
}

#[derive(Default)]
struct Processes {
    running: HashMap<u32, Child>,
    stopped: bool,
}

impl VideoTools for InstalledTools {
    fn run(&self, tool: Tool, args: &[OsString]) -> io::Result<Vec<u8>> {
        self.run(name(tool), args, TIMEOUT)
    }
}

impl InstalledTools {
    /// The names of the tools that can't be run.
    pub fn missing(&self) -> Vec<&'static str> {
        [Tool::Ffmpeg, Tool::Ffprobe]
            .map(name)
            .into_iter()
            .filter(|name| self.run(name, &["-version".into()], TIMEOUT).is_err())
            .collect()
    }

    /// Stops the tools that are running, and starts no more.
    pub fn stop(&self) {
        let mut processes = self.processes();
        processes.stopped = true;
        for (_, mut child) in processes.running.drain() {
            end(&mut child);
        }
    }

    fn processes(&self) -> MutexGuard<'_, Processes> {
        self.processes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(in crate::photos) fn run(
        &self,
        program: &str,
        args: &[OsString],
        timeout: Duration,
    ) -> io::Result<Vec<u8>> {
        // Files, unlike pipes, can't fill up and block the tool.
        let mut stdout = tempfile::tempfile()?;
        let mut stderr = tempfile::tempfile()?;
        let mut command = Command::new(program);
        command
            .args(args)
            .stdin(Stdio::null())
            .stdout(stdout.try_clone()?)
            .stderr(stderr.try_clone()?);
        // The first Ctrl-C lets the files being uploaded finish, so it must
        // not reach their tools: the files would get placeholder thumbnails.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        #[cfg(windows)]
        {
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x200;
            std::os::windows::process::CommandExt::creation_flags(
                &mut command,
                CREATE_NEW_PROCESS_GROUP,
            );
        }
        let status = self.wait(program, &mut command, timeout)?;
        let mut output = Vec::new();
        if status.success() {
            stdout.rewind()?;
            stdout.read_to_end(&mut output)?;
            return Ok(output);
        }
        stderr.rewind()?;
        stderr.read_to_end(&mut output)?;
        let message = String::from_utf8_lossy(&output);
        Err(io::Error::other(format!(
            "{program} failed: {}",
            message.lines().last().unwrap_or("no error message")
        )))
    }

    fn wait(
        &self,
        program: &str,
        command: &mut Command,
        timeout: Duration,
    ) -> io::Result<ExitStatus> {
        let stopped = || io::Error::other(format!("{program} was stopped"));
        let id = {
            let mut processes = self.processes();
            if processes.stopped {
                return Err(stopped());
            }
            let child = command.spawn()?;
            let id = child.id();
            processes.running.insert(id, child);
            id
        };
        let deadline = Instant::now() + timeout;
        loop {
            let mut processes = self.processes();
            let child = processes.running.get_mut(&id).ok_or_else(stopped)?;
            let status = child.try_wait();
            let timed_out = Instant::now() >= deadline;
            if timed_out && matches!(status, Ok(None)) {
                end(child);
            }
            if timed_out || !matches!(status, Ok(None)) {
                processes.running.remove(&id);
            }
            drop(processes);
            match status? {
                Some(status) => return Ok(status),
                None if timed_out => {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("{program} took longer than {} seconds", timeout.as_secs()),
                    ));
                }
                None => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    }
}

/// The tools start no processes of their own.
fn end(child: &mut Child) {
    // It has already ended when this fails.
    let _ = child.kill();
    let _ = child.wait();
}

fn name(tool: Tool) -> &'static str {
    match tool {
        Tool::Ffmpeg => "ffmpeg",
        Tool::Ffprobe => "ffprobe",
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn shell(tools: &InstalledTools, script: &str, timeout: Duration) -> io::Result<Vec<u8>> {
        tools.run("sh", &["-c".into(), script.into()], timeout)
    }

    #[test]
    fn returns_output_errors_and_timeouts() {
        let tools = InstalledTools::default();
        let run = |script| shell(&tools, script, TIMEOUT);
        assert_eq!(run("printf frame").unwrap(), b"frame");
        let error = run("echo first >&2; echo broken file >&2; exit 3").unwrap_err();
        assert_eq!(error.to_string(), "sh failed: broken file");
        let error = shell(&tools, "exec sleep 60", Duration::from_millis(50)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        let error = tools.run("ente-no-such-tool", &[], TIMEOUT).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert!(tools.processes().running.is_empty());
    }

    #[test]
    fn stopping_ends_running_tools_and_starts_no_more() {
        let tools = InstalledTools::default();
        std::thread::scope(|scope| {
            let running = scope.spawn(|| shell(&tools, "exec sleep 60", TIMEOUT));
            while tools.processes().running.is_empty() {
                std::thread::yield_now();
            }
            tools.stop();
            let error = running.join().unwrap().unwrap_err();
            assert_eq!(error.to_string(), "sh was stopped");
        });
        let error = shell(&tools, "printf frame", TIMEOUT).unwrap_err();
        assert_eq!(error.to_string(), "sh was stopped");
    }
}
