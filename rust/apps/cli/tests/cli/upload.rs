use std::path::Path;

use super::*;

#[test]
fn upload_checks_its_arguments_before_storage_or_network() {
    let home = TestHome::new();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().to_str().unwrap();
    let missing = folder.path().join("missing");
    let missing = missing.to_str().unwrap();
    let photo = folder.path().join("photo.jpg");
    fs::write(&photo, "photo").unwrap();
    let photo = photo.to_str().unwrap();
    let notes = folder.path().join("notes.txt");
    fs::write(&notes, "notes").unwrap();
    let notes = notes.to_str().unwrap();
    let missing_log = format!("{missing}/upload.log");
    // Another name for the photo.
    let linked = folder.path().join("linked.log");
    fs::hard_link(photo, &linked).unwrap();
    let linked = linked.to_str().unwrap();
    let new_photo = format!("{path}/new.JPG");
    let sidecar = format!("{path}/upload.json");
    for (args, expected) in [
        (
            vec![path, "--no-input"],
            "upload requires confirmation; supply --yes",
        ),
        // Without a terminal there is nobody to ask either.
        (vec![path], "upload requires confirmation; supply --yes"),
        (
            vec![path, "--yes", "--offline"],
            "upload requires network access; remove --offline",
        ),
        (
            vec![path, "--dry-run", "--offline"],
            "upload requires network access; remove --offline",
        ),
        (vec![path, missing, "--yes"], "cannot read "),
        (vec![missing, "--dry-run"], "cannot read "),
        (vec!["--yes"], "<PATH>"),
        (vec![path, "--yes", "--jobs", "0"], "--jobs"),
        (vec![path, "--yes", "--album", ""], "--album"),
        (vec![path, "--dry-run", "--log", "upload.log"], "--log"),
        // The log never goes into a file an upload reads.
        (
            vec![path, "--yes", "--log", photo],
            "choose another --log file",
        ),
        (
            vec![path, "--yes", "--log", &new_photo],
            "choose another --log file",
        ),
        (
            vec![path, "--yes", "--log", &sidecar],
            "choose another --log file",
        ),
        (vec![notes, "--yes", "--log", notes], "is being uploaded"),
        (vec![photo, "--yes", "--log", linked], "is being uploaded"),
        (
            vec![path, "--yes", "--log", &missing_log],
            "cannot open the log file",
        ),
    ] {
        let mut command = vec!["photos", "upload"];
        command.extend(args);
        let output = home.run(&command);
        let error = failure(&output);
        assert!(error.contains(expected), "{command:?}: {error}");
        assert!(output.stdout.is_empty(), "{command:?}");
    }
    #[cfg(unix)]
    {
        let output = home.run(&["photos", "upload", path, "--yes", "--log", linked]);
        assert!(failure(&output).contains("has other hard links"));
    }
    assert_eq!(fs::read_dir(home.dir.path()).unwrap().count(), 0);
    assert_eq!(fs::read_to_string(photo).unwrap(), "photo");
    assert_eq!(fs::read_to_string(notes).unwrap(), "notes");
    assert!(!Path::new(&new_photo).exists() && !Path::new(&sidecar).exists());
}

#[test]
fn upload_logs_failures_before_it_starts() {
    let home = TestHome::new();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().to_str().unwrap();
    let log = folder.path().join("upload.log");
    let output = home.run(&[
        "photos",
        "upload",
        path,
        "--yes",
        "--log",
        log.to_str().unwrap(),
    ]);
    let error = failure(&output);
    let text = fs::read_to_string(&log).unwrap();
    assert!(
        text.contains(" Starting ente photos upload, CLI "),
        "{text}"
    );
    let last = text.lines().last().unwrap();
    assert!(
        error.contains(&last[20 + "Error: ".len()..]),
        "{error}: {text}"
    );
}

#[test]
fn upload_help_covers_flags_albums_resuming_and_exit_status() {
    let home = TestHome::new();
    let help = success(home.run(&["help", "photos", "upload"]));
    let help = String::from_utf8(help.stdout).unwrap();
    for expected in [
        "--album",
        "--dry-run",
        "--yes",
        "--jobs",
        "--log",
        "time left",
        "Each folder that directly holds photos or videos becomes an album",
        "continues where the last run stopped",
        "ffmpeg",
        "Exits with status 0",
    ] {
        assert!(help.contains(expected), "{expected}");
    }
}
