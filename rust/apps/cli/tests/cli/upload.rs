use super::*;

#[test]
fn upload_checks_its_arguments_before_storage_or_network() {
    let home = TestHome::new();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().to_str().unwrap();
    let missing = folder.path().join("missing");
    let missing = missing.to_str().unwrap();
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
    ] {
        let mut command = vec!["photos", "upload"];
        command.extend(args);
        let output = home.run(&command);
        let error = failure(&output);
        assert!(error.contains(expected), "{command:?}: {error}");
        assert!(output.stdout.is_empty(), "{command:?}");
    }
    assert_eq!(fs::read_dir(home.dir.path()).unwrap().count(), 0);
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
        "Each folder that directly holds photos or videos becomes an album",
        "continues where the last run stopped",
        "ffmpeg",
        "Exits with status 0",
    ] {
        assert!(help.contains(expected), "{expected}");
    }
}
