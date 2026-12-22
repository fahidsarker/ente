use mockito::{Matcher, Mock, Server};

use super::{discover::consent, *};

const ACCOUNT: &str = "e6b355f0-5d4d-4fc3-b32c-a6c8f52b8210";

fn set_consent(server: &mut Server, enabled: bool) -> Mock {
    server
        .mock("POST", "/remote-store/update")
        .match_body(Matcher::Json(
            json!({"key": "faceSearchEnabled", "value": enabled.to_string()}),
        ))
        .with_status(200)
        .expect(1)
        .create()
}

/// A stand-in for machine learning data on this device.
fn seed_ml_directory(home: &TestHome) -> std::path::PathBuf {
    let directory = home.dir.path().join("accounts").join(ACCOUNT).join("ml");
    fs::create_dir_all(&directory).unwrap();
    fs::write(directory.join("ml.db"), b"stale").unwrap();
    directory
}

#[test]
fn ml_index_enable_and_disable_need_the_network_and_no_album() {
    let server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    for command in ["enable", "disable"] {
        let error = failure(&home.run(&["--offline", "photos", "ml", command]));
        assert!(
            error.contains(&format!(
                "ml {command} changes an account setting; it requires network access"
            )),
            "{error}"
        );
        let error = failure(&home.run(&["photos", "ml", command, "--album", "Trips"]));
        assert!(
            error.contains(&format!("--album does not apply to ml {command}")),
            "{error}"
        );
    }
    let error = failure(&home.run(&["photos", "ml", "status", "extra"]));
    assert!(error.contains("unexpected argument"), "{error}");
}

#[test]
fn ml_index_refuses_cuda_with_cpu_or_off_linux_x64_and_unreadable_detectors() {
    let server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let error = failure(&home.run(&["photos", "ml", "index", "--cuda", "--cpu"]));
    assert!(
        error.contains("'--cuda' cannot be used with '--cpu'"),
        "{error}"
    );
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let error = failure(&home.run(&["photos", "ml", "index", "--cuda"]));
        let expected = format!(
            "--cuda needs Linux on x64 with an NVIDIA GPU, not {}-{}",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        assert!(error.contains(&expected), "{error}");
    }
    let missing = home.dir.path().join("missing.onnx");
    let error = failure(&home.run(&[
        "photos",
        "ml",
        "index",
        "--face-detector",
        missing.to_str().unwrap(),
    ]));
    assert!(
        error.contains(&format!(
            "cannot read the face detector {}",
            missing.display()
        )),
        "{error}"
    );
}

#[test]
fn ml_index_enable_turns_machine_learning_on_only_when_off() {
    let mut server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let off = consent(&mut server, false, 1);
    let turned_on = set_consent(&mut server, true);

    let output = success(home.run(&["photos", "ml", "enable", "--json"]));
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap(),
        json!({"enabled": true, "changed": true})
    );
    off.assert();
    turned_on.assert();
    off.remove();
    turned_on.remove();

    let on = consent(&mut server, true, 1);
    let untouched = server
        .mock("POST", "/remote-store/update")
        .expect(0)
        .create();
    let output = success(home.run(&["photos", "ml", "enable"]));
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "Machine learning is already on for this account.\n"
    );
    on.assert();
    untouched.assert();
}

#[test]
fn ml_index_disable_turns_machine_learning_off_and_removes_local_data() {
    let mut server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let directory = seed_ml_directory(&home);
    let on = consent(&mut server, true, 1);
    let turned_off = set_consent(&mut server, false);

    let output = success(home.run(&["photos", "ml", "disable"]));
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "Turned off machine learning for this account and removed the people and machine learning data on this device.\n"
    );
    assert!(!directory.exists());
    on.assert();
    turned_off.assert();
    on.remove();
    turned_off.remove();

    let directory = seed_ml_directory(&home);
    let off = consent(&mut server, false, 1);
    let untouched = server
        .mock("POST", "/remote-store/update")
        .expect(0)
        .create();
    let output = success(home.run(&["photos", "ml", "disable", "--json"]));
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap(),
        json!({"enabled": false, "changed": false})
    );
    assert!(!directory.exists());
    off.assert();
    untouched.assert();
}

#[test]
fn ml_index_status_needs_machine_learning_on() {
    let mut server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let directory = seed_ml_directory(&home);
    let off = consent(&mut server, false, 1);

    let error = failure(&home.run(&["photos", "ml", "status"]));
    assert!(
        error.contains(
            "machine learning is off for this account; turn it on in the Ente Photos app under Settings > Machine learning to see machine learning status, or run `ente photos ml enable`"
        ),
        "{error}"
    );
    assert!(!directory.exists());
    off.assert();
}

#[test]
fn ml_index_a_failed_setting_change_is_reported() {
    let mut server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let directory = seed_ml_directory(&home);
    let on = consent(&mut server, true, 1);
    let refused = server
        .mock("POST", "/remote-store/update")
        .with_status(400)
        .expect(1)
        .create();

    let error = failure(&home.run(&["photos", "ml", "disable"]));
    assert!(
        error.contains("cannot turn off machine learning"),
        "{error}"
    );
    assert!(
        directory.exists(),
        "local data is kept when the server refused"
    );
    on.assert();
    refused.assert();
}

#[test]
fn ml_index_index_needs_the_network() {
    let server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let error = failure(&home.run(&[
        "--offline",
        "photos",
        "ml",
        "index",
        "--cpu",
        "--pets",
        "--retry-failed",
    ]));
    assert!(
        error.contains("ml index requires network access; remove --offline"),
        "{error}"
    );
    let error = failure(&home.run(&["photos", "ml", "index", "--gpu"]));
    assert!(error.contains("unexpected argument"), "{error}");
}

#[test]
fn ml_index_index_needs_machine_learning_on() {
    let mut server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let directory = seed_ml_directory(&home);
    let off = consent(&mut server, false, 1);
    let log = home.dir.path().join("ml.log");

    let error = failure(&home.run(&["photos", "ml", "index", "--log", log.to_str().unwrap()]));
    assert!(
        error.contains(
            "machine learning is off for this account; turn it on in the Ente Photos app under Settings > Machine learning to index your photos, or run `ente photos ml enable`"
        ),
        "{error}"
    );
    assert!(!directory.exists());
    off.assert();
    let log = fs::read_to_string(log).unwrap();
    assert!(log.contains("Starting ente photos ml index"), "{log}");
    assert!(log.contains("Error: machine learning is off"), "{log}");
}

#[test]
fn ml_index_index_refuses_a_second_run_for_the_account() {
    let server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let accounts = home.dir.path().join("accounts");
    fs::create_dir_all(&accounts).unwrap();
    let running = fs::File::create(accounts.join(format!("{ACCOUNT}.ml.lock"))).unwrap();
    running.lock().unwrap();

    let error = failure(&home.run(&["photos", "ml", "index"]));
    assert!(
        error.contains(
            "ente photos ml index is already running for this account; wait for it to finish"
        ),
        "{error}"
    );
}

#[test]
fn ml_index_cluster_needs_the_network_and_no_album() {
    let server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let error = failure(&home.run(&["--offline", "photos", "ml", "cluster"]));
    assert!(
        error.contains("ml cluster requires network access; remove --offline"),
        "{error}"
    );
    let error = failure(&home.run(&["photos", "ml", "cluster", "--album", "Trips"]));
    assert!(
        error.contains("--album does not apply to ml cluster"),
        "{error}"
    );
    let error = failure(&home.run(&[
        "--offline",
        "photos",
        "people",
        "clusters",
        "--crop",
        "faces",
    ]));
    assert!(
        error.contains("--crop downloads files; it requires network access"),
        "{error}"
    );
    let error = failure(&home.run(&["photos", "people", "clusters", "--limit", "0"]));
    assert!(error.contains("--limit"), "{error}");
}

#[test]
fn ml_index_cluster_and_people_clusters_need_machine_learning_on() {
    let mut server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    for (command, purpose) in [
        (&["photos", "ml", "cluster"][..], "cluster faces"),
        (&["photos", "people", "clusters"][..], "see people"),
    ] {
        let directory = seed_ml_directory(&home);
        let off = consent(&mut server, false, 1);
        let error = failure(&home.run(command));
        assert!(
            error.contains(&format!(
                "machine learning is off for this account; turn it on in the Ente Photos app under Settings > Machine learning to {purpose}, or run `ente photos ml enable`"
            )),
            "{error}"
        );
        assert!(!directory.exists());
        off.assert();
        off.remove();
    }
}

#[test]
fn ml_index_search_needs_text_and_offline_the_model() {
    let server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    for text in ["", " \t "] {
        let error = failure(&home.run(&["photos", "ml", "search", text]));
        assert!(error.contains("supply search text"), "{error}");
    }
    let error = failure(&home.run(&["photos", "ml", "search"]));
    assert!(error.contains("<TEXT>"), "{error}");
    let error = failure(&home.run(&["photos", "ml", "search", "beach", "--limit", "0"]));
    assert!(error.contains("--limit"), "{error}");
    let error = failure(&home.run(&["--offline", "photos", "ml", "search", "beach"]));
    assert!(
        error.contains("the search model has not been downloaded; run the command online first"),
        "{error}"
    );
    assert!(!home.dir.path().join("assets").exists());
}

#[test]
fn ml_index_search_needs_machine_learning_on() {
    let mut server = Server::new();
    let home = TestHome::new();
    home.seed(&server.url());
    let directory = seed_ml_directory(&home);
    let off = consent(&mut server, false, 1);

    let error = failure(&home.run(&["photos", "ml", "search", "beach"]));
    assert!(
        error.contains(
            "machine learning is off for this account; turn it on in the Ente Photos app under Settings > Machine learning to search your photos, or run `ente photos ml enable`"
        ),
        "{error}"
    );
    assert!(!directory.exists());
    assert!(!home.dir.path().join("assets").exists());
    off.assert();
}

/// Released macOS builds are signed with the hardened runtime, which stops
/// them from loading ONNX Runtime.
#[cfg(target_os = "macos")]
#[test]
fn ml_index_a_hardened_build_stops_before_using_the_network_or_storage() {
    let home = TestHome::new();
    let binaries = tempfile::tempdir().unwrap();
    let hardened = binaries.path().join("ente");
    fs::copy(cli_binary(), &hardened).unwrap();
    let signed = Command::new("/usr/bin/codesign")
        .args(["--force", "--options", "runtime", "--sign", "-"])
        .arg(&hardened)
        .output()
        .unwrap();
    success(signed);
    let run = |args: &[&str]| {
        Command::new(&hardened)
            .env_clear()
            .env("ENTE_CLI_HOME", home.dir.path())
            .env("ENTE_CLI_VAULT_KEY", b64::encode(home.key.as_bytes()))
            .args(args)
            .stdin(Stdio::null())
            .output()
            .unwrap()
    };

    let log = home.dir.path().join("ml.log");
    for args in [
        &["photos", "ml", "index", "--log", log.to_str().unwrap()][..],
        &["photos", "ml", "search", "beach"],
        &["--offline", "photos", "ml", "search", "beach"],
    ] {
        let error = failure(&run(args));
        assert!(
            error.contains(
                "this build of ente can't load the machine learning runtime (macOS blocks it in released builds); build ente from source"
            ),
            "{error}"
        );
    }
    // There is no account: a command that gets further says so.
    assert_eq!(fs::read_dir(home.dir.path()).unwrap().count(), 0);
    let error = failure(&run(&["photos", "ml", "status"]));
    assert!(!error.contains("can't load"), "{error}");
}
