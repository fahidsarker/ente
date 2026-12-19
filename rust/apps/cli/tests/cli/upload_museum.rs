use std::{
    collections::{BTreeMap, HashSet},
    io::Read,
    path::Path,
};

use ente_test_support::{
    HARDCODED_OTT, Museum, TestResult,
    account_fixture::{TestAccount, create_account},
};

use super::*;

/// A small photo that decodes, and the placeholder thumbnail.
const JPEG: &[u8] = include_bytes!("../../../../crates/photos-upload/src/black-thumbnail.jpg");

const SIDECAR: &[u8] = br#"{
    "photoTakenTime": {"timestamp": "1500000000"},
    "geoData": {"latitude": 41.9, "longitude": 12.5},
    "description": "Forum"
}"#;

async fn log_in(origin: &str) -> TestResult<(TestAccount, TestHome)> {
    let account = create_account(origin, "cli-upload").await?;
    let home = log_in_again(origin, &account);
    Ok((account, home))
}

fn log_in_again(origin: &str, account: &TestAccount) -> TestHome {
    let home = TestHome::new();
    let credentials = json!({
        "email": account.email, "password": account.password, "otp": HARDCODED_OTT,
    });
    let args = [
        "account", "login", "--app", "photos", "--host", origin, "--input", "-",
    ];
    success(home.with_input(&args, credentials.to_string().as_bytes()));
    home
}

fn write(root: &Path, name: &str, contents: &[u8]) {
    let path = root.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

/// A photo that decodes and differs from those with another `name`.
fn photo(name: &str) -> Vec<u8> {
    [JPEG, name.as_bytes()].concat()
}

/// `size` bytes without a pattern that repeats across encryption chunks.
fn noise(size: usize) -> Vec<u8> {
    let mut state = 1u64;
    let mut bytes = Vec::with_capacity(size + 8);
    while bytes.len() < size {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        bytes.extend(state.rotate_right(23).to_le_bytes());
    }
    bytes.truncate(size);
    bytes
}

/// The command, finding video tools only in `tools`.
fn upload_command(home: &TestHome, tools: &Path, args: &[&str]) -> Command {
    let mut command = home.command(&["photos", "upload"]);
    command.args(args).env("PATH", tools);
    command
}

fn upload(home: &TestHome, tools: &Path, args: &[&str]) -> Value {
    let mut command = upload_command(home, tools, args);
    let output = success(command.args(["--yes", "--json"]).output().unwrap());
    serde_json::from_slice(&output.stdout).unwrap()
}

/// The counts of `result` that aren't zero.
fn counts(result: &Value) -> Value {
    let mut files = result["files"].as_object().unwrap().clone();
    files.retain(|_, count| *count != 0);
    files.into()
}

fn files(home: &TestHome) -> BTreeMap<String, Value> {
    let files = home.json(&["photos", "file", "list"]);
    let files = files.as_array().unwrap();
    let by_name: BTreeMap<_, _> = files
        .iter()
        .map(|file| (file["name"].as_str().unwrap().to_owned(), file.clone()))
        .collect();
    assert_eq!(by_name.len(), files.len());
    by_name
}

/// Album IDs by name.
fn albums(home: &TestHome) -> BTreeMap<String, String> {
    let albums = home.json(&["photos", "album", "list"]);
    let text = |value: &Value| value.as_str().unwrap().to_owned();
    let albums = albums.as_array().unwrap();
    let by_name: BTreeMap<_, _> = albums
        .iter()
        .map(|album| (text(&album["name"]), text(&album["id"])))
        .collect();
    assert_eq!(by_name.len(), albums.len());
    by_name
}

fn download(home: &TestHome, file: &Value) -> Vec<u8> {
    let folder = tempfile::tempdir().unwrap();
    let output = folder.path().join("original");
    success(home.run(&[
        "photos",
        "file",
        "download",
        file["id"].as_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]));
    fs::read(output).unwrap()
}

#[test]
fn uploaded_folders_become_albums_and_are_not_uploaded_twice() -> TestResult {
    Museum::run(|museum| {
        tokio::runtime::Runtime::new()?.block_on(async {
            let origin = museum.endpoint();
            let (account, home) = log_in(origin).await?;
            let no_tools = tempfile::tempdir()?;
            let no_tools = no_tools.path();
            let folder = tempfile::tempdir()?;
            let root = folder.path().join("Library");
            // Large enough to be uploaded in two parts.
            let clip = noise(21 * 1024 * 1024);
            write(&root, "root.jpg", &photo("root"));
            write(&root, "2020/Rome/a.jpg", &photo("a"));
            write(&root, "2020/Rome/a.jpg.json", SIDECAR);
            write(&root, "2021/Rome/b.jpg", &photo("b"));
            write(&root, "Takeout/metadata.json", br#"{"title": "Summer"}"#);
            write(&root, "Takeout/IMG_1.heic", b"live image");
            write(&root, "Takeout/IMG_1.heic.json", SIDECAR);
            write(&root, "Takeout/IMG_1.mov", b"live video");
            write(&root, "Clips/clip.mp4", &clip);
            write(&root, "notes.txt", b"ignored");
            write(&root, "document.pdf", b"unsupported");
            write(&root, "empty.jpg", b"");
            write(&root, ".hidden.jpg", &photo("hidden"));
            write(&root, ".cache/cached.jpg", &photo("cached"));
            let path = root.to_str().unwrap();

            // A dry run shows the plan and changes nothing.
            let mut command = upload_command(&home, no_tools, &[path, "--dry-run", "--no-input"]);
            let output = success(command.output()?);
            assert_eq!(
                String::from_utf8(output.stdout)?,
                "Would upload 5 files to 4 albums; 0 unchanged, 2 skipped, 0 failed.\n"
            );
            let plan = String::from_utf8(output.stderr)?;
            for expected in [
                "Rome",
                "Summer",
                "document.pdf: unsupported.",
                "empty.jpg: empty.",
                "Skipping 2 hidden files and folders.",
                "Warning: ffmpeg and ffprobe not found on PATH. 1 video will get",
            ] {
                assert!(plan.contains(expected), "{expected}: {plan}");
            }
            assert!(albums(&home).is_empty());
            assert!(files(&home).is_empty());

            let result = upload(&home, no_tools, &[path]);
            assert_eq!(result["complete"], true);
            assert_eq!(
                counts(&result),
                // The clip, and the image of the Live Photo that isn't one.
                json!({"total": 5, "uploaded": 5, "placeholderThumbnails": 2})
            );
            assert_eq!(result["hidden"], 2);
            assert_eq!(result["skipped"].as_array().unwrap().len(), 2);
            assert_eq!(museum.object_store().multipart_uploads(), 1);

            let album_ids = albums(&home);
            let names: Vec<_> = album_ids.keys().map(String::as_str).collect();
            assert_eq!(names, ["Clips", "Library", "Rome", "Summer"]);
            for album in result["albums"].as_array().unwrap() {
                assert_eq!(album["id"], album_ids[album["name"].as_str().unwrap()]);
                assert_eq!(album["new"], true);
            }
            let uploaded = files(&home);
            assert_eq!(uploaded.len(), 5);
            for (name, kind, album, contents) in [
                ("root.jpg", "image", "Library", photo("root")),
                ("a.jpg", "image", "Rome", photo("a")),
                ("b.jpg", "image", "Rome", photo("b")),
                ("clip.mp4", "video", "Clips", clip),
            ] {
                let file = &uploaded[name];
                assert_eq!(file["type"], kind, "{name}");
                assert_eq!(file["albumIds"], json!([album_ids[album]]), "{name}");
                assert!(download(&home, file) == contents, "{name}");
            }
            let live = &uploaded["IMG_1.heic"];
            assert_eq!(live["type"], "livephoto");
            assert_eq!(live["albumIds"], json!([album_ids["Summer"]]));
            let mut halves = zip::ZipArchive::new(std::io::Cursor::new(download(&home, live)))?;
            for (name, contents) in [("image.heic", "live image"), ("video.mov", "live video")] {
                let mut half = String::new();
                halves.by_name(name)?.read_to_string(&mut half)?;
                assert_eq!(half, contents);
            }
            for name in ["a.jpg", "IMG_1.heic"] {
                let file = &uploaded[name];
                assert_eq!(file["createdAt"], "2017-07-14T02:40:00.000000Z", "{name}");
                assert_eq!(file["caption"], "Forum", "{name}");
                assert_eq!(
                    file["location"],
                    json!({"latitude": 41.9, "longitude": 12.5}),
                    "{name}"
                );
            }
            assert_eq!(uploaded["b.jpg"]["location"], Value::Null);

            // The next run finds nothing to do.
            let result = upload(&home, no_tools, &[path]);
            assert_eq!(result["complete"], true);
            assert_eq!(counts(&result), json!({"total": 5, "unchanged": 5}));

            // A copy in another folder is the same file in one more album.
            write(&root, "Copies/root.jpg", &photo("root"));
            let result = upload(&home, no_tools, &[path]);
            assert_eq!(
                counts(&result),
                json!({"total": 6, "addedToAlbum": 1, "unchanged": 5})
            );
            let added = files(&home);
            assert_eq!(added.len(), 5);
            assert_eq!(added["root.jpg"]["id"], uploaded["root.jpg"]["id"]);
            let root_albums: HashSet<_> = added["root.jpg"]["albumIds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_str().unwrap().to_owned())
                .collect();
            let album_ids = albums(&home);
            assert_eq!(
                root_albums,
                HashSet::from([album_ids["Library"].clone(), album_ids["Copies"].clone()])
            );

            let result = upload(&home, no_tools, &[path, "--album", "Everything"]);
            assert_eq!(result["albums"].as_array().unwrap().len(), 1);
            assert_eq!(
                counts(&result),
                json!({"total": 6, "addedToAlbum": 5, "alreadyUploaded": 1})
            );
            let everything = home.json(&["photos", "file", "list", "--album", "Everything"]);
            assert_eq!(everything.as_array().unwrap().len(), 5);

            // Another computer has no record of these uploads, but finds them.
            let other = log_in_again(origin, &account);
            let result = upload(&other, no_tools, &[path]);
            assert_eq!(result["complete"], true);
            assert_eq!(counts(&result), json!({"total": 6, "alreadyUploaded": 6}));
            assert_eq!(files(&other).len(), 5);
            assert_eq!(museum.object_store().multipart_uploads(), 1);
            Ok(())
        })
    })
}

#[cfg(unix)]
#[test]
fn videos_use_installed_tools_or_placeholder_thumbnails() -> TestResult {
    use std::os::unix::fs::PermissionsExt;

    use ente_collections::client;
    use ente_core::crypto::Header;
    use image::{ImageFormat, Rgb, RgbImage};

    Museum::run_async(|origin| async move {
        let (account, home) = log_in(&origin).await?;
        let tools = tempfile::tempdir()?;
        let folder = tempfile::tempdir()?;
        let path = folder.path().to_str().unwrap();
        write(folder.path(), "Videos/without.mp4", b"first video");
        let mut command = upload_command(&home, tools.path(), &[path, "--yes"]);
        let output = success(command.output()?);
        let stderr = String::from_utf8(output.stderr)?;
        assert!(
            stderr.contains(
                "Warning: ffmpeg and ffprobe not found on PATH. 1 video will get a placeholder thumbnail and no duration"
            ),
            "{stderr}"
        );
        assert!(
            String::from_utf8(output.stdout)?
                .ends_with("1 uploaded file has a placeholder thumbnail.\n")
        );

        let frame = tools.path().join("frame.png");
        RgbImage::from_pixel(1440, 720, Rgb([200, 20, 20]))
            .save_with_format(&frame, ImageFormat::Png)?;
        let probed = json!({
            "format": {"duration": "12.4", "tags": {
                "creation_time": "2019-05-06T07:08:09.000000Z", "location": "+48.8566+002.3522/",
            }},
            "streams": [{"width": 1920, "height": 1080}],
        });
        let video = fs::canonicalize(folder.path())?.join("Videos/with.mp4");
        let video = video.display();
        // They only answer to the arguments the real tools need.
        for (tool, args, answer) in [
            (
                "ffmpeg",
                format!("*\" -i file:{video} -ss 00:00:01 \"*\" -c:v png -f image2pipe pipe:1\""),
                format!("exec /bin/cat '{}'", frame.display()),
            ),
            (
                "ffprobe",
                format!(
                    "*\" -print_format json -show_format -show_streams -select_streams v:0 -i file:{video}\""
                ),
                format!("printf '%s' '{probed}'"),
            ),
        ] {
            let script = format!(
                "#!/bin/sh\ncase \"$*\" in\n-version) ;;\n{args}) {answer} ;;\n*) exit 1 ;;\nesac\n"
            );
            let tool = tools.path().join(tool);
            fs::write(&tool, script)?;
            fs::set_permissions(&tool, fs::Permissions::from_mode(0o755))?;
        }
        write(folder.path(), "Videos/with.mp4", b"second video");
        let mut command = upload_command(&home, tools.path(), &[path, "--yes", "--json"]);
        let output = success(command.output()?);
        assert!(!String::from_utf8(output.stderr)?.contains("Warning"));
        let result: Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(
            counts(&result),
            json!({"total": 2, "uploaded": 1, "unchanged": 1})
        );

        let listed = files(&home);
        let with = &listed["with.mp4"];
        assert_eq!(with["createdAt"], "2019-05-06T07:08:09.000000Z");
        // Rounded up, as on desktop.
        assert_eq!(with["durationSeconds"], 13);
        assert_eq!(with["width"], 1920);
        assert_eq!(with["height"], 1080);
        assert_eq!(
            with["location"],
            json!({"latitude": 48.8566, "longitude": 2.3522})
        );
        assert_eq!(listed["without.mp4"]["durationSeconds"], Value::Null);

        // As other clients read them.
        let session = account.session(&origin, "ente-cli-upload-e2e")?;
        let album = client::diff(&session, 0).await?.collections;
        let album = album.first().ok_or("no album")?;
        let album_key = album.open_key(&session)?;
        let mut thumbnails = BTreeMap::new();
        for file in client::files_diff(&session, album.id, 0).await?.files {
            let key = file.open_key(&album_key)?;
            let decrypt = |data: &[u8], header: &str| -> TestResult<Vec<u8>> {
                let header = Header::try_from_slice(&b64::decode(header)?)?;
                Ok(blob::decrypt(data, &header, &key)?)
            };
            let metadata = file.metadata.encrypted_data.as_ref().ok_or("no metadata")?;
            let metadata = decrypt(&b64::decode(metadata)?, &file.metadata.decryption_header)?;
            let metadata: Value = serde_json::from_slice(&metadata)?;

            let signed = session
                .api
                .get(&format!("/files/preview/v2/{}", file.id))
                .send();
            let signed: Value = signed.await?.error_for_code().await?.json().await?;
            let thumbnail = reqwest::get(signed["url"].as_str().unwrap()).await?;
            let thumbnail = thumbnail.error_for_status()?.bytes().await?;
            let header = file.extra["thumbnail"]["decryptionHeader"].as_str();
            let thumbnail = decrypt(&thumbnail, header.ok_or("no thumbnail header")?)?;
            thumbnails.insert(
                metadata["title"].as_str().unwrap().to_owned(),
                (metadata["hasStaticThumbnail"] == true, thumbnail),
            );
        }
        assert_eq!(thumbnails.len(), 2);
        // Other clients replace thumbnails marked as static.
        let (is_static, thumbnail) = &thumbnails["without.mp4"];
        assert!(is_static);
        assert!(thumbnail == JPEG);
        let (is_static, thumbnail) = &thumbnails["with.mp4"];
        assert!(!is_static);
        let thumbnail = image::load_from_memory_with_format(thumbnail, ImageFormat::Jpeg)?;
        let thumbnail = thumbnail.to_rgb8();
        assert_eq!(thumbnail.dimensions(), (720, 360));
        let [red, green, blue] = thumbnail.get_pixel(360, 180).0;
        assert!(red > 180 && green < 50 && blue < 50, "{red} {green} {blue}");
        Ok(())
    })
}

#[cfg(unix)]
#[test]
fn interrupted_uploads_continue_with_the_next_run() -> TestResult {
    use std::{
        io::{BufRead, BufReader},
        sync::mpsc::{Receiver, channel},
        time::Duration,
    };

    use crate::export_process::ExportChild;

    const SIZE: usize = 100_000;
    Museum::run(|museum| {
        tokio::runtime::Runtime::new()?.block_on(async {
            let (_, home) = log_in(museum.endpoint()).await?;
            let no_tools = tempfile::tempdir()?;
            let no_tools = no_tools.path();
            let folder = tempfile::tempdir()?;
            for index in 0..5 {
                let photo = [photo(&index.to_string()), noise(SIZE)].concat();
                write(folder.path(), &format!("Many/{index}.jpg"), &photo);
            }
            let path = folder.path().to_str().unwrap();
            let args = [path, "--yes", "--json", "-j", "2"];
            let start = || -> TestResult<(ExportChild, Receiver<String>)> {
                let mut child = ExportChild::spawn(&mut upload_command(&home, no_tools, &args))?;
                let stderr = BufReader::new(child.stderr.take().unwrap());
                let (send, lines) = channel();
                std::thread::spawn(move || {
                    for line in stderr.lines().map_while(Result::ok) {
                        let _ = send.send(line);
                    }
                });
                Ok((child, lines))
            };
            let interrupt = |child: &ExportChild| {
                let id = child.id().to_string();
                success(Command::new("kill").args(["-INT", &id]).output().unwrap());
            };
            let wait_for = |lines: &Receiver<String>, expected: &str| -> TestResult {
                while !lines
                    .recv_timeout(Duration::from_secs(60))
                    .map_err(|error| format!("waiting for {expected:?}: {error}"))?
                    .starts_with(expected)
                {}
                Ok(())
            };

            // The second Ctrl-C doesn't wait for the files being uploaded.
            let held = museum.object_store().hold_writes(SIZE as u64);
            let (child, stderr) = start()?;
            held.wait_for(2);
            let second = ExportChild::spawn(&mut upload_command(&home, no_tools, &args))?;
            assert!(failure(&second.wait_with_output()?).contains("another upload is running"));
            assert_eq!(albums(&home).len(), 1);
            interrupt(&child);
            wait_for(&stderr, "Stopping once the files being uploaded are done")?;
            interrupt(&child);
            wait_for(&stderr, "Error: upload interrupted")?;
            let output = child.wait_with_output()?;
            assert_eq!(output.status.code(), Some(1));
            assert!(output.stdout.is_empty());
            drop(held);
            assert!(files(&home).is_empty());

            // The first one does.
            let held = museum.object_store().hold_writes(SIZE as u64);
            let (child, stderr) = start()?;
            held.wait_for(2);
            interrupt(&child);
            wait_for(&stderr, "Stopping once the files being uploaded are done")?;
            drop(held);
            wait_for(
                &stderr,
                "Error: upload interrupted; the next run continues where it left off",
            )?;
            let output = child.wait_with_output()?;
            assert_eq!(output.status.code(), Some(1));
            let result: Value = serde_json::from_slice(&output.stdout)?;
            assert_eq!(result["stopped"], "interrupted");
            assert_eq!(result["complete"], false);
            assert_eq!(
                counts(&result),
                json!({"total": 5, "uploaded": 2, "remaining": 3})
            );
            let before = files(&home);
            assert_eq!(before.len(), 2);

            let result = upload(&home, no_tools, &[path]);
            assert_eq!(result["complete"], true);
            assert_eq!(
                counts(&result),
                json!({"total": 5, "uploaded": 3, "unchanged": 2})
            );
            let after = files(&home);
            assert_eq!(after.len(), 5);
            for (name, file) in before {
                assert_eq!(after[&name]["id"], file["id"]);
            }
            Ok(())
        })
    })
}

#[test]
fn full_storage_stops_the_upload_until_there_is_room() -> TestResult {
    Museum::run(|museum| {
        tokio::runtime::Runtime::new()?.block_on(async {
            let (account, home) = log_in(museum.endpoint()).await?;
            let no_tools = tempfile::tempdir()?;
            let no_tools = no_tools.path();
            let folder = tempfile::tempdir()?;
            let path = folder.path().to_str().unwrap();
            let use_storage = |bytes: i64| {
                museum.execute_sql(&format!(
                    "UPDATE usage SET storage_consumed = {bytes} WHERE user_id = {}",
                    account.user_id
                ))
            };
            write(folder.path(), "Album/1.jpg", &photo("1"));
            upload(&home, no_tools, &[path]);

            use_storage(1 << 40)?;
            write(folder.path(), "Album/2.jpg", &photo("2"));
            write(folder.path(), "Album/3.jpg", &photo("3"));
            let mut command = upload_command(&home, no_tools, &[path, "--yes", "--json"]);
            let output = command.output()?;
            assert!(failure(&output).contains("storage limit exceeded; free up space"));
            let result: Value = serde_json::from_slice(&output.stdout)?;
            assert_eq!(result["stopped"], "storageLimitExceeded");
            assert_eq!(
                counts(&result),
                json!({"total": 3, "unchanged": 1, "remaining": 2})
            );

            use_storage(0)?;
            let result = upload(&home, no_tools, &[path]);
            assert_eq!(
                counts(&result),
                json!({"total": 3, "uploaded": 2, "unchanged": 1})
            );
            Ok(())
        })
    })
}

#[cfg(unix)]
#[test]
fn uploads_ask_for_confirmation_in_a_terminal() -> TestResult {
    Museum::run_async(|origin| async move {
        let (_, home) = log_in(&origin).await?;
        let folder = tempfile::tempdir()?;
        write(folder.path(), "Album/1.jpg", &photo("1"));
        for (answer, uploaded) in [("decline", 0), ("confirm", 1)] {
            let output = Command::new("python3")
                .arg(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/cli/upload_prompt.py"
                ))
                .arg(cli_binary())
                .arg(folder.path())
                .arg(answer)
                .env_clear()
                .env("ENTE_CLI_HOME", home.dir.path())
                .env("ENTE_CLI_VAULT_KEY", b64::encode(home.key.as_bytes()))
                .output()?;
            assert!(
                output.status.success(),
                "{answer}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(albums(&home).len(), uploaded, "{answer}");
            assert_eq!(files(&home).len(), uploaded, "{answer}");
        }
        Ok(())
    })
}
