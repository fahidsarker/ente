use reqwest::Method;

use super::{
    people::{api, create_people_key, save_person},
    rewind::{face_id, save_ml},
    *,
};
use crate::discover::{encrypted_ml_data, ml_directory};

async fn ml_enabled(origin: &str, owner: &AuthenticatedAccount) -> bool {
    let flags: Value = api(Method::GET, origin, owner, "/remote-store/feature-flags")
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    flags["faceSearchEnabled"].as_bool().unwrap_or(false)
}

fn status(home: &TestHome, args: &[&str]) -> Value {
    let mut command = vec!["photos", "ml", "status"];
    command.extend(args);
    home.json(&command)
}

#[test]
fn ml_index_enable_status_and_disable_against_museum() -> TestResult {
    Museum::run_async(|origin| async move {
        let email = format!("ml-status-{}@example.org", Uuid::new_v4());
        let owner = create_account(&origin, &email).await;
        let home = TestHome::new();
        login(&home, "photos", &email, &["--host", &origin]);
        let consent_off = "machine learning is off for this account; turn it on in the Ente Photos app under Settings > Machine learning to see machine learning status, or run `ente photos ml enable`";
        assert!(failure(&home.run(&["photos", "ml", "status"])).contains(consent_off));

        assert_eq!(
            home.json(&["photos", "ml", "enable"]),
            json!({"enabled": true, "changed": true})
        );
        assert!(ml_enabled(&origin, &owner).await);
        let output = success(home.run(&["photos", "ml", "enable"]));
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "Machine learning is already on for this account.\n"
        );

        let (trips, trips_key) = create_album(&origin, &owner, "Trips", "album").await;
        let (phone, phone_key) = create_album(&origin, &owner, "Phone", "album").await;
        let mut files = Vec::new();
        for (album, collection_key, title, file_type) in [
            (trips, &trips_key, "Ada.jpg", 0),
            (trips, &trips_key, "Clip.mp4", 1),
            (phone, &phone_key, "Screenshot.png", 0),
        ] {
            let metadata = json!({"title": title, "fileType": file_type, "creationTime": 1_700_000_000_000_000i64});
            files.push(
                upload_fixture(
                    &origin,
                    &owner,
                    album,
                    collection_key,
                    title.as_bytes(),
                    metadata,
                )
                .await,
            );
        }
        let (ada_photo, ada_key) = &files[0];
        save_ml(&origin, &owner, *ada_photo, ada_key, 0, &[1, 2]).await;
        let people_key = create_people_key(&origin, &owner).await;
        save_person(
            &origin,
            &owner,
            &people_key,
            None,
            &json!({"name": "Ada", "assigned": [{"id": "cluster_ada", "faces": [face_id(*ada_photo, 1)]}]}),
        )
        .await;
        save_person(
            &origin,
            &owner,
            &people_key,
            None,
            &json!({"name": "", "assigned": []}),
        )
        .await;

        let everything = json!({
            "files": 3,
            "indexed": 1,
            "waiting": 2,
            "failed": 0,
            "petsIndexed": 0,
            "faces": 2,
            "clusters": 0,
            "namedPeople": 1,
            "failures": [],
        });
        assert_eq!(status(&home, &[]), everything);
        assert_eq!(
            status(&home, &["--album", "Phone"]),
            json!({
                "files": 1,
                "indexed": 0,
                "waiting": 1,
                "failed": 0,
                "petsIndexed": 0,
                "faces": 0,
                "clusters": 0,
                "namedPeople": 1,
                "failures": [],
            })
        );
        assert_eq!(
            home.json(&["--offline", "photos", "ml", "status"]),
            everything
        );
        let table =
            String::from_utf8(success(home.run(&["photos", "ml", "status"])).stdout).unwrap();
        for line in [
            "Files         3",
            "Indexed       1",
            "Waiting       2",
            "Failed        0",
            "Pets indexed  0",
            "Faces         2",
            "Clusters      0",
            "Named people  1",
        ] {
            assert!(table.contains(line), "{table}");
        }

        let directory = ml_directory(&home);
        assert!(directory.exists());
        assert_eq!(
            home.json(&["photos", "ml", "disable"]),
            json!({"enabled": false, "changed": true})
        );
        assert!(!ml_enabled(&origin, &owner).await);
        assert!(!directory.exists());
        assert!(failure(&home.run(&["photos", "ml", "status"])).contains(consent_off));
        let error = failure(&home.run(&["--offline", "photos", "people", "list"]));
        assert!(error.contains("no local people data"), "{error}");
        let output = success(home.run(&["photos", "ml", "disable"]));
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "Machine learning was already off for this account; removed the people and machine learning data on this device.\n"
        );
        Ok(())
    })
}

#[test]
fn ml_index_skips_indexed_files_without_models_and_updates_people() -> TestResult {
    Museum::run_async(|origin| async move {
        let email = format!("ml-index-{}@example.org", Uuid::new_v4());
        let owner = create_account(&origin, &email).await;
        let home = TestHome::new();
        login(&home, "photos", &email, &["--host", &origin]);
        let error = failure(&home.run(&["photos", "ml", "index"]));
        assert!(error.contains("to index your photos"), "{error}");
        success(home.run(&["photos", "ml", "enable"]));

        let (album, album_key) = create_album(&origin, &owner, "Trips", "album").await;
        let mut files = Vec::new();
        for title in ["Ada.jpg", "Ada again.jpg"] {
            let metadata =
                json!({"title": title, "fileType": 0, "creationTime": 1_700_000_000_000_000i64});
            files.push(
                upload_fixture(
                    &origin,
                    &owner,
                    album,
                    &album_key,
                    title.as_bytes(),
                    metadata,
                )
                .await,
            );
        }
        for (position, (file, key)) in files.iter().enumerate() {
            save_ml(&origin, &owner, *file, key, position, &[1]).await;
        }
        let people_key = create_people_key(&origin, &owner).await;
        save_person(
            &origin,
            &owner,
            &people_key,
            None,
            &json!({"name": "Ada", "assigned": [{"id": "cluster_ada", "faces": [face_id(files[0].0, 1)]}]}),
        )
        .await;

        let log = home.dir.path().join("ml.log");
        let summary = home.json(&["photos", "ml", "index", "--log", log.to_str().unwrap()]);
        assert_eq!(summary["files"], 2, "{summary}");
        assert_eq!(summary["selected"], 0, "{summary}");
        assert_eq!(summary["alreadyIndexed"], 2, "{summary}");
        assert_eq!(summary["indexed"], 0, "{summary}");
        assert_eq!(summary["complete"], true, "{summary}");
        assert_eq!(summary["stopped"], Value::Null, "{summary}");
        assert_eq!(summary["peopleUpdated"], 1, "{summary}");
        assert!(
            !home.dir.path().join("assets").exists(),
            "no models are downloaded when nothing needs indexing"
        );
        let log = fs::read_to_string(log).unwrap();
        for line in [
            "Starting ente photos ml index",
            "Nothing to index",
            "Already indexed: 2 files.",
            "Finished.",
        ] {
            assert!(log.contains(line), "{log}");
        }
        let people = home.json(&["photos", "people", "list"]);
        assert_eq!(people[0]["name"], "Ada", "{people}");
        assert_eq!(people[0]["fileCount"], 2, "{people}");

        let summary = home.json(&["photos", "ml", "index"]);
        assert_eq!(
            summary["peopleUpdated"], 0,
            "a second run changes nothing: {summary}"
        );
        let text = String::from_utf8(success(home.run(&["photos", "ml", "index"])).stdout).unwrap();
        assert_eq!(text, "Already indexed: 2 files.\n");
        Ok(())
    })
}

/// A face embedding along `axis`, nudged by `noise`.
fn face_embedding(axis: usize, noise: f32) -> Vec<f32> {
    let mut embedding = vec![0.0f32; 192];
    embedding[axis] = 1.0;
    embedding[100] = noise;
    embedding
}

/// Saves `mldata` for `file_id` with one face, in the middle of the photo.
async fn save_face(
    origin: &str,
    owner: &AuthenticatedAccount,
    file_id: i64,
    key: &Key,
    embedding: Vec<f32>,
) {
    let data = json!({
        "face": {"version": 1, "client": "ente-cli-cluster-test", "width": 400, "height": 300, "faces": [{
            "faceID": face_id(file_id, 1),
            "embedding": embedding,
            "score": 0.9,
            "blur": 120.0,
            "detection": {
                "box": {"x": 0.3, "y": 0.2, "width": 0.4, "height": 0.5},
                "landmarks": [
                    {"x": 0.4, "y": 0.35},
                    {"x": 0.6, "y": 0.35},
                    {"x": 0.5, "y": 0.45},
                    {"x": 0.42, "y": 0.58},
                    {"x": 0.58, "y": 0.58},
                ],
            },
        }]},
        "clip": {"version": 1, "client": "ente-cli-cluster-test", "embedding": vec![0.0f32; 512]},
    });
    let mut body = encrypted_ml_data(key, &data);
    body["fileID"] = json!(file_id);
    body["type"] = json!("mldata");
    api(Method::PUT, origin, owner, "/files/data")
        .json(&body)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
}

#[test]
fn ml_index_cluster_updates_named_people_and_lists_unnamed_clusters() -> TestResult {
    Museum::run_async(|origin| async move {
        let email = format!("ml-cluster-{}@example.org", Uuid::new_v4());
        let owner = create_account(&origin, &email).await;
        let home = TestHome::new();
        login(&home, "photos", &email, &["--host", &origin]);
        success(home.run(&["photos", "ml", "enable"]));

        let mut photo = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(400, 300, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 90])
        }))
        .write_to(&mut photo, image::ImageFormat::Png)
        .unwrap();
        let (trips, trips_key) = create_album(&origin, &owner, "Trips", "album").await;
        let (phone, phone_key) = create_album(&origin, &owner, "Phone", "album").await;
        let mut files = Vec::new();
        // Ada three times, someone else twice and a stranger once.
        for (index, (album, album_key, axis)) in [
            (trips, &trips_key, 0),
            (trips, &trips_key, 0),
            (trips, &trips_key, 0),
            (trips, &trips_key, 1),
            (phone, &phone_key, 1),
            (trips, &trips_key, 2),
        ]
        .into_iter()
        .enumerate()
        {
            let metadata = json!({"title": format!("{index}.png"), "fileType": 0, "creationTime": 1_700_000_000_000_000i64 + index as i64});
            let (file, key) =
                upload_fixture(&origin, &owner, album, album_key, photo.get_ref(), metadata).await;
            let noise = 0.01 * index as f32;
            save_face(&origin, &owner, file, &key, face_embedding(axis, noise)).await;
            files.push(file);
        }
        let people_key = create_people_key(&origin, &owner).await;
        save_person(
            &origin,
            &owner,
            &people_key,
            None,
            &json!({"name": "Ada", "assigned": [{"id": "cluster_ada", "faces": [face_id(files[0], 1)]}], "futureKey": 1}),
        )
        .await;

        let output = success(home.run(&["photos", "people", "clusters"]));
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "No unnamed clusters on this device; run ente photos ml cluster or ente photos ml index to group new faces.\n"
        );

        let summary = home.json(&["photos", "ml", "cluster"]);
        assert_eq!(summary["complete"], true, "{summary}");
        assert_eq!(summary["faces"], 6, "{summary}");
        assert_eq!(summary["peopleUpdated"], 1, "{summary}");
        assert_eq!(summary["peopleConflicts"], 0, "{summary}");
        assert_eq!(summary["unnamedClusters"], 1, "{summary}");
        assert!(
            summary["clusteredFaces"].as_u64().unwrap() >= 4,
            "{summary}"
        );
        let people = home.json(&["photos", "people", "list"]);
        assert_eq!(people[0]["name"], "Ada", "{people}");
        assert_eq!(
            people[0]["fileCount"], 3,
            "Ada now has the new faces on the server: {people}"
        );

        let summary = home.json(&["photos", "ml", "cluster"]);
        assert_eq!(
            (
                summary["peopleUpdated"].clone(),
                summary["clusteredFaces"].clone()
            ),
            (json!(0), json!(0)),
            "a second run changes nothing: {summary}"
        );
        let text =
            String::from_utf8(success(home.run(&["photos", "ml", "cluster"])).stdout).unwrap();
        assert_eq!(
            text,
            "No new faces to cluster.
1 cluster without a name; see ente photos people clusters.
"
        );

        let clusters = home.json(&["photos", "people", "clusters"]);
        let listed = clusters.as_array().unwrap();
        assert_eq!(listed.len(), 1, "{clusters}");
        let cluster = &listed[0];
        let id = cluster["id"].as_str().unwrap().to_owned();
        assert_ne!(id, "cluster_ada");
        assert_eq!(cluster["faceCount"], 2, "{clusters}");
        assert_eq!(cluster["fileCount"], 2, "{clusters}");
        assert_eq!(cluster["newestFileId"], files[3].max(files[4]).to_string());
        assert!(cluster.get("crop").is_none(), "{clusters}");
        assert_eq!(
            home.json(&["--offline", "photos", "people", "clusters"]),
            clusters
        );
        // One of the two faces is in Phone.
        assert_eq!(
            home.json(&["photos", "people", "clusters", "--album", "Phone"]),
            json!([])
        );
        let table =
            String::from_utf8(success(home.run(&["photos", "people", "clusters"])).stdout).unwrap();
        assert!(table.starts_with("CLUSTER"), "{table}");
        assert!(table.contains(&id), "{table}");

        let faces = home.dir.path().join("faces");
        let path = faces.join(format!("{id}.jpg"));
        // A link where the crop goes is replaced, not written through.
        let elsewhere = home.dir.path().join("elsewhere.txt");
        fs::write(&elsewhere, "keep").unwrap();
        #[cfg(unix)]
        {
            fs::create_dir_all(&faces).unwrap();
            std::os::unix::fs::symlink(&elsewhere, &path).unwrap();
        }
        let output = success(home.run(&[
            "photos",
            "people",
            "clusters",
            "--json",
            "--crop",
            faces.to_str().unwrap(),
        ]));
        let cropped: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(cropped[0]["crop"], path.to_str().unwrap(), "{cropped}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("Wrote 1 face crop to"),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let jpeg = fs::read(&path).unwrap();
        assert_eq!(&jpeg[..3], b"\xff\xd8\xff");
        let crop = image::load_from_memory(&jpeg).unwrap();
        assert!(crop.width() > 0 && crop.height() > 0);
        assert!(!fs::symlink_metadata(&path).unwrap().is_symlink());
        assert_eq!(fs::read_to_string(&elsewhere).unwrap(), "keep");

        // Named in another app under its own cluster ID, without clustering again.
        save_person(
            &origin,
            &owner,
            &people_key,
            None,
            &json!({"name": "Grace", "assigned": [{"id": "cluster_grace", "faces": [face_id(files[3], 1), face_id(files[4], 1)]}]}),
        )
        .await;
        assert_eq!(home.json(&["photos", "people", "clusters"]), json!([]));
        Ok(())
    })
}

/// The decrypted `mldata` the server holds for `file_id`.
#[cfg(feature = "ml-assets")]
async fn remote_ml(origin: &str, owner: &AuthenticatedAccount, file_id: i64, key: &Key) -> Value {
    remote_ml_at(origin, owner, file_id, key).await.0
}

/// The decrypted `mldata` the server holds for `file_id`, and when it was
/// last written.
#[cfg(feature = "ml-assets")]
async fn remote_ml_at(
    origin: &str,
    owner: &AuthenticatedAccount,
    file_id: i64,
    key: &Key,
) -> (Value, i64) {
    use std::io::Read;

    let response: Value = api(Method::POST, origin, owner, "/files/data/fetch")
        .json(&json!({"fileIDs": [file_id], "type": "mldata"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let sealed = &response["data"][0];
    let encrypted = b64::decode(sealed["encryptedData"].as_str().unwrap()).unwrap();
    let header = b64::decode(sealed["decryptionHeader"].as_str().unwrap()).unwrap();
    let header = Header::try_from_slice(&header).unwrap();
    let compressed = blob::decrypt(&encrypted, &header, key).unwrap();
    let mut json = String::new();
    flate2::read::GzDecoder::new(compressed.as_slice())
        .read_to_string(&mut json)
        .unwrap();
    (
        serde_json::from_str(&json).unwrap(),
        sealed["updatedAt"].as_i64().unwrap(),
    )
}

/// Saves `mldata` as the Ente Photos app writes it for a `width`×`height`
/// photo: `faces`, or the "no face" entry when there are none.
#[cfg(feature = "ml-assets")]
async fn save_phone_ml(
    origin: &str,
    owner: &AuthenticatedAccount,
    file_id: i64,
    key: &Key,
    (width, height): (u32, u32),
    faces: &[(usize, [f64; 4])],
) {
    let mut faces: Vec<Value> = faces
        .iter()
        .map(|&(person, [x, y, w, h])| {
            json!({
                "faceID": face_id(file_id, person),
                "embedding": vec![0.1; 192],
                "score": 0.9,
                "blur": 120.5,
                "detection": {
                    "box": {"x": x, "y": y, "width": w, "height": h},
                    "landmarks": [
                        {"x": x + 0.2 * w, "y": y + 0.3 * h},
                        {"x": x + 0.8 * w, "y": y + 0.3 * h},
                        {"x": x + 0.5 * w, "y": y + 0.55 * h},
                        {"x": x + 0.3 * w, "y": y + 0.8 * h},
                        {"x": x + 0.7 * w, "y": y + 0.8 * h},
                    ],
                },
            })
        })
        .collect();
    if faces.is_empty() {
        faces.push(json!({
            "faceID": format!("{file_id}_0_0_0_0"),
            "embedding": [],
            "detection": {"box": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}, "landmarks": []},
            "score": 0.0,
            "blur": 0.0,
        }));
    }
    let data = json!({
        "face": {"version": 1, "client": "io.ente.photos/1.2.3", "flags": 1, "width": width, "height": height, "faces": faces},
        "clip": {"version": 1, "client": "io.ente.photos/1.2.3", "embedding": vec![0.0442; 512]},
    });
    let mut body = encrypted_ml_data(key, &data);
    body["fileID"] = json!(file_id);
    body["type"] = json!("mldata");
    api(Method::PUT, origin, owner, "/files/data")
        .json(&body)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
}

/// Lets `home` use the models and runtime cached for the ente-ml tests.
#[cfg(all(feature = "ml-assets", unix))]
fn link_assets(home: &TestHome) -> std::path::PathBuf {
    let cache = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.cache/assets");
    fs::create_dir_all(&cache).unwrap();
    std::os::unix::fs::symlink(&cache, home.dir.path().join("assets")).unwrap();
    cache
}

#[cfg(all(feature = "ml-assets", unix))]
#[test]
fn ml_index_search_finds_the_best_matches_first() -> TestResult {
    Museum::run_async(|origin| async move {
        let email = format!("ml-search-{}@example.org", Uuid::new_v4());
        let owner = create_account(&origin, &email).await;
        let home = TestHome::new();
        let assets = link_assets(&home);
        login(&home, "photos", &email, &["--host", &origin]);
        success(home.run(&["photos", "ml", "enable"]));

        // Stand-ins for photos: what the text model makes of a phrase.
        let model = ente_photos_ml::runtime::prepare_clip_text(&assets, |_| {}).await?;
        let beach = ente_photos_ml::search::embed_text(&model, "a sunny beach")?;
        let coast = ente_photos_ml::search::embed_text(&model, "a rocky coast by the sea")?;
        drop(model);
        let opposite: Vec<f32> = beach.iter().map(|value| -value).collect();

        let (trips, trips_key) = create_album(&origin, &owner, "Trips", "album").await;
        let (phone, phone_key) = create_album(&origin, &owner, "Phone", "album").await;
        let mut files = Vec::new();
        for (album, album_key, title, embedding) in [
            (trips, &trips_key, "coast.jpg", Some(&coast)),
            (trips, &trips_key, "beach.jpg", Some(&beach)),
            (trips, &trips_key, "receipt.jpg", Some(&opposite)),
            (phone, &phone_key, "also beach.jpg", Some(&beach)),
            (phone, &phone_key, "a sunny beach.jpg", None),
        ] {
            let metadata =
                json!({"title": title, "fileType": 0, "creationTime": 1_700_000_000_000_000i64});
            let (file, key) = upload_fixture(
                &origin,
                &owner,
                album,
                album_key,
                title.as_bytes(),
                metadata,
            )
            .await;
            if let Some(embedding) = embedding {
                let mut body = crate::discover::encrypted_ml_data(
                    &key,
                    &json!({"clip": {"version": 1, "client": "ente-cli-search-test", "embedding": embedding}}),
                );
                body["fileID"] = json!(file);
                body["type"] = json!("mldata");
                api(Method::PUT, &origin, &owner, "/files/data")
                    .json(&body)
                    .send()
                    .await?
                    .error_for_status()?;
            }
            files.push(file.to_string());
        }

        let search = [
            "photos",
            "ml",
            "search",
            "A sunny beach",
            "--album",
            "Trips",
        ];
        let found = home.json(&search);
        assert_eq!(found.as_array().unwrap().len(), 2, "{found}");
        assert_eq!(found[0]["id"], files[1], "{found}");
        assert_eq!(found[0]["name"], "beach.jpg", "{found}");
        assert_eq!(found[0]["albumIds"], json!([trips.to_string()]), "{found}");
        assert!(found[0]["score"].as_f64().unwrap() > 0.99, "{found}");
        assert_eq!(found[1]["id"], files[0], "{found}");
        assert!(
            (0.175..0.99).contains(&found[1]["score"].as_f64().unwrap()),
            "{found}"
        );

        let everywhere = home.json(&["photos", "ml", "search", "a sunny beach"]);
        let ids: Vec<&str> = everywhere
            .as_array()
            .unwrap()
            .iter()
            .map(|file| file["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids.len(), 3, "{everywhere}");
        assert!(ids[..2].contains(&files[1].as_str()), "{everywhere}");
        assert!(ids[..2].contains(&files[3].as_str()), "{everywhere}");
        assert_eq!(ids[2], files[0], "{everywhere}");

        let mut offline = vec!["--offline"];
        offline.extend(search);
        assert_eq!(home.json(&offline), found);
        offline.extend(["--limit", "1"]);
        assert_eq!(home.json(&offline), json!([found[0]]));
        let table = String::from_utf8(success(home.run(&search)).stdout)?;
        let lines: Vec<&str> = table.lines().collect();
        assert!(lines[0].starts_with("ID"), "{table}");
        assert!(lines[0].trim_end().ends_with("SCORE"), "{table}");
        assert!(lines[1].contains("beach.jpg"), "{table}");
        assert!(lines[1].trim_end().ends_with("1.000"), "{table}");
        assert!(lines[2].contains("coast.jpg"), "{table}");
        Ok(())
    })
}

#[cfg(all(feature = "ml-assets", unix))]
#[test]
fn ml_index_indexes_photos_with_the_models() -> TestResult {
    Museum::run_async(|origin| async move {
        let email = format!("ml-index-models-{}@example.org", Uuid::new_v4());
        let owner = create_account(&origin, &email).await;
        let home = TestHome::new();
        link_assets(&home);
        login(&home, "photos", &email, &["--host", &origin]);
        success(home.run(&["photos", "ml", "enable"]));

        let people = include_bytes!("../../../../../infra/ml/playground/data/people.jpeg");
        let mut plain = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(96, 64, |x, y| {
            image::Rgb([(x * 2) as u8, (y * 3) as u8, 90])
        }))
        .write_to(&mut plain, image::ImageFormat::Png)
        .unwrap();
        let live = {
            use std::io::Write;
            let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
            let stored = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            zip.start_file("image.jpeg", stored).unwrap();
            zip.write_all(people).unwrap();
            zip.start_file("video.mov", stored).unwrap();
            zip.write_all(b"not a video").unwrap();
            zip.finish().unwrap().into_inner()
        };
        let (trips, trips_key) = create_album(&origin, &owner, "Trips", "album").await;
        let (phone, phone_key) = create_album(&origin, &owner, "Phone", "album").await;
        let mut files = Vec::new();
        for (album, album_key, title, file_type, bytes, thumbnail) in [
            (
                trips,
                &trips_key,
                "people.jpeg",
                0,
                people.as_slice(),
                b"x".as_slice(),
            ),
            (trips, &trips_key, "plain.png", 0, plain.get_ref(), b"x"),
            (trips, &trips_key, "broken.jpg", 0, b"not a jpeg", b"x"),
            (trips, &trips_key, "live.heic", 2, &live, b"x"),
            // Videos are indexed from their thumbnail.
            (trips, &trips_key, "clip.mp4", 1, b"not a video", people),
            (
                phone,
                &phone_key,
                "broken.mp4",
                1,
                b"not a video",
                b"not an image",
            ),
        ] {
            let metadata = json!({"title": title, "fileType": file_type, "creationTime": 1_700_000_000_000_000i64});
            files.push(
                upload_with_thumbnail(
                    &origin, &owner, album, album_key, bytes, thumbnail, metadata,
                )
                .await,
            );
        }
        let (people_photo, people_key) = &files[0];
        let (plain_photo, plain_key) = &files[1];
        // Results from a newer app, with a part this CLI doesn't know.
        let mut body = crate::discover::encrypted_ml_data(
            plain_key,
            &json!({"futureKey": {"kept": true}, "clip": {"version": 1, "client": "io.ente.photos/1.0", "embedding": vec![0.0442; 512]}}),
        );
        body["fileID"] = json!(plain_photo);
        body["type"] = json!("mldata");
        api(Method::PUT, &origin, &owner, "/files/data")
            .json(&body)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();

        let summary = home.json(&["photos", "ml", "index", "--cpu"]);
        assert_eq!(summary["selected"], 6, "{summary}");
        assert_eq!(summary["indexed"], 4, "{summary}");
        assert_eq!(summary["failed"], 2, "{summary}");
        assert_eq!(summary["failedByReason"], json!({"decode": 2}), "{summary}");
        assert_eq!(summary["accelerator"], "cpu", "{summary}");
        assert_eq!(summary["complete"], true, "{summary}");
        assert!(summary["faces"].as_u64().unwrap() > 0, "{summary}");

        let client = concat!("io.ente.cli/", env!("CARGO_PKG_VERSION"));
        // The photo, the Live Photo's photo and the video's thumbnail.
        for (file, key) in [&files[0], &files[3], &files[4]] {
            let data = remote_ml(&origin, &owner, *file, key).await;
            for part in ["face", "clip"] {
                assert_eq!(data[part]["version"], 1, "{data}");
                assert_eq!(data[part]["client"], client, "{data}");
                assert_eq!(data[part]["flags"].as_i64().unwrap() & 1, 1, "{data}");
            }
            assert!(
                !data["face"]["faces"].as_array().unwrap().is_empty(),
                "{data}"
            );
        }
        let data = remote_ml(&origin, &owner, *plain_photo, plain_key).await;
        assert_eq!(data["futureKey"], json!({"kept": true}), "{data}");
        assert_eq!(data["clip"]["client"], "io.ente.photos/1.0", "{data}");
        assert_eq!(data["face"]["client"], client, "{data}");

        let counts = status(&home, &[]);
        assert_eq!(
            (counts["indexed"].clone(), counts["failed"].clone()),
            (json!(4), json!(2)),
            "{counts}"
        );
        assert_eq!(
            counts["failures"][0]["reason"], "cannot be decoded",
            "{counts}"
        );
        let summary = home.json(&["photos", "ml", "index", "--cpu"]);
        assert_eq!(
            summary["selected"], 0,
            "failed files are skipped: {summary}"
        );
        assert_eq!(summary["skippedFailed"], 2, "{summary}");
        // Retrying in an album leaves the failures elsewhere alone.
        let summary = home.json(&[
            "photos",
            "ml",
            "index",
            "--cpu",
            "--retry-failed",
            "--album",
            "Trips",
        ]);
        assert_eq!(
            (summary["selected"].clone(), summary["failed"].clone()),
            (json!(1), json!(1)),
            "{summary}"
        );
        assert_eq!(status(&home, &[])["failed"], 2);
        let summary = home.json(&["photos", "ml", "index", "--cpu", "--retry-failed"]);
        assert_eq!(
            (summary["selected"].clone(), summary["failed"].clone()),
            (json!(2), json!(2)),
            "{summary}"
        );

        let before = remote_ml(&origin, &owner, *people_photo, people_key).await;
        let summary = home.json(&["photos", "ml", "index", "--cpu", "--pets"]);
        assert_eq!(summary["petsIndexed"], 4, "{summary}");
        assert_eq!(summary["indexed"], 4, "{summary}");
        assert_eq!(
            remote_ml(&origin, &owner, *people_photo, people_key).await,
            before,
            "pets are not uploaded"
        );
        assert_eq!(status(&home, &[])["petsIndexed"], 4);
        let export = success(home.run(&["photos", "ml", "export"]));
        let lines: Vec<Value> = String::from_utf8(export.stdout)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert!(
            lines
                .iter()
                .all(|line| line["petFaces"].is_array() && line["petBodies"].is_array()),
            "{lines:?}"
        );
        Ok(())
    })
}

#[cfg(all(feature = "ml-assets", unix))]
#[test]
fn ml_index_override_adds_faces_to_phone_results_and_keeps_theirs() -> TestResult {
    Museum::run_async(|origin| async move {
        let email = format!("ml-index-override-{}@example.org", Uuid::new_v4());
        let owner = create_account(&origin, &email).await;
        let home = TestHome::new();
        link_assets(&home);
        login(&home, "photos", &email, &["--host", &origin]);
        success(home.run(&["photos", "ml", "enable"]));

        let people = include_bytes!("../../../../../infra/ml/playground/data/people.jpeg");
        let mut plain = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(96, 64, |x, y| {
            image::Rgb([(x * 2) as u8, (y * 3) as u8, 90])
        }))
        .write_to(&mut plain, image::ImageFormat::Png)
        .unwrap();
        let (album, album_key) = create_album(&origin, &owner, "Trips", "album").await;
        let mut files = Vec::new();
        for (title, bytes) in [
            ("group.jpeg", people.as_slice()),
            ("no faces yet.jpeg", people.as_slice()),
            ("plain.png", plain.get_ref().as_slice()),
        ] {
            let metadata =
                json!({"title": title, "fileType": 0, "creationTime": 1_700_000_000_000_000i64});
            files.push(upload_fixture(&origin, &owner, album, &album_key, bytes, metadata).await);
        }
        let (group, group_key) = &files[0];
        let (placeholder, placeholder_key) = &files[1];
        let (plain_photo, plain_key) = &files[2];
        // Two small faces in the corners, away from the faces in the photo.
        save_phone_ml(
            &origin,
            &owner,
            *group,
            group_key,
            (275, 183),
            &[(1, [0.0, 0.9, 0.05, 0.08]), (2, [0.94, 0.9, 0.05, 0.08])],
        )
        .await;
        save_phone_ml(
            &origin,
            &owner,
            *placeholder,
            placeholder_key,
            (275, 183),
            &[],
        )
        .await;
        save_phone_ml(&origin, &owner, *plain_photo, plain_key, (96, 64), &[]).await;
        let people_key = create_people_key(&origin, &owner).await;
        save_person(
            &origin,
            &owner,
            &people_key,
            None,
            &json!({"name": "Ada", "assigned": [{"id": "cluster_ada", "faces": [face_id(*group, 1)]}]}),
        )
        .await;
        let before = [
            remote_ml_at(&origin, &owner, *group, group_key).await,
            remote_ml_at(&origin, &owner, *placeholder, placeholder_key).await,
            remote_ml_at(&origin, &owner, *plain_photo, plain_key).await,
        ];

        // Without --override, files another device indexed stay as they are.
        let summary = home.json(&["photos", "ml", "index", "--cpu"]);
        assert_eq!(summary["selected"], 0, "{summary}");
        assert_eq!(summary["filesUpgraded"], 0, "{summary}");
        for ((file, key), (data, updated_at)) in files.iter().zip(&before) {
            assert_eq!(
                &remote_ml_at(&origin, &owner, *file, key).await,
                &(data.clone(), *updated_at)
            );
        }

        let summary = home.json(&["photos", "ml", "index", "--cpu", "--override"]);
        assert_eq!(summary["selected"], 3, "{summary}");
        assert_eq!(summary["filesUpgraded"], 3, "{summary}");
        assert_eq!(summary["indexed"], 0, "{summary}");
        assert_eq!(summary["complete"], true, "{summary}");
        assert_eq!(summary["accelerator"], "cpu", "{summary}");
        let added = summary["facesAdded"].as_u64().unwrap();
        assert!(added >= 2, "{summary}");
        let marker = json!({"faces": {"version": 1, "detector": "tiled-v1"}});

        let data = remote_ml(&origin, &owner, *group, group_key).await;
        let phone = &before[0].0;
        let faces = data["face"]["faces"].as_array().unwrap();
        assert_eq!(faces[..2], phone["face"]["faces"].as_array().unwrap()[..]);
        assert!(faces.len() > 2, "{data}");
        for key in ["client", "flags", "width", "height", "version"] {
            assert_eq!(data["face"][key], phone["face"][key], "{key}");
        }
        assert_eq!(data["clip"], phone["clip"]);
        assert_eq!(data["cliEnhance"], marker);

        // The "no face" entry goes when faces are found, and stays when not.
        let data = remote_ml(&origin, &owner, *placeholder, placeholder_key).await;
        let faces = data["face"]["faces"].as_array().unwrap();
        assert!(!faces.is_empty(), "{data}");
        assert!(
            faces
                .iter()
                .all(|face| !face["embedding"].as_array().unwrap().is_empty()),
            "{data}"
        );
        assert_eq!(data["cliEnhance"], marker);
        let data = remote_ml(&origin, &owner, *plain_photo, plain_key).await;
        assert_eq!(data["face"], before[2].0["face"]);
        assert_eq!(data["cliEnhance"], marker);

        // Ada keeps her face, and the added faces are on this device.
        let people = home.json(&["photos", "people", "list"]);
        assert_eq!(people[0]["name"], "Ada", "{people}");
        assert_eq!(people[0]["fileCount"], 1, "{people}");
        let counts = status(&home, &[]);
        assert_eq!(
            counts["faces"].as_u64().unwrap(),
            2 + added,
            "the phone's two faces and the added ones: {counts}"
        );

        // The marker matches, so nothing is written again.
        let after = [
            remote_ml_at(&origin, &owner, *group, group_key).await,
            remote_ml_at(&origin, &owner, *placeholder, placeholder_key).await,
            remote_ml_at(&origin, &owner, *plain_photo, plain_key).await,
        ];
        let summary = home.json(&["photos", "ml", "index", "--cpu", "--override"]);
        assert_eq!(summary["filesUpgraded"], 0, "{summary}");
        assert_eq!(summary["alreadyIndexed"], 3, "{summary}");
        for ((file, key), written) in files.iter().zip(&after) {
            assert_eq!(&remote_ml_at(&origin, &owner, *file, key).await, written);
        }
        Ok(())
    })
}

#[cfg(all(feature = "ml-assets", unix))]
#[test]
fn ml_index_ocr_puts_the_text_in_photos_in_their_captions() -> TestResult {
    Museum::run_async(|origin| async move {
        let email = format!("ml-index-ocr-{}@example.org", Uuid::new_v4());
        let owner = create_account(&origin, &email).await;
        let home = TestHome::new();
        link_assets(&home);
        login(&home, "photos", &email, &["--host", &origin]);
        success(home.run(&["photos", "ml", "enable"]));

        let sign = include_bytes!("../../../../crates/photos-ml/tests/fixtures/bakery-sign.png");
        let mut plain = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            320,
            240,
            image::Rgb([120, 160, 200]),
        ))
        .write_to(&mut plain, image::ImageFormat::Png)
        .unwrap();
        let (trips, trips_key) = create_album(&origin, &owner, "Trips", "album").await;
        let mut files = Vec::new();
        for (title, bytes) in [
            ("sign.png", sign.as_slice()),
            ("plain.png", plain.get_ref()),
            ("long.png", sign.as_slice()),
            ("phone.png", sign.as_slice()),
        ] {
            let metadata =
                json!({"title": title, "fileType": 0, "creationTime": 1_700_000_000_000_000i64});
            files.push(
                upload_with_thumbnail(&origin, &owner, trips, &trips_key, bytes, b"x", metadata)
                    .await,
            );
        }
        let (sign_photo, sign_key) = &files[0];
        let (plain_photo, plain_key) = &files[1];
        let (long_photo, long_key) = &files[2];
        // Indexed by a phone already: only its text is read.
        let (phone_photo, phone_key) = &files[3];
        save_phone_ml(&origin, &owner, *phone_photo, phone_key, (1200, 400), &[]).await;
        // Saving metadata a file doesn't have yet stores version 2.
        super::export::edit_file(
            &origin,
            &owner,
            *sign_photo,
            sign_key,
            1,
            json!({"caption": "Trip", "editedName": "Sign.png"}),
        )
        .await;
        let long = "x".repeat(4970);
        super::export::edit_file(
            &origin,
            &owner,
            *long_photo,
            long_key,
            1,
            json!({"caption": long}),
        )
        .await;

        // A photo someone else shares with this account.
        let friend_email = format!("ml-index-ocr-friend-{}@example.org", Uuid::new_v4());
        let friend = create_account(&origin, &friend_email).await;
        let (shared, shared_key) = create_album(&origin, &friend, "Shared", "album").await;
        let keys = &owner.key_attributes;
        let sealed = pq::seal(
            shared_key.as_bytes(),
            &pq::Recipient::new(
                &keys.public_key,
                keys.pq_key_attributes
                    .as_ref()
                    .map(|k| k.public_key.as_str()),
            )?,
            pq::COLLECTION_KEY,
            &pq::aad(shared),
        )?;
        api(Method::POST, &origin, &friend, "/collections/share")
            .json(&json!({"collectionID": shared, "email": email, "pqEncryptedKey": sealed.pq, "role": "VIEWER"}))
            .send()
            .await?
            .error_for_status()?;
        let metadata =
            json!({"title": "theirs.png", "fileType": 0, "creationTime": 1_700_000_000_000_000i64});
        let (theirs, _) = upload_with_thumbnail(
            &origin,
            &friend,
            shared,
            &shared_key,
            sign.as_slice(),
            b"x",
            metadata,
        )
        .await;

        let caption = |file: i64| {
            home.json(&["photos", "file", "view", &file.to_string()])["caption"].clone()
        };
        let index = ["photos", "ml", "index", "--cpu", "--ocr"];
        let summary = home.json(&index);
        assert_eq!(summary["selected"], 4, "{summary}");
        assert_eq!(summary["indexed"], 3, "{summary}");
        assert_eq!(summary["alreadyIndexed"], 0, "{summary}");
        assert_eq!(summary["captioned"], 3, "{summary}");
        assert_eq!(summary["noText"], 1, "{summary}");
        assert_eq!(summary["captionFull"], 0, "{summary}");
        assert_eq!(summary["accelerator"], "cpu", "{summary}");
        assert_eq!(summary["complete"], true, "{summary}");

        assert_eq!(
            caption(*sign_photo),
            "Trip\n\nText in photo: BAKERY · OPEN DAILY"
        );
        assert_eq!(
            home.json(&["photos", "file", "view", &sign_photo.to_string()])["name"],
            "Sign.png"
        );
        let shortened = caption(*long_photo);
        let shortened = shortened.as_str().unwrap();
        assert_eq!(shortened, format!("{long}\n\nText in photo: BAKERY…"));
        assert!(shortened.encode_utf16().count() <= 5000);
        assert_eq!(caption(*plain_photo), Value::Null);
        assert_eq!(caption(theirs), Value::Null);
        assert_eq!(caption(*phone_photo), "Text in photo: BAKERY · OPEN DAILY");
        let data = remote_ml(&origin, &owner, *phone_photo, phone_key).await;
        assert_eq!(data["face"]["client"], "io.ente.photos/1.2.3", "{data}");
        assert_eq!(data["clip"]["client"], "io.ente.photos/1.2.3", "{data}");
        assert_eq!(
            data["cliEnhance"],
            json!({"ocr": {"version": 1, "captioned": true}}),
            "{data}"
        );
        for (file, key, captioned) in [
            (sign_photo, sign_key, true),
            (plain_photo, plain_key, false),
            (long_photo, long_key, true),
        ] {
            let data = remote_ml(&origin, &owner, *file, key).await;
            assert_eq!(
                data["cliEnhance"]["ocr"],
                json!({"version": 1, "captioned": captioned}),
                "{data}"
            );
            assert!(
                data["face"].is_object() && data["clip"].is_object(),
                "{data}"
            );
        }

        // Each photo is read once.
        let summary = home.json(&index);
        assert_eq!(summary["alreadyIndexed"], 4, "{summary}");
        assert_eq!(summary["accelerator"], Value::Null, "{summary}");
        assert_eq!(summary["captioned"], 0, "{summary}");
        assert_eq!(
            caption(*sign_photo),
            "Trip\n\nText in photo: BAKERY · OPEN DAILY"
        );

        // A section the user deleted stays deleted.
        super::export::edit_file(
            &origin,
            &owner,
            *sign_photo,
            sign_key,
            3,
            json!({"caption": "Trip", "editedName": "Sign.png"}),
        )
        .await;
        let summary = home.json(&index);
        assert_eq!(summary["captioned"], 0, "{summary}");
        assert_eq!(caption(*sign_photo), "Trip");
        Ok(())
    })
}
