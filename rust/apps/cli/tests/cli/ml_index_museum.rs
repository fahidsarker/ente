use reqwest::Method;

use super::{
    people::{api, create_people_key, save_person},
    rewind::{face_id, save_ml},
    *,
};
use crate::discover::ml_directory;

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
