use ente_core::{Session, http};
use serde::Deserialize;
use serde_json::json;

const KEY: &str = "faceSearchEnabled";

pub async fn granted(session: &Session) -> Result<bool, http::Error> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct FeatureFlags {
        face_search_enabled: Option<bool>,
    }
    let flags: FeatureFlags = http::retry(|| async {
        session
            .api
            .get("/remote-store/feature-flags")
            .send()
            .await?
            .error_for_code()
            .await?
            .json()
            .await
    })
    .await?;
    Ok(flags.face_search_enabled.unwrap_or_default())
}

pub async fn set(session: &Session, enabled: bool) -> Result<(), http::Error> {
    let value = if enabled { "true" } else { "false" };
    http::retry(|| async {
        session
            .api
            .post("/remote-store/update")
            .json(&json!({ "key": KEY, "value": value }))
            .send()
            .await?
            .error_for_code()
            .await?;
        Ok(())
    })
    .await
}

#[cfg(test)]
mod tests {
    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn set_posts_face_search_enabled_to_remote_store() {
        use mockito::{Matcher, Server};

        use super::*;
        use crate::ml_data::tests::session;

        let mut server = Server::new_async().await;
        let enable = server
            .mock("POST", "/remote-store/update")
            .match_body(Matcher::Json(
                json!({ "key": "faceSearchEnabled", "value": "true" }),
            ))
            .expect(1)
            .create_async()
            .await;
        let disable = server
            .mock("POST", "/remote-store/update")
            .match_body(Matcher::Json(
                json!({ "key": "faceSearchEnabled", "value": "false" }),
            ))
            .expect(1)
            .create_async()
            .await;

        let session = session(server.url());
        set(&session, true).await.unwrap();
        set(&session, false).await.unwrap();

        enable.assert_async().await;
        disable.assert_async().await;
    }
}
