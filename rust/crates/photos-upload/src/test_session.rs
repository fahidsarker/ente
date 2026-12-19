use ente_core::{
    Session,
    crypto::{Key, SecretKey},
    http::{self, ApiConfig, Auth},
};

pub const USER: i64 = 1;

pub fn test_session(origin: String) -> Result<Session, http::Error> {
    Session::new(
        ApiConfig {
            auth: Some(Auth::User("token".into())),
            ..ApiConfig::new(origin)
        },
        USER,
        Key::generate(),
        Key::generate(),
        SecretKey::generate(),
        None,
    )
}
