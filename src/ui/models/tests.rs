//! Tests of the models' texts in the menu.

use super::{AVAILABLE, Model};
use crate::ui::server::{Speed, State};

/// A model for these tests.
const MODEL: Model = Model {
    repo: "owner/name",
    bytes: 35_215_477_491,
    logo: &[],
};

/// The menu shows the repo without its owner.
#[test]
fn name_has_no_owner() {
    assert_eq!(MODEL.name(), "name");
    let local = Model {
        repo: "local",
        ..MODEL
    };
    assert_eq!(local.name(), "local");
}

/// The second line tells the size and what the server does.
#[test]
fn subtitle_tells_the_state() {
    for (state, text) in [
        (State::Off, "35.2 GB"),
        (State::Starting, "35.2 GB · starting…"),
        (
            State::Running {
                port: 9000,
                speed: None,
            },
            "35.2 GB · running on port 9000",
        ),
        (
            State::Running {
                port: 9000,
                speed: Some(Speed {
                    prefill: 700,
                    decode: 70,
                }),
            },
            "35.2 GB · port 9000 · prefill 700 tok/s · decode 70 tok/s",
        ),
        (State::Failed("why".into()), "35.2 GB · failed: why"),
    ] {
        assert_eq!(MODEL.subtitle(&state), text);
    }
}

/// Every model in the menu is a Hub repo, which the server can resolve.
#[test]
fn available_models_are_repos() {
    assert!(!AVAILABLE.is_empty());
    for model in AVAILABLE {
        assert_eq!(model.repo.split('/').count(), 2, "{}", model.repo);
    }
}
