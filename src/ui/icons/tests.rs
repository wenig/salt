//! Tests of the embedded images.

use objc2_app_kit::NSColor;
use objc2_foundation::ns_string;

use super::{LOGO_SIZE, logo, salt, with_play_badge};
use crate::ui::models::AVAILABLE;

/// The salt shaker can be decoded, and the badge leaves its size alone.
#[test]
fn salt_takes_a_badge() {
    let salt = salt(ns_string!("salt")).unwrap();
    assert!(salt.isTemplate());
    let badged =
        with_play_badge(&salt, NSColor::systemGreenColor(), ns_string!("salt, on")).unwrap();
    assert_eq!(badged.size(), salt.size());
    // A template would lose the badge's color.
    assert!(!badged.isTemplate());
}

/// Every model's logo can be decoded; anything else is refused.
#[test]
fn logos_are_images() {
    for model in AVAILABLE {
        let logo = logo(model.logo).unwrap();
        assert_eq!(logo.size().width, LOGO_SIZE, "{}", model.repo);
    }
    assert!(logo(b"no image").is_none());
}
