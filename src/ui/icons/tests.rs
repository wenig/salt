//! Tests of the embedded images.

use objc2_app_kit::NSColor;
use objc2_foundation::ns_string;

use super::{salt, with_play_badge};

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
