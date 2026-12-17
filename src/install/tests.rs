//! Tests of `salt install`.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::{info_plist, install};
use crate::in_app_bundle;

/// A fresh folder to install into.
fn scratch() -> PathBuf {
    std::env::temp_dir().join(format!("salt-install-{}", uuid::Uuid::new_v4()))
}

/// Whether `codesign` accepts the bundle's signature.
fn signed(app: &Path) -> bool {
    Command::new("/usr/bin/codesign")
        .args(["--verify", "--strict"])
        .arg(app)
        .status()
        .unwrap()
        .success()
}

/// The `Info.plist` is valid and describes a menu bar app with the icon.
#[test]
fn plist_describes_a_menu_bar_app() {
    let dir = scratch();
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("Info.plist");
    std::fs::write(&path, info_plist("1.2.3")).unwrap();
    let lint = Command::new("/usr/bin/plutil")
        .arg("-lint")
        .arg(&path)
        .status()
        .unwrap();
    assert!(lint.success());
    let plist = info_plist("1.2.3");
    for part in [
        "<key>LSUIElement</key><true/>",
        "<key>CFBundleExecutable</key><string>salt</string>",
        "<key>CFBundleIconFile</key><string>AppIcon</string>",
        "<string>1.2.3</string>",
    ] {
        assert!(plist.contains(part), "{part}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Installing builds a signed bundle that salt recognizes as the app, and installing
/// again replaces it without leaving anything behind.
#[test]
fn installs_and_reinstalls_a_signed_bundle() {
    let dir = scratch();
    let program = Path::new("/usr/bin/true");
    let app = install(program, &dir).unwrap();
    assert_eq!(app, dir.join("salt.app"));
    let binary = app.join("Contents/MacOS/salt");
    assert!(in_app_bundle(&binary));
    assert!(Command::new(&binary).status().unwrap().success());
    assert!(app.join("Contents/Resources/AppIcon.icns").is_file());
    assert!(app.join("Contents/Resources/LICENSE").is_file());
    let notices = std::fs::read_to_string(app.join("Contents/Resources/THIRD-PARTY-LICENSES"));
    assert!(notices.unwrap().contains("MLX"));
    assert!(signed(&app));

    std::fs::write(app.join("Contents/stale"), "old").unwrap();
    install(program, &dir).unwrap();
    assert!(!app.join("Contents/stale").exists());
    assert!(signed(&app));
    let left: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(left, ["salt.app"]);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A program that can't be copied fails the install and leaves no bundle.
#[test]
fn a_missing_program_installs_nothing() {
    let dir = scratch();
    assert!(install(Path::new("/nonexistent/salt"), &dir).is_err());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    std::fs::remove_dir_all(dir).unwrap();
}
