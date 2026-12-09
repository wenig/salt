//! Tests of the delegate's class; its UI needs the main thread and a menu bar.

use objc2::{ClassType, sel};

use super::AppDelegate;

/// AppKit accepts the class, and it has every method that AppKit calls by name.
#[test]
fn class_has_the_called_methods() {
    let class = AppDelegate::class();
    for method in [
        sel!(applicationDidFinishLaunching:),
        sel!(applicationWillTerminate:),
        sel!(controlTextDidChange:),
        sel!(menuDidClose:),
        sel!(toggleModel:),
        sel!(pollServer:),
    ] {
        assert!(class.instance_method(method).is_some(), "{method:?}");
    }
}
