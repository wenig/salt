//! The macOS menu bar app: lists the models and starts the server for the clicked one.

mod delegate;
mod icons;
mod models;
mod port;
mod server;

use anyhow::Context;
use objc2::MainThreadMarker;
use objc2::runtime::ProtocolObject;
use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy};
use tracing::info;

use self::delegate::AppDelegate;
use self::server::Control;

/// Shows the app and runs the AppKit event loop; quitting ends the process.
pub fn run() -> anyhow::Result<()> {
    let mtm = MainThreadMarker::new().context("the menu bar app must start on the main thread")?;
    let program = std::env::current_exe().context("finding the salt program")?;

    let app = NSApplication::sharedApplication(mtm);
    // Menu bar only: no Dock icon, no entry in the app switcher.
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);

    // `setDelegate` keeps only a weak reference, so `delegate` must outlive `run`.
    let delegate = AppDelegate::new(mtm, Control::new(program));
    app.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));

    info!("starting menu bar app");
    app.run();
    Ok(())
}
