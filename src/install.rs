//! `salt install`: turns the running salt program into `salt.app`, so Spotlight and
//! Finder can start the menu bar app.
//!
//! After `cargo install`, the program built on this Mac knows where its Metal kernels
//! are (`~/.mlx` of whoever built it), so the bundle only needs the program, its icon,
//! its licenses and an `Info.plist`.

#[cfg(test)]
mod tests;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::Args;
use tracing::info;

/// The app's icon, in every size macOS asks for.
const ICON: &[u8] = include_bytes!("../assets/AppIcon.icns");

/// salt's own license.
const LICENSE: &str = include_str!("../LICENSE");

/// The licenses of the code salt includes, from `licenses/generate.sh`.
const THIRD_PARTY_LICENSES: &str = include_str!("../THIRD-PARTY-LICENSES");

/// The tool that tells Launch Services, and so Spotlight, about a new app.
const LSREGISTER: &str = "/System/Library/Frameworks/CoreServices.framework/Frameworks/\
                          LaunchServices.framework/Support/lsregister";

/// Options of `salt install`.
#[derive(Debug, Args)]
pub struct InstallArgs {
    /// Folder to put salt.app in [default: ~/Applications].
    #[arg(long)]
    pub dir: Option<PathBuf>,
}

/// Installs the running program as `salt.app` and makes it known to Spotlight.
pub fn run(args: InstallArgs) -> Result<()> {
    let dir = match args.dir {
        Some(dir) => dir,
        None => applications()?,
    };
    let program = std::env::current_exe().context("finding the salt program")?;
    let app = install(&program, &dir)?;
    register(&app)?;
    info!(app = %app.display(), "installed salt, start it from Spotlight");
    Ok(())
}

/// The user's own Applications folder, which needs no administrator rights.
fn applications() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home).join("Applications"))
}

/// Builds and signs `salt.app` around `program` in `dir`, replacing an older one.
///
/// The bundle is built next to its place first, so a failure leaves the old one as
/// it was.
pub fn install(program: &Path, dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let staging = dir.join(format!(".salt-install-{}", std::process::id()));
    let _ = fs::remove_dir_all(&staging);
    let built = staging.join("salt.app");
    let result = build(program, &built).and_then(|()| sign(&built));
    let app = dir.join("salt.app");
    let result = result.and_then(|()| {
        if app.exists() {
            fs::remove_dir_all(&app).with_context(|| format!("removing {}", app.display()))?;
        }
        fs::rename(&built, &app).with_context(|| format!("moving salt.app to {}", dir.display()))
    });
    let _ = fs::remove_dir_all(&staging);
    result.map(|()| app)
}

/// Lays out the bundle: the program, its icon, its licenses and the description
/// macOS reads.
fn build(program: &Path, app: &Path) -> Result<()> {
    let contents = app.join("Contents");
    let macos = contents.join("MacOS");
    let resources = contents.join("Resources");
    fs::create_dir_all(&macos)?;
    fs::create_dir_all(&resources)?;
    fs::copy(program, macos.join("salt"))
        .with_context(|| format!("copying {}", program.display()))?;
    fs::write(resources.join("AppIcon.icns"), ICON)?;
    fs::write(resources.join("LICENSE"), LICENSE)?;
    fs::write(resources.join("THIRD-PARTY-LICENSES"), THIRD_PARTY_LICENSES)?;
    fs::write(
        contents.join("Info.plist"),
        info_plist(env!("CARGO_PKG_VERSION")),
    )?;
    Ok(())
}

/// The bundle's `Info.plist`: a menu bar app without a Dock icon.
fn info_plist(version: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>salt</string>
  <key>CFBundleDisplayName</key><string>salt</string>
  <key>CFBundleIdentifier</key><string>local.salt</string>
  <key>CFBundleExecutable</key><string>salt</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>{version}</string>
  <key>CFBundleVersion</key><string>{version}</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSUIElement</key><true/>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
"#
    )
}

/// Signs the bundle ad hoc, which Apple Silicon needs to run it.
fn sign(app: &Path) -> Result<()> {
    let out = Command::new("/usr/bin/codesign")
        .args(["--force", "--sign", "-"])
        .arg(app)
        .output()
        .context("running codesign")?;
    if !out.status.success() {
        bail!(
            "codesign failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

/// Tells Launch Services about the app, so Spotlight finds it and shows its icon.
fn register(app: &Path) -> Result<()> {
    let out = Command::new(LSREGISTER)
        .arg("-f")
        .arg(app)
        .output()
        .context("running lsregister")?;
    if !out.status.success() {
        bail!(
            "lsregister failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}
