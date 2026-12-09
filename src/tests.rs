//! Tests of the command line.

use clap::{CommandFactory, Parser};

use std::path::Path;

use super::{Cli, Command, in_app_bundle};

/// The definition of the command line is consistent.
#[test]
fn command_line_is_valid() {
    Cli::command().debug_assert();
}

/// Without a command the server starts, with the given options.
#[test]
fn serves_without_a_command() {
    let cli = Cli::try_parse_from(["salt", "--port", "9000", "--no-mtp"]).unwrap();
    assert!(cli.command.is_none());
    assert_eq!(cli.serve.port, 9000);
    assert!(cli.serve.no_mtp);
    assert!(!cli.serve.exit_with_stdin);
}

/// `ui` opens the menu bar app, and rejects server options rather than ignoring them.
#[test]
fn ui_is_a_command_of_its_own() {
    let cli = Cli::try_parse_from(["salt", "ui"]).unwrap();
    assert!(matches!(cli.command, Some(Command::Ui)));
    assert!(Cli::try_parse_from(["salt", "--no-mtp", "ui"]).is_err());
    assert!(Cli::try_parse_from(["salt", "ui", "--no-mtp"]).is_err());
}

/// Only the executable inside `Contents/MacOS` of an `.app` counts as the app.
#[test]
fn recognizes_the_app_bundle() {
    assert!(in_app_bundle(Path::new(
        "/Applications/salt.app/Contents/MacOS/salt"
    )));
    assert!(!in_app_bundle(Path::new(
        "/Users/me/salt/target/release/salt"
    )));
    assert!(!in_app_bundle(Path::new("/x/salt/Contents/MacOS/salt")));
    assert!(!in_app_bundle(Path::new("/salt")));
}

/// `install` takes an optional folder for the app.
#[test]
fn install_is_a_command() {
    let cli = Cli::try_parse_from(["salt", "install"]).unwrap();
    assert!(matches!(cli.command, Some(Command::Install(ref a)) if a.dir.is_none()));
    let cli = Cli::try_parse_from(["salt", "install", "--dir", "/x"]).unwrap();
    assert!(
        matches!(cli.command, Some(Command::Install(ref a)) if a.dir.as_deref() == Some(Path::new("/x")))
    );
}
