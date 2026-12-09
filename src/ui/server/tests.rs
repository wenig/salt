//! Tests of the server process, with small programs in place of the server.

use std::fs;
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use clap::Parser;

use super::{Control, Speed, State, address, command};
use crate::Cli;
use crate::engine::stats::Stats;

/// Held by each test that starts processes or opens ports.
static ALONE: Mutex<()> = Mutex::new(());

/// Waits for the other tests: a process just forked by one of them holds a copy of this
/// test's ports for a moment, so a port would seem in use after it was closed.
fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A program that, like the server, runs until it is ended or its input closes.
struct Waiting(PathBuf);

impl Waiting {
    /// Writes the program to a new file.
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("salt-{}", uuid::Uuid::new_v4()));
        fs::write(&path, "#!/bin/sh\nexec cat\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        Self(path)
    }

    /// A control that starts this program.
    fn control(&self) -> Control {
        Control::new(self.0.clone())
    }
}

impl Drop for Waiting {
    /// Removes the file.
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// A port that was free just now.
fn free_port() -> u16 {
    let listener = TcpListener::bind(address(0)).unwrap();
    listener.local_addr().unwrap().port()
}

/// The process id of the server.
fn pid(control: &Control) -> u32 {
    control.process.as_ref().unwrap().child.id()
}

/// Whether the process `pid` exists.
fn exists(pid: u32) -> bool {
    let mut kill = Command::new("/bin/kill");
    kill.args(["-0", &pid.to_string()]).stderr(Stdio::null());
    kill.status().unwrap().success()
}

/// Polls until the state changes.
fn poll_until_changed(control: &mut Control) {
    let start = Instant::now();
    while !control.poll() {
        assert!(start.elapsed() < Duration::from_secs(10), "no change");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The server understands the command and gets the clicked model and the port.
#[test]
fn command_fits_the_command_line() {
    let command = command(Path::new("salt"), "owner/name", 9000);
    let line = std::iter::once(command.get_program()).chain(command.get_args());
    let cli = Cli::try_parse_from(line).unwrap();
    assert!(cli.command.is_none());
    assert_eq!(cli.serve.model, "owner/name");
    assert_eq!(cli.serve.host, "127.0.0.1");
    assert_eq!(cli.serve.port, 9000);
    assert!(cli.serve.exit_with_stdin);
}

/// A click starts the server, which is running once its port answers; another click
/// ends the process.
#[test]
fn toggles_on_and_off() {
    let _alone = alone();
    let program = Waiting::new();
    let mut control = program.control();
    let port = free_port();
    control.toggle(0, "a/b", port);
    assert_eq!(control.state(0), &State::Starting);
    assert!(!control.poll());

    let _listener = TcpListener::bind(address(port)).unwrap();
    assert!(control.poll());
    assert_eq!(control.state(0), &State::Running { port, speed: None });
    assert!(!control.poll());

    let pid = pid(&control);
    assert!(exists(pid));
    control.toggle(0, "a/b", port);
    assert_eq!(control.state(0), &State::Off);
    assert!(!exists(pid));
    assert!(!control.poll());
}

/// A model can be stopped while it still loads.
#[test]
fn stops_while_starting() {
    let _alone = alone();
    let program = Waiting::new();
    let mut control = program.control();
    control.toggle(0, "a/b", free_port());
    let pid = pid(&control);
    control.toggle(0, "a/b", free_port());
    assert_eq!(control.current(), &State::Off);
    assert!(!exists(pid));
}

/// Clicking another model replaces the one that is on.
#[test]
fn runs_one_model_at_a_time() {
    let _alone = alone();
    let program = Waiting::new();
    let mut control = program.control();
    control.toggle(0, "a/b", free_port());
    let first = pid(&control);
    control.toggle(1, "c/d", free_port());
    assert!(!exists(first));
    assert!(exists(pid(&control)));
    assert_eq!(control.state(0), &State::Off);
    assert_eq!(control.state(1), &State::Starting);
}

/// A port in use is reported at once, without starting a server.
#[test]
fn refuses_a_port_in_use() {
    let _alone = alone();
    let program = Waiting::new();
    let mut control = program.control();
    let listener = TcpListener::bind(address(0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    control.toggle(0, "a/b", port);
    let reason = format!("port {port} is in use");
    assert_eq!(control.state(0), &State::Failed(reason));
    assert!(control.process.is_none());

    // The next click tries again.
    drop(listener);
    control.toggle(0, "a/b", port);
    assert_eq!(control.state(0), &State::Starting);
}

/// A server that ends by itself is reported, and no longer counts as on.
#[test]
fn notices_the_end_of_the_server() {
    let _alone = alone();
    let mut control = Control::new("/usr/bin/false".into());
    control.toggle(0, "a/b", free_port());
    poll_until_changed(&mut control);
    let reason = "server ended, exit status: 1".to_owned();
    assert_eq!(control.state(0), &State::Failed(reason));
    assert!(!control.current().is_on());
    assert!(!control.poll());
}

/// A program that can't be started is reported.
#[test]
fn reports_a_missing_program() {
    let _alone = alone();
    let mut control = Control::new("/nonexistent/salt".into());
    control.toggle(0, "a/b", free_port());
    assert!(matches!(control.state(0), State::Failed(_)));
}

/// The server goes away with the app's control.
#[test]
fn ends_the_server_when_dropped() {
    let _alone = alone();
    let program = Waiting::new();
    let mut control = program.control();
    control.toggle(0, "a/b", free_port());
    let pid = pid(&control);
    drop(control);
    assert!(!exists(pid));
}

/// The speeds of a running server show up, change, and stay if it stops answering.
#[test]
fn shows_the_speeds_of_the_server() {
    let _alone = alone();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let program = Waiting::new();
    let mut control = program.control();
    let port = free_port();
    control.toggle(0, "a/b", port);

    // Like the real route: no speeds at first, then faster with each request.
    let asked = Arc::new(AtomicU32::new(0));
    let stats = move || {
        let n = asked.fetch_add(1, Ordering::Relaxed);
        let tps = (n > 0).then(|| f64::from(n) * 10.4);
        std::future::ready(axum::Json(Stats {
            requests: u64::from(n),
            prefill_tps: tps,
            decode_tps: tps,
        }))
    };
    let app = axum::Router::new().route("/stats", axum::routing::get(stats));
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind(address(port)))
        .unwrap();
    runtime.spawn(async move { axum::serve(listener, app).await });

    poll_until_changed(&mut control);
    assert_eq!(control.state(0), &State::Running { port, speed: None });
    poll_until_changed(&mut control);
    let speed = |control: &Control| match control.state(0) {
        State::Running { speed, .. } => *speed,
        other => panic!("{other:?}"),
    };
    let first = speed(&control).unwrap();
    assert_eq!(first.prefill, first.decode);
    poll_until_changed(&mut control);
    let last: Speed = speed(&control).unwrap();
    assert!(last.decode > first.decode);

    drop(runtime);
    assert!(!control.poll());
    assert_eq!(speed(&control), Some(last));
}
