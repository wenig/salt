//! The server process behind the menu.
//!
//! Each model runs in a process of its own, this same program without a command. Ending
//! the process stops a model at any time, even while it loads, and frees all its memory.

#[cfg(test)]
mod tests;

use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use tracing::{info, warn};

use crate::engine::stats::Stats;

/// Longest wait for the server, each time the app waits for it: the menu stands still.
const WAIT: Duration = Duration::from_millis(100);

/// Average speeds of a server, in whole tokens per second.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Speed {
    /// Reading prompts.
    pub prefill: u64,
    /// Writing answers.
    pub decode: u64,
}

/// What the menu shows for a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum State {
    /// Not started, or stopped by the user.
    Off,
    /// The server downloads or loads the model.
    Starting,
    /// The server answers.
    Running {
        /// The port it listens on.
        port: u16,
        /// Its speeds, once it has finished a request.
        speed: Option<Speed>,
    },
    /// The server could not start or ended by itself, for this reason.
    Failed(String),
}

impl State {
    /// Whether there is a server process.
    pub fn is_on(&self) -> bool {
        matches!(self, Self::Starting | Self::Running { .. })
    }
}

/// A server process, ended when dropped.
#[derive(Debug)]
struct Process {
    /// The process. It holds our end of its standard input, which closes with this app.
    child: Child,
    /// The port it was told to listen on.
    port: u16,
}

impl Drop for Process {
    /// Ends the process and waits until it has released its port and memory.
    fn drop(&mut self) {
        if let Err(error) = self.child.kill().and_then(|()| self.child.wait()) {
            warn!(%error, "the server process could not be stopped");
        }
    }
}

/// Switches the server on and off; at most one model runs at a time.
#[derive(Debug)]
pub struct Control {
    /// The program to run as the server.
    program: PathBuf,
    /// The server process, if a model is on.
    process: Option<Process>,
    /// Index of the model clicked last.
    model: usize,
    /// State of that model; all others are off.
    state: State,
}

impl Control {
    /// A control with all models off, which starts `program` as the server.
    pub fn new(program: PathBuf) -> Self {
        Self {
            program,
            process: None,
            model: 0,
            state: State::Off,
        }
    }

    /// The state of the model at `index`.
    pub fn state(&self, index: usize) -> &State {
        if index == self.model {
            &self.state
        } else {
            &State::Off
        }
    }

    /// The state of the model clicked last, which is the only one that can be on.
    pub fn current(&self) -> &State {
        &self.state
    }

    /// Stops the model at `index` if it is on. Otherwise starts the server for it, with
    /// its `repo` and `port`, in place of any other model.
    pub fn toggle(&mut self, index: usize, repo: &str, port: u16) {
        let was_on = self.state(index).is_on();
        self.stop();
        if was_on {
            return;
        }
        self.model = index;
        self.state = match launch(&self.program, repo, port) {
            Ok(process) => {
                info!(model = repo, port, "server starting");
                self.process = Some(process);
                State::Starting
            }
            Err(error) => {
                warn!(model = repo, port, %error, "the server can't be started");
                State::Failed(if error.kind() == io::ErrorKind::AddrInUse {
                    format!("port {port} is in use")
                } else {
                    error.to_string()
                })
            }
        };
    }

    /// Stops the server if there is one.
    pub fn stop(&mut self) {
        if self.process.take().is_some() {
            info!("server stopped");
        }
        self.state = State::Off;
    }

    /// Looks at the server process; returns whether the state has changed.
    pub fn poll(&mut self) -> bool {
        let Some(process) = &mut self.process else {
            return false;
        };
        let state = match process.child.try_wait() {
            Ok(Some(status)) => State::Failed(format!("server ended, {status}")),
            Ok(None) if self.state == State::Starting && answers(process.port) => {
                info!(port = process.port, "server ready");
                State::Running {
                    port: process.port,
                    speed: None,
                }
            }
            Ok(None) => {
                let State::Running { port, speed } = &mut self.state else {
                    return false;
                };
                // A server that doesn't answer in time keeps its last speeds.
                let new = read_speed(*port).or(*speed);
                return std::mem::replace(speed, new) != new;
            }
            Err(error) => State::Failed(error.to_string()),
        };
        if let State::Failed(reason) = &state {
            warn!(reason, "the server failed");
            self.process = None;
        }
        self.state = state;
        true
    }
}

/// Starts `program` as the server for `repo`, after checking that `port` is free.
fn launch(program: &Path, repo: &str, port: u16) -> io::Result<Process> {
    // The server itself would only notice after loading the model. This also makes sure
    // that whoever answers on the port later is our server.
    drop(TcpListener::bind(address(port))?);
    let child = command(program, repo, port).spawn()?;
    Ok(Process { child, port })
}

/// The command that runs `program` as the server for `repo` on `port`.
fn command(program: &Path, repo: &str, port: u16) -> Command {
    let address = address(port);
    let mut command = Command::new(program);
    command
        .args(["--model", repo])
        .args(["--host", &address.ip().to_string()])
        .args(["--port", &port.to_string()])
        .arg("--exit-with-stdin")
        .stdin(Stdio::piped());
    command
}

/// Whether a server accepts connections on `port`, which ours does once its model is loaded.
fn answers(port: u16) -> bool {
    TcpStream::connect_timeout(&address(port), WAIT).is_ok()
}

/// Asks the server on `port` for its speeds; `None` if it has none yet or is too slow.
fn read_speed(port: u16) -> Option<Speed> {
    let mut stream = TcpStream::connect_timeout(&address(port), WAIT).ok()?;
    stream.set_read_timeout(Some(WAIT)).ok()?;
    stream.set_write_timeout(Some(WAIT)).ok()?;
    // HTTP/1.0: the server sends the body in one piece and closes the connection.
    stream
        .write_all(b"GET /stats HTTP/1.0\r\nHost: localhost\r\n\r\n")
        .ok()?;
    let mut response = String::new();
    stream.read_to_string(&mut response).ok()?;
    let (_, body) = response.split_once("\r\n\r\n")?;
    let stats: Stats = serde_json::from_str(body).ok()?;
    Some(Speed {
        prefill: stats.prefill_tps?.round() as u64,
        decode: stats.decode_tps?.round() as u64,
    })
}

/// Where the server listens: on this computer only.
fn address(port: u16) -> SocketAddr {
    (Ipv4Addr::LOCALHOST, port).into()
}
