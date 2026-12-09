//! The models the menu offers.

#[cfg(test)]
mod tests;

use super::server::State;

/// The Qwen logo, as a PNG.
const QWEN_LOGO: &[u8] = include_bytes!("assets/qwen.png");

/// A model in the menu.
#[derive(Debug)]
pub struct Model {
    /// Hugging Face repo (`owner/name`).
    pub repo: &'static str,
    /// Size of the weights on disk, in bytes.
    pub bytes: u64,
    /// Logo of the model family, as a PNG; only its transparency counts, not its colors.
    pub logo: &'static [u8],
}

impl Model {
    /// The name shown in the menu: the repo without its owner.
    pub fn name(&self) -> &'static str {
        self.repo
            .rsplit_once('/')
            .map_or(self.repo, |(_, name)| name)
    }

    /// The text below the name: the size, and what the server does if it matters.
    ///
    /// A model that is on gets two lines, the second for its progress or speeds: one
    /// line that long makes the menu reserve the height of two while drawing one, and
    /// a fixed height keeps the open menu from moving as the speeds come in.
    pub fn subtitle(&self, state: &State) -> String {
        let size = self.size();
        match state {
            State::Off => size,
            State::Starting => format!("{size}\nstarting…"),
            State::Running { port, speed: None } => format!("{size} · port {port}\nready"),
            State::Running {
                port,
                speed: Some(speed),
            } => format!(
                "{size} · port {port}\nprefill {} · decode {} tok/s",
                speed.prefill, speed.decode
            ),
            State::Failed(reason) => format!("{size} · failed: {reason}"),
        }
    }

    /// The size shown in the menu, in decimal gigabytes like Finder.
    fn size(&self) -> String {
        format!("{:.1} GB", self.bytes as f64 / 1e9)
    }
}

/// The available models.
pub const AVAILABLE: &[Model] = &[Model {
    repo: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    // `total_size` in the repo's model.safetensors.index.json.
    bytes: 35_215_477_491,
    logo: QWEN_LOGO,
}];
