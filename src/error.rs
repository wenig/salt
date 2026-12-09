//! Crate-wide error type.

use thiserror::Error;

/// Errors raised while resolving, loading or running a model.
#[derive(Debug, Error)]
pub enum Error {
    /// An MLX operation failed.
    #[error("mlx: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),
    /// A quantized MLX operation rejected its arguments.
    #[error("mlx quantization: {0}")]
    Quantization(#[from] mlx_rs::ops::QuantizationError),
    /// Reading a safetensors file failed.
    #[error("safetensors: {0}")]
    Safetensors(#[from] mlx_rs::error::IoError),
    /// A file could not be read.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// A JSON document could not be parsed.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// The checkpoint lacks a tensor the architecture needs.
    #[error("missing tensor {0}")]
    MissingTensor(String),
    /// No architecture is registered for this `model_type`.
    #[error("unsupported model type {0:?}")]
    UnsupportedModel(String),
    /// The model configuration is inconsistent or incomplete.
    #[error("invalid config: {0}")]
    Config(String),
    /// The tokenizer could not be built or used.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// Downloading from the Hugging Face Hub failed.
    #[error("hub: {0}")]
    Hub(String),
    /// The chat request cannot be rendered into a prompt.
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    /// The grammar of an answer could not be followed.
    #[error("grammar: {0}")]
    Grammar(String),
}

/// Result alias using the crate [`enum@Error`].
pub type Result<T> = std::result::Result<T, Error>;
