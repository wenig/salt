//! Model architectures and the registry that picks one from `config.json`.
//!
//! Adding an architecture: implement [`LanguageModel`] and [`ChatTokenizer`] in a new
//! module and add its `model_type` values to [`load_model`] and [`load_tokenizer`].

pub mod qwen4;

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use mlx_rs::Array;
use serde::Deserialize;
use serde_json::Value;

use crate::error::{Error, Result};

/// A causal language model holding the state of one sequence.
///
/// Implementations own MLX arrays and therefore live on the inference thread.
pub trait LanguageModel {
    /// Forgets the current sequence.
    fn reset(&mut self) -> Result<()>;

    /// Positions processed since the last reset.
    fn position(&self) -> usize;

    /// Feeds `tokens` after the cached ones. Returns logits `[V]` of the last position;
    /// the computation is lazy until the caller evaluates it.
    fn forward(&mut self, tokens: &[u32]) -> Result<Array>;

    /// Arrays to evaluate together with the logits so the cache does not grow a graph.
    fn state_arrays(&self) -> Vec<Array>;

    /// The state of the sequence, to continue from later. Evaluate
    /// [`state_arrays`](Self::state_arrays) first, or the snapshot holds on to their graph.
    fn snapshot(&self) -> Result<Snapshot>;

    /// Continues from `snapshot`, taken from this same model.
    fn restore(&mut self, snapshot: &Snapshot) -> Result<()>;

    /// Positions per forward call during prefill.
    fn prefill_chunk(&self) -> usize {
        2048
    }

    /// The model's own draft head, if it has one loaded.
    fn speculative(&mut self) -> Option<&mut dyn Speculative> {
        None
    }
}

/// The state of a sequence at one position, opaque outside its model.
pub struct Snapshot {
    /// What the model saved.
    pub state: Box<dyn Any>,
    /// Memory it holds.
    pub bytes: usize,
}

/// Speculative decoding with a draft head inside the model.
///
/// One round: [`draft`](Self::draft) the token after the newest one, then
/// [`verify`](Self::verify) both in one pass, then [`keep`](Self::keep) what was right.
pub trait Speculative: LanguageModel {
    /// Guesses the token after `next`, which follows the cached tokens but is not fed
    /// yet. Returns a lazy uint32 scalar.
    fn draft(&mut self, next: u32) -> Result<Array>;

    /// Feeds `tokens` and returns the logits `[S, V]` of every position. Must be settled
    /// by [`keep`](Self::keep) before the next call.
    fn verify(&mut self, tokens: &[u32]) -> Result<Array>;

    /// Commits the first `n >= 1` tokens of the last [`verify`](Self::verify) and undoes
    /// the rest.
    fn keep(&mut self, n: usize) -> Result<()>;
}

/// How to load a model.
#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    /// Load the draft head, if the checkpoint has one.
    pub speculative: bool,
}

/// One message of a chat conversation, as received by the API.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    /// `system`, `developer`, `user`, `assistant` or `tool`.
    pub role: String,
    /// Plain text content; content parts are flattened to text by the API layer.
    #[serde(default)]
    pub content: Option<String>,
    /// Earlier reasoning of an assistant turn.
    #[serde(default, alias = "reasoning")]
    pub reasoning_content: Option<String>,
    /// Tool calls made by an assistant turn.
    #[serde(default)]
    pub tool_calls: Vec<Value>,
    /// The call that a `tool` message answers.
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// A tool call made by the model.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// Name of the function.
    pub name: String,
    /// Its arguments, a JSON object.
    pub arguments: Value,
}

/// How a model family writes tool calls.
pub trait ToolFormat: Send + Sync {
    /// The token that opens a call.
    fn start(&self) -> u32;

    /// The token that closes a call.
    fn end(&self) -> u32;

    /// Reads the text between [`start`](Self::start) and [`end`](Self::end), with the
    /// types that `tools` (OpenAI format) give the arguments. `None` if it is no call.
    fn parse(&self, body: &str, tools: &[Value]) -> Option<ToolCall>;

    /// Lark rules for a whole call of one of `tools`, both tokens included. The rule for
    /// the call is named `call`; the names `start`, `body`, `json` and `calls` are taken.
    fn rules(&self, tools: &[Value]) -> Result<String>;
}

/// Generation-time chat options that change how the prompt is rendered.
#[derive(Debug, Clone, Default)]
pub struct ChatOptions {
    /// Explicit switch for the model's reasoning phase.
    pub enable_thinking: Option<bool>,
    /// Reasoning effort, for models that take one.
    pub reasoning_effort: Option<String>,
    /// Tool definitions (OpenAI format).
    pub tools: Vec<Value>,
}

/// A rendered prompt plus how to read the model's answer.
#[derive(Debug, Clone)]
pub struct Prompt {
    /// Prompt token ids.
    pub tokens: Vec<u32>,
    /// Whether the generation starts inside a reasoning block.
    pub starts_in_reasoning: bool,
}

/// Text encoding, decoding and chat rendering of one model family.
pub trait ChatTokenizer: Send + Sync {
    /// The raw bytes of one token (multi-byte characters may span tokens).
    fn token_bytes(&self, id: u32) -> &[u8];

    /// Renders a conversation into a prompt ending with the assistant's turn.
    fn render_chat(&self, messages: &[ChatMessage], options: &ChatOptions) -> Result<Prompt>;

    /// Tokens that end a turn.
    fn stop_tokens(&self) -> &[u32];

    /// The token that ends a reasoning block, if the model reasons.
    fn reasoning_end(&self) -> Option<u32>;

    /// Number of token ids.
    fn vocab_size(&self) -> usize;

    /// Whether `id` is a control token, not text.
    fn is_special(&self, id: u32) -> bool;

    /// How the model calls tools, if it can.
    fn tool_format(&self) -> Option<&dyn ToolFormat> {
        None
    }
}

/// Sampling defaults from `generation_config.json`.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
pub struct GenerationDefaults {
    /// Softmax temperature.
    pub temperature: Option<f32>,
    /// Nucleus mass.
    pub top_p: Option<f32>,
    /// Candidates kept by rank.
    pub top_k: Option<i32>,
}

/// Reads `config.json` of a model directory.
pub fn read_config(dir: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&std::fs::read(
        dir.join("config.json"),
    )?)?)
}

/// The architecture name of a config.
pub fn model_type(config: &Value) -> Result<&str> {
    config
        .get("model_type")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Config("config.json has no model_type".into()))
}

/// Reads `generation_config.json`, if any.
pub fn read_generation_defaults(dir: &Path) -> GenerationDefaults {
    std::fs::read(dir.join("generation_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

/// Builds the model in `dir` for its `model_type`. Call on the inference thread.
pub fn load_model(dir: &Path, options: LoadOptions) -> Result<Box<dyn LanguageModel>> {
    let config = read_config(dir)?;
    match model_type(&config)? {
        "qwen4_moe" | "qwen4_moe_text" => Ok(Box::new(qwen4::Qwen4::load(dir, &config, options)?)),
        other => Err(Error::UnsupportedModel(other.to_owned())),
    }
}

/// Builds the tokenizer in `dir` for its `model_type`.
pub fn load_tokenizer(dir: &Path) -> Result<Arc<dyn ChatTokenizer>> {
    let config = read_config(dir)?;
    match model_type(&config)? {
        "qwen4_moe" | "qwen4_moe_text" => {
            Ok(Arc::new(qwen4::tokenizer::Qwen4Tokenizer::load(dir)?))
        }
        other => Err(Error::UnsupportedModel(other.to_owned())),
    }
}
