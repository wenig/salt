//! The `text_config` of a Qwen4 MoE checkpoint.

use serde::Deserialize;
use serde_json::Value;

use crate::error::{Error, Result};

/// Hyperparameters of the Qwen4 language model.
#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    /// Residual stream width.
    pub hidden_size: i32,
    /// Decoder layers.
    pub num_hidden_layers: usize,
    /// `linear_attention` or `full_attention`, per layer.
    pub layer_types: Vec<String>,
    /// Norm epsilon.
    pub rms_norm_eps: f32,
    /// Hyper-connection streams.
    pub hc_count: i32,
    /// Attention query heads.
    pub num_attention_heads: i32,
    /// Attention key/value heads.
    pub num_key_value_heads: i32,
    /// Attention head size.
    pub head_dim: i32,
    /// Share of each head that gets RoPE.
    pub partial_rotary_factor: f32,
    /// RoPE settings.
    pub rope_parameters: RopeParameters,
    /// Gated DeltaNet key heads.
    pub linear_num_key_heads: i32,
    /// Gated DeltaNet value heads.
    pub linear_num_value_heads: i32,
    /// Gated DeltaNet key head size.
    pub linear_key_head_dim: i32,
    /// Gated DeltaNet value head size.
    pub linear_value_head_dim: i32,
    /// Gated DeltaNet short convolution width.
    pub linear_conv_kernel_dim: i32,
    /// Activation of the gated output norms.
    pub output_gate_type: String,
    /// QSA indexer query heads.
    pub indexer_n_heads: i32,
    /// QSA indexer head size.
    pub indexer_head_dim: i32,
    /// Tokens of context each query may attend to.
    pub indexer_budget: i32,
    /// Tokens per indexer key block.
    pub indexer_compress_ratio: i32,
    /// Experts per token.
    pub num_experts_per_tok: i32,
    /// Layers (counted from 1) with an n-gram embedding.
    pub ple_layer_ids: Vec<usize>,
    /// Longest n-gram.
    pub ngram_size: i32,
    /// Hash tables per n-gram order.
    pub heads_per_ngram: i32,
    /// End of text; also the n-gram history before the first token.
    #[serde(deserialize_with = "first_id")]
    pub eos_token_id: u32,
}

/// RoPE settings of the text model.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    /// RoPE base.
    pub rope_theta: f32,
}

/// Reads an id that may be given as a list (first wins).
fn first_id<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<u32, D::Error> {
    let v = Value::deserialize(d)?;
    let n = match &v {
        Value::Array(a) => a.first().and_then(Value::as_u64),
        other => other.as_u64(),
    };
    n.and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| serde::de::Error::custom(format!("bad token id {v}")))
}

impl TextConfig {
    /// The text config of a full config (or the config itself for text-only checkpoints).
    pub fn from_config(config: &Value) -> Result<Self> {
        let text = config.get("text_config").unwrap_or(config);
        let cfg: Self = serde_json::from_value(text.clone())?;
        if cfg.layer_types.len() != cfg.num_hidden_layers {
            return Err(Error::Config(
                "layer_types does not match num_hidden_layers".into(),
            ));
        }
        Ok(cfg)
    }

    /// Dimensions RoPE rotates in each head.
    pub fn rotary_dim(&self) -> i32 {
        (self.head_dim as f32 * self.partial_rotary_factor) as i32
    }
}
