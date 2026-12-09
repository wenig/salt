//! Token sampling on the GPU: temperature, top-k and top-p.

use mlx_rs::{Array, Dtype, ops, ops::indexing::IndexOp, random};

use crate::error::Result;

/// Sampling settings of one request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature; 0 picks the most likely token.
    pub temperature: f32,
    /// Keep the smallest set of tokens with this much probability (1 disables).
    pub top_p: f32,
    /// Keep this many most likely tokens (0 disables).
    pub top_k: i32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
        }
    }
}

/// `logits` `[V]` with every token ruled out that is not `allowed`; tokens past the end of
/// `allowed` are ruled out too.
pub fn only(logits: &Array, mut allowed: Vec<bool>) -> Result<Array> {
    let vocab = logits.dim(-1);
    allowed.resize(vocab as usize, false);
    let allowed = Array::from_slice(&allowed, &[vocab]);
    let never = Array::from_f32(f32::NEG_INFINITY).as_dtype(logits.dtype())?;
    Ok(ops::select(&allowed, logits, never)?)
}

/// Picks the next token from logits `[V]`; returns a lazy uint32 scalar.
pub fn sample(logits: &Array, p: &SamplingParams) -> Result<Array> {
    if p.temperature <= 0.0 {
        return Ok(ops::indexing::argmax_axis(logits, -1, false)?.as_dtype(Dtype::Uint32)?);
    }
    let mut logits = logits.multiply(Array::from_f32(1.0 / p.temperature))?;
    // The candidates' token ids, once `logits` covers only some tokens.
    let mut ids = None;
    let vocab = logits.dim(-1);
    if p.top_k > 0 && p.top_k < vocab {
        let top = ops::argpartition_axis(logits.negative()?, p.top_k - 1, -1)?.index(..p.top_k);
        logits = logits.take_axis(&top, -1)?;
        ids = Some(top);
    }
    if p.top_p > 0.0 && p.top_p < 1.0 {
        let order = ops::argsort_axis(logits.negative()?, -1)?;
        let sorted = logits.take_axis(&order, -1)?;
        let probs = ops::softmax_axis(&sorted, -1, true)?;
        let before = probs.cumsum(-1, false, false)?;
        let keep = before.lt(Array::from_f32(p.top_p))?;
        logits = ops::select(&keep, &sorted, Array::from_f32(f32::NEG_INFINITY))?;
        ids = Some(match ids {
            Some(ids) => ids.take_axis(&order, -1)?,
            None => order,
        });
    }
    let choice = random::categorical(&logits, -1, None, None)?;
    let token = match ids {
        Some(ids) => ids.take_axis(&choice, -1)?,
        None => choice,
    };
    Ok(token.as_dtype(Dtype::Uint32)?)
}
