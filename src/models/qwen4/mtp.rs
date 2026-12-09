//! The multi-token prediction (MTP) head: one extra decoder layer that drafts the token
//! after next.
//!
//! At each position the head sees the backbone's residual streams (before the final
//! mixer) and the token that followed. It keeps its own attention cache over these
//! pairs, so the prompt has to pass through it too.

use mlx_rs::{Array, ops, ops::indexing::IndexOp};

use super::config::TextConfig;
use super::kernels::Kernels;
use super::layers::GatedResidual;
use super::{DecoderLayer, LayerState, Streams};
use crate::error::{Error, Result};
use crate::nn::layers::{Embedding, Linear, RmsNorm};
use crate::nn::weights::WeightStore;

/// The sequence state of an [`MtpHead`]: its layer, pending streams and their tokens.
pub type MtpState = (LayerState, Option<Array>, Vec<u32>);

/// The MTP head with the cache of one sequence.
pub struct MtpHead {
    /// Norm of the next token's embedding.
    norm_embedding: RmsNorm,
    /// Norm of each stream.
    norm_hidden: RmsNorm,
    /// Projection of the embedding.
    fc_embedding: Linear,
    /// Projection of each stream.
    fc_hidden: Linear,
    /// The decoder layer.
    layer: DecoderLayer,
    /// Final stream merge.
    mixer: GatedResidual,
    /// Streams and stream width.
    hc_d: (i32, i32),
    /// Streams `[1, P, hc * d]` the head has not seen yet.
    pending: Option<Array>,
    /// The tokens after the pending positions; the last position's is still unknown.
    next: Vec<u32>,
}

impl MtpHead {
    /// Takes the head's tensors (`mtp.*`).
    pub fn load(store: &mut WeightStore, cfg: &TextConfig) -> Result<Self> {
        let eps = cfg.rms_norm_eps;
        Ok(Self {
            norm_embedding: RmsNorm::load(store, "mtp.pre_fc_norm_embedding", eps, None, true)?,
            norm_hidden: RmsNorm::load(
                store,
                "mtp.pre_fc_norm_hidden",
                eps,
                Some(cfg.hidden_size),
                true,
            )?,
            fc_embedding: Linear::load(store, "mtp.fc_embedding")?,
            fc_hidden: Linear::load(store, "mtp.fc_hidden")?,
            layer: DecoderLayer::load(store, "mtp.layers.0", "full_attention", false, cfg)?,
            mixer: GatedResidual::load(store, "mtp.hyper_connection_mixer", cfg, false)?,
            hc_d: (cfg.hc_count, cfg.hidden_size),
            pending: None,
            next: Vec::new(),
        })
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        self.layer.reset();
        self.pending = None;
        self.next.clear();
    }

    /// The sequence state.
    pub fn save(&self) -> MtpState {
        (self.layer.save(), self.pending.clone(), self.next.clone())
    }

    /// Continues from `saved`.
    pub fn restore(&mut self, saved: &MtpState) -> Result<()> {
        self.layer.restore(&saved.0)?;
        self.pending = saved.1.clone();
        self.next = saved.2.clone();
        Ok(())
    }

    /// Cached arrays, for evaluation.
    pub fn state_arrays(&self) -> Vec<Array> {
        let mut out = self.layer.state_arrays();
        out.extend(self.pending.clone());
        out
    }

    /// Queues the backbone streams `hidden` `[1, S, hc * d]` of the committed `tokens`.
    pub fn observe(&mut self, hidden: &Array, tokens: &[u32]) -> Result<()> {
        match self.pending.take() {
            Some(p) => {
                self.pending = Some(ops::concatenate(&[&p, hidden], 1)?);
                self.next.extend_from_slice(tokens);
            }
            None => {
                // The streams before `tokens[0]` already went through with it.
                self.pending = Some(hidden.clone());
                self.next
                    .extend_from_slice(tokens.get(1..).unwrap_or_default());
            }
        }
        Ok(())
    }

    /// Runs the layer over queued positions whose next token is known.
    pub fn fold(&mut self, embed: &Embedding, kernels: &Kernels) -> Result<()> {
        let known = self.next.len() as i32;
        if known == 0 {
            return Ok(());
        }
        let Some(pending) = self.pending.take() else {
            return Ok(());
        };
        let tokens = std::mem::take(&mut self.next);
        self.run(&pending.index((.., ..known, ..)), &tokens, embed, kernels)?;
        if pending.dim(1) > known {
            self.pending = Some(pending.index((.., known.., ..)).contiguous()?);
        }
        Ok(())
    }

    /// Feeds the queued positions, the last one followed by `next`. Returns the mixed
    /// output `[1, 1, d]` whose logits predict the token after `next`.
    pub fn draft(&mut self, next: u32, embed: &Embedding, kernels: &Kernels) -> Result<Array> {
        let pending = self
            .pending
            .take()
            .ok_or_else(|| Error::Config("draft without a new position".into()))?;
        let mut tokens = std::mem::take(&mut self.next);
        tokens.push(next);
        let h = self.run(&pending, &tokens, embed, kernels)?;
        let last = h.index((.., (h.dim(1) - 1).., ..));
        Ok(self.mixer.forward(&last, None, kernels)?.mixed)
    }

    /// Runs the layer over `hidden` `[1, S, hc * d]`, each position followed by its token
    /// in `next`.
    fn run(
        &mut self,
        hidden: &Array,
        next: &[u32],
        embed: &Embedding,
        kernels: &Kernels,
    ) -> Result<Array> {
        let (hc, d) = self.hc_d;
        let s = hidden.dim(1);
        if s as usize != next.len() {
            return Err(Error::Config("draft head input out of step".into()));
        }
        let e = embed.forward(&Array::from_slice(next, &[1, s]))?;
        let e = self
            .fc_embedding
            .forward(&self.norm_embedding.forward(&e)?)?;
        let streams = self.norm_hidden.forward(hidden)?.reshape(&[1, s, hc, d])?;
        let h = self
            .fc_hidden
            .forward(&streams)?
            .add(e.expand_dims(-2)?)?
            .reshape(&[1, s, hc * d])?;
        self.layer
            .forward(Streams::new(h), next, kernels, false)?
            .settle()
    }
}
