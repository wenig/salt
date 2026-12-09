//! Qwen4 MoE (`qwen4_moe`): Gated DeltaNet and QSA sparse attention layers, routed
//! experts, four hyper-connection residual streams and a hashed n-gram embedding.
//!
//! Text only: the tensors of the vision tower are dropped at load.

pub mod chat;
pub mod config;
pub mod kernels;
pub mod layers;
pub mod mtp;
pub mod ngram;
pub mod tokenizer;
pub mod tools;

#[cfg(test)]
pub mod tests;

use std::path::Path;

use mlx_rs::{Array, Dtype, ops, ops::indexing::IndexOp, transforms::async_eval};
use serde_json::Value;
use tracing::{info, warn};

use self::config::TextConfig;
use self::kernels::{Kernels, Write};
use self::layers::{
    Attention, AttentionState, DeltaState, GatedDeltaNet, GatedResidual, PleLayer, PleState,
    SparseMoe, inject,
};
use self::mtp::{MtpHead, MtpState};
use crate::error::{Error, Result};
use crate::models::{LanguageModel, LoadOptions, Snapshot, Speculative};
use crate::nn::layers::{Embedding, Linear};
use crate::nn::weights::{QuantConfig, WeightStore};

/// Where checkpoint tensor names start.
const PREFIX: &str = "language_model.model";

/// The GPU starts once this layer is in the graph, while the CPU adds the others. On an
/// M4 Pro this saves 0.9 of 26 ms per decode step; more such points save nothing.
const START_AFTER: usize = 1;

/// Bits of the output head for drafts. With 3 instead of the checkpoint's 6, a draft takes
/// 1.8 instead of 2.5 ms and is right as often on code and 3 points less often on prose.
const DRAFT_BITS: i32 = 3;

/// The token mixer of a decoder layer.
enum Mixer {
    /// Gated DeltaNet.
    Linear(Box<GatedDeltaNet>),
    /// Full attention with QSA.
    Full(Box<Attention>),
}

/// The sequence state of a [`Mixer`].
enum MixerState {
    /// Of a Gated DeltaNet.
    Linear(DeltaState),
    /// Of a full attention.
    Full(Box<AttentionState>),
}

/// The sequence state of a decoder layer.
pub struct LayerState {
    /// Of the token mixer.
    mixer: MixerState,
    /// Of the n-gram embedding.
    ple: Option<PleState>,
}

/// The sequence state of the whole model.
struct Saved {
    /// Of each layer.
    layers: Vec<LayerState>,
    /// Of the draft head.
    mtp: Option<MtpState>,
    /// Positions processed.
    position: usize,
}

/// The residual streams between blocks. The last block's output is added only when the
/// next one reads them, in the same kernel.
struct Streams {
    /// All streams `[1, S, hc * d]`.
    h: Array,
    /// Output of the last block, not yet in `h`.
    write: Option<Write>,
}

impl Streams {
    /// Complete streams.
    fn new(h: Array) -> Self {
        Self { h, write: None }
    }

    /// The streams with everything added.
    fn settle(&self) -> Result<Array> {
        match &self.write {
            Some(write) => inject(&self.h, write),
            None => Ok(self.h.clone()),
        }
    }
}

/// One decoder layer.
struct DecoderLayer {
    /// Optional n-gram embedding.
    ple: Option<PleLayer>,
    /// Stream mixer before the token mixer.
    attn_hc: GatedResidual,
    /// The token mixer.
    mixer: Mixer,
    /// Stream mixer before the MoE.
    mlp_hc: GatedResidual,
    /// The MoE block.
    mlp: SparseMoe,
}

/// The error of restoring another model's snapshot.
fn foreign_snapshot() -> Error {
    Error::Config("snapshot of another model".into())
}

impl DecoderLayer {
    /// Takes the layer at `path`; `ple` if it has an n-gram embedding.
    fn load(
        store: &mut WeightStore,
        path: &str,
        kind: &str,
        ple: bool,
        cfg: &TextConfig,
    ) -> Result<Self> {
        let mixer = match kind {
            "linear_attention" => Mixer::Linear(Box::new(GatedDeltaNet::load(
                store,
                &format!("{path}.linear_attn"),
                cfg,
            )?)),
            "full_attention" => Mixer::Full(Box::new(Attention::load(
                store,
                &format!("{path}.self_attn"),
                cfg,
            )?)),
            other => return Err(Error::Config(format!("layer type {other:?}"))),
        };
        let ple = if ple {
            Some(PleLayer::load(store, &format!("{path}.ple"), cfg)?)
        } else {
            None
        };
        let hc = |store: &mut WeightStore, name: &str| {
            GatedResidual::load(store, &format!("{path}.{name}"), cfg, true)
        };
        Ok(Self {
            ple,
            attn_hc: hc(store, "attn_hyper_connection")?,
            mixer,
            mlp_hc: hc(store, "mlp_hyper_connection")?,
            mlp: SparseMoe::load(store, &format!("{path}.mlp"), cfg)?,
        })
    }

    /// Forgets the sequence.
    fn reset(&mut self) {
        if let Some(ple) = &mut self.ple {
            ple.reset();
        }
        match &mut self.mixer {
            Mixer::Linear(m) => m.reset(),
            Mixer::Full(m) => m.reset(),
        }
    }

    /// The sequence state.
    fn save(&self) -> LayerState {
        LayerState {
            mixer: match &self.mixer {
                Mixer::Linear(m) => MixerState::Linear(m.save()),
                Mixer::Full(m) => MixerState::Full(Box::new(m.save())),
            },
            ple: self.ple.as_ref().map(PleLayer::save),
        }
    }

    /// Continues from `saved`.
    fn restore(&mut self, saved: &LayerState) -> Result<()> {
        match (&mut self.mixer, &saved.mixer) {
            (Mixer::Linear(m), MixerState::Linear(s)) => m.restore(s),
            (Mixer::Full(m), MixerState::Full(s)) => m.restore(s),
            _ => return Err(foreign_snapshot()),
        }
        match (&mut self.ple, &saved.ple) {
            (Some(ple), Some(s)) => ple.restore(s),
            (None, None) => {}
            _ => return Err(foreign_snapshot()),
        }
        Ok(())
    }

    /// Cached arrays, for evaluation.
    fn state_arrays(&self) -> Vec<Array> {
        let mut out = match &self.mixer {
            Mixer::Linear(m) => m.state_arrays(),
            Mixer::Full(m) => m.state_arrays(),
        };
        out.extend(self.ple.iter().flat_map(PleLayer::state_arrays));
        out
    }

    /// Processes the streams of `tokens`. With `window`, every step
    /// can be returned to by [`Self::keep`].
    fn forward(
        &mut self,
        mut streams: Streams,
        tokens: &[u32],
        kernels: &Kernels,
        window: bool,
    ) -> Result<Streams> {
        if let Some(ple) = &mut self.ple {
            let h = streams.settle()?;
            let h = h.add(ple.forward(&h, tokens, window)?)?;
            streams = Streams::new(h);
        }
        let no_inject = || Error::Config("block mixer without inject".into());
        let read = self
            .attn_hc
            .forward(&streams.h, streams.write.as_ref(), kernels)?;
        let x = match &mut self.mixer {
            Mixer::Linear(m) => m.forward(&read.mixed, kernels, window)?,
            Mixer::Full(m) => m.forward(&read.mixed, kernels)?,
        };
        let scale = read.scale.ok_or_else(no_inject)?;
        let read = self
            .mlp_hc
            .forward(&read.streams, Some(&Write { x, scale }), kernels)?;
        Ok(Streams {
            h: read.streams,
            write: Some(Write {
                x: self.mlp.forward(&read.mixed, kernels)?,
                scale: read.scale.ok_or_else(no_inject)?,
            }),
        })
    }

    /// Returns to the state after the first `n` steps of the last verify window, when the
    /// sequence had `len` positions.
    fn keep(&mut self, n: usize, len: i32) -> Result<()> {
        if let Some(ple) = &mut self.ple {
            ple.keep(n)?;
        }
        match &mut self.mixer {
            Mixer::Linear(m) => m.keep(n)?,
            Mixer::Full(m) => m.truncate(len),
        }
        Ok(())
    }
}

/// The Qwen4 language model with the cache of one sequence.
pub struct Qwen4 {
    /// Token embeddings.
    embed: Embedding,
    /// Decoder layers.
    layers: Vec<DecoderLayer>,
    /// Final stream merge.
    mixer: GatedResidual,
    /// Output head.
    lm_head: Linear,
    /// Metal kernels.
    kernels: Kernels,
    /// Hyper-connection streams.
    hc: i32,
    /// Positions processed.
    position: usize,
    /// The draft head, if loaded.
    mtp: Option<MtpHead>,
    /// A coarse copy of `lm_head` for drafts, which are checked anyway.
    draft_lm_head: Option<Linear>,
    /// Streams and tokens of a verify window that [`Speculative::keep`] has not settled.
    window: Option<(Array, Vec<u32>)>,
}

impl Qwen4 {
    /// Loads the checkpoint in `dir` with its parsed `config`.
    pub fn load(dir: &Path, config: &Value, options: LoadOptions) -> Result<Self> {
        let store = WeightStore::load(dir, QuantConfig::from_config(config)?)?;
        Self::from_store(config, store, options)
    }

    /// Builds the model from checkpoint tensors in `store`.
    pub fn from_store(
        config: &Value,
        mut store: WeightStore,
        options: LoadOptions,
    ) -> Result<Self> {
        let cfg = TextConfig::from_config(config)?;
        let dropped = store.discard_prefix("vision_tower.");
        info!(dropped, "skipping vision tensors (not ported yet)");
        if !options.speculative {
            store.discard_prefix("mtp.");
        }
        store.read_all()?;
        let mtp = if store.contains("mtp.fc_hidden.weight") {
            Some(MtpHead::load(&mut store, &cfg)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (i, kind) in cfg.layer_types.iter().enumerate() {
            layers.push(DecoderLayer::load(
                &mut store,
                &format!("{PREFIX}.layers.{i}"),
                kind,
                cfg.ple_layer_ids.contains(&(i + 1)),
                &cfg,
            )?);
        }
        let embed = Embedding::load(&mut store, &format!("{PREFIX}.embed_tokens"))?;
        let mixer = GatedResidual::load(
            &mut store,
            &format!("{PREFIX}.hyper_connection_mixer"),
            &cfg,
            false,
        )?;
        let lm_head = Linear::load(&mut store, "language_model.lm_head")?;
        let draft_lm_head = match &mtp {
            Some(_) => Some(lm_head.coarser(DRAFT_BITS)?),
            None => None,
        };
        let left = store.remaining();
        if !left.is_empty() {
            warn!(
                count = left.len(),
                first = left[0],
                "unused checkpoint tensors"
            );
        }
        let dtype = match &embed.0 {
            crate::nn::layers::Weight::Quantized { scales, .. } => scales.dtype(),
            crate::nn::layers::Weight::Dense(w) => w.dtype(),
        };
        let kernels = Kernels::new(&cfg, dtype)?;
        info!(
            layers = layers.len(),
            ?dtype,
            mtp = mtp.is_some(),
            "qwen4 model built"
        );
        Ok(Self {
            embed,
            layers,
            mixer,
            lm_head,
            kernels,
            hc: cfg.hc_count,
            position: 0,
            mtp,
            draft_lm_head,
            window: None,
        })
    }

    /// Runs the decoder layers over `tokens`; returns all streams `[1, S, hc * d]`.
    fn backbone(&mut self, tokens: &[u32], window: bool) -> Result<Array> {
        let s = i32::try_from(tokens.len()).map_err(|_| Error::Config("chunk too long".into()))?;
        if s == 0 {
            return Err(Error::InvalidRequest("empty forward".into()));
        }
        if self.window.is_some() {
            return Err(Error::Config("verify window not settled".into()));
        }
        let ids = Array::from_slice(tokens, &[1, s]);
        let h = ops::tile(&self.embed.forward(&ids)?, &[1, 1, self.hc])?;
        let mut streams = Streams::new(h);
        for (i, layer) in self.layers.iter_mut().enumerate() {
            streams = layer.forward(streams, tokens, &self.kernels, window)?;
            if i == START_AFTER {
                let write = streams.write.as_ref().map(|w| &w.x);
                async_eval(std::iter::once(&streams.h).chain(write))?;
            }
        }
        self.position += tokens.len();
        streams.settle()
    }
}

impl LanguageModel for Qwen4 {
    fn reset(&mut self) -> Result<()> {
        self.layers.iter_mut().for_each(DecoderLayer::reset);
        if let Some(mtp) = &mut self.mtp {
            mtp.reset();
        }
        self.window = None;
        self.position = 0;
        Ok(())
    }

    fn position(&self) -> usize {
        self.position
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Array> {
        let h = self.backbone(tokens, false)?;
        // Only the last position's logits are needed.
        let last = h.index((.., (h.dim(1) - 1).., ..));
        let out = self.mixer.forward(&last, None, &self.kernels)?.mixed;
        let logits = self.lm_head.forward(&out)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.observe(&h, tokens)?;
            mtp.fold(&self.embed, &self.kernels)?;
        }
        Ok(logits.reshape(&[-1])?.as_dtype(Dtype::Float32)?)
    }

    fn state_arrays(&self) -> Vec<Array> {
        let mut out: Vec<Array> = self
            .layers
            .iter()
            .flat_map(DecoderLayer::state_arrays)
            .collect();
        out.extend(self.mtp.iter().flat_map(MtpHead::state_arrays));
        out
    }

    fn snapshot(&self) -> Result<Snapshot> {
        if self.window.is_some() {
            return Err(Error::Config("verify window not settled".into()));
        }
        Ok(Snapshot {
            state: Box::new(Saved {
                layers: self.layers.iter().map(DecoderLayer::save).collect(),
                mtp: self.mtp.as_ref().map(MtpHead::save),
                position: self.position,
            }),
            bytes: self.state_arrays().iter().map(Array::nbytes).sum(),
        })
    }

    fn restore(&mut self, snapshot: &Snapshot) -> Result<()> {
        let saved = snapshot
            .state
            .downcast_ref::<Saved>()
            .filter(|s| s.layers.len() == self.layers.len())
            .ok_or_else(foreign_snapshot)?;
        for (layer, s) in self.layers.iter_mut().zip(&saved.layers) {
            layer.restore(s)?;
        }
        match (&mut self.mtp, &saved.mtp) {
            (Some(mtp), Some(s)) => mtp.restore(s)?,
            (None, None) => {}
            _ => return Err(foreign_snapshot()),
        }
        self.window = None;
        self.position = saved.position;
        Ok(())
    }

    fn speculative(&mut self) -> Option<&mut dyn Speculative> {
        if self.mtp.is_some() { Some(self) } else { None }
    }
}

impl Speculative for Qwen4 {
    fn draft(&mut self, next: u32) -> Result<Array> {
        let (Some(mtp), Some(lm_head)) = (&mut self.mtp, &self.draft_lm_head) else {
            return Err(Error::Config("no draft head loaded".into()));
        };
        let out = mtp.draft(next, &self.embed, &self.kernels)?;
        let logits = lm_head.forward(&out)?.reshape(&[-1])?;
        Ok(ops::indexing::argmax_axis(&logits, -1, false)?.as_dtype(Dtype::Uint32)?)
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<Array> {
        let h = self.backbone(tokens, true)?;
        let out = self.mixer.forward(&h, None, &self.kernels)?.mixed;
        let logits = self.lm_head.forward(&out)?;
        self.window = Some((h, tokens.to_vec()));
        Ok(logits
            .reshape(&[tokens.len() as i32, -1])?
            .as_dtype(Dtype::Float32)?)
    }

    fn keep(&mut self, n: usize) -> Result<()> {
        let (h, tokens) = self
            .window
            .take()
            .ok_or_else(|| Error::Config("no verify window to settle".into()))?;
        if n == 0 || n > tokens.len() {
            return Err(Error::Config(format!(
                "cannot keep {n} of {} verified tokens",
                tokens.len()
            )));
        }
        self.position -= tokens.len() - n;
        if n < tokens.len() {
            let len = i32::try_from(self.position)
                .map_err(|_| Error::Config("sequence too long".into()))?;
            for layer in &mut self.layers {
                layer.keep(n, len)?;
            }
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.observe(&h.index((.., ..n as i32, ..)), &tokens[..n])?;
        }
        Ok(())
    }
}
