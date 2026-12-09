//! Qwen4 decoder blocks for one sequence (batch 1, no padding).

use mlx_rs::{
    Array, Dtype, fast,
    fast::ScaledDotProductAttentionMask,
    ops::{self, indexing::IndexOp},
};

use super::config::TextConfig;
use super::kernels::{DeltaStep, Kernels, MAX_DELTA_STEPS, Write};
use super::ngram::NGramEmbedding;
use crate::error::{Error, Result};
use crate::nn::cache::{KvCache, SeqBuffer};
use crate::nn::layers::{Linear, LinearGroup, RmsNorm, SwitchGroup, SwitchLinear, silu};
use crate::nn::weights::WeightStore;

/// Scalar `v` as an array of `dtype`.
fn scalar(v: f32, dtype: Dtype) -> Result<Array> {
    Ok(Array::from_f32(v).as_dtype(dtype)?)
}

/// The error of returning to a step that no verify window recorded.
fn no_window() -> Error {
    Error::Config("no verify window to return to".into())
}

/// Gated hyper-connection mixing: merges the `hc` residual streams into one input and
/// says how much of the block output each stream receives.
pub struct GatedResidual {
    /// Norm over each stream.
    hc_norm: RmsNorm,
    /// Low-rank mixing, down, with the per-stream output scale beside it (except on the
    /// final mixer).
    down: LinearGroup,
    /// Low-rank mixing, up.
    up: Linear,
    /// Whether `down` includes the output scale.
    combine: bool,
}

/// What a block reads from the streams.
pub struct Read {
    /// Block input `[1, S, d]`.
    pub mixed: Array,
    /// How much of the block output each stream gets `[1, S, hc]`.
    pub scale: Option<Array>,
    /// The streams it was read from, with the earlier block's output added.
    pub streams: Array,
}

impl GatedResidual {
    /// Takes the mixer at `path`; `combine` for the per-block mixers with an inject weight.
    pub fn load(
        store: &mut WeightStore,
        path: &str,
        cfg: &TextConfig,
        combine: bool,
    ) -> Result<Self> {
        let mut down = vec![format!("{path}.input_mix_weight_down")];
        if combine {
            down.push(format!("{path}.block_inject_weight"));
        }
        Ok(Self {
            hc_norm: RmsNorm::load(
                store,
                &format!("{path}.hc_norm"),
                cfg.rms_norm_eps,
                Some(cfg.hidden_size),
                true,
            )?,
            down: LinearGroup::load(store, &down)?,
            up: Linear::load(store, &format!("{path}.input_mix_weight_up"))?,
            combine,
        })
    }

    /// Adds the last block's output `write` to the streams `h` `[1, S, hc * d]` and reads
    /// the next block's input from them.
    pub fn forward(&self, h: &Array, write: Option<&Write>, kernels: &Kernels) -> Result<Read> {
        let (normed, streams) = kernels.read(h, write, &self.hc_norm.weight)?;
        let low = self.down.forward(&normed)?;
        let (low, scale) = if self.combine {
            let (low, scale) = kernels.gate(&low)?;
            (low, Some(scale))
        } else {
            let hc = h.dim(2) / kernels.width();
            (
                silu(&low.multiply(scalar(1.0 / hc as f32, low.dtype())?)?)?,
                None,
            )
        };
        let mixed = kernels.merge(&self.up.forward(&low)?, &normed)?;
        Ok(Read {
            mixed,
            scale,
            streams,
        })
    }
}

/// Adds the block output `write` to every stream of `h`.
pub fn inject(h: &Array, write: &Write) -> Result<Array> {
    let s = write.x.dim(1);
    let scaled = write
        .x
        .expand_dims(-2)?
        .multiply(write.scale.expand_dims(-1)?)?;
    Ok(h.add(&scaled.reshape(&[1, s, -1])?)?)
}

/// What a [`GatedDeltaNet`] needs to return into a verify window.
struct DeltaWindow {
    /// Convolution inputs before the window.
    history: Array,
    /// Projections of the window, convolution inputs first.
    projected: Array,
    /// State after each step.
    states: Array,
}

/// Gated DeltaNet: a linear-attention layer with a short convolution and a recurrent state.
pub struct GatedDeltaNet {
    /// Projections to the convolved q, k, v, the output gate z, the write strength b and
    /// the decay input a, in this order.
    in_proj: LinearGroup,
    /// Depthwise convolution weight `[C, K, 1]`.
    conv: Array,
    /// Decay rate (log).
    a_log: Array,
    /// Decay bias.
    dt_bias: Array,
    /// Gated output norm.
    norm: RmsNorm,
    /// Sigmoid (true) or SiLU output gate.
    sigmoid_gate: bool,
    /// Output projection.
    out_proj: Linear,
    /// Key heads, value heads, key size, value size, kernel width.
    dims: (i32, i32, i32, i32, i32),
    /// Last `K - 1` convolution inputs.
    conv_state: Option<Array>,
    /// Recurrent state `[Hv, Dv, Dk]`, float32.
    state: Option<Array>,
    /// The last verify window.
    window: Option<DeltaWindow>,
}

impl GatedDeltaNet {
    /// Takes the layer at `path`.
    pub fn load(store: &mut WeightStore, path: &str, cfg: &TextConfig) -> Result<Self> {
        Ok(Self {
            in_proj: LinearGroup::load(
                store,
                &["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]
                    .map(|n| format!("{path}.{n}")),
            )?,
            conv: store.take(&format!("{path}.conv1d.weight"))?,
            a_log: store
                .take(&format!("{path}.A_log"))?
                .as_dtype(Dtype::Float32)?,
            dt_bias: store.take(&format!("{path}.dt_bias"))?,
            norm: RmsNorm::load(
                store,
                &format!("{path}.norm"),
                cfg.rms_norm_eps,
                None,
                false,
            )?,
            sigmoid_gate: cfg.output_gate_type == "sigmoid",
            out_proj: Linear::load(store, &format!("{path}.out_proj"))?,
            dims: (
                cfg.linear_num_key_heads,
                cfg.linear_num_value_heads,
                cfg.linear_key_head_dim,
                cfg.linear_value_head_dim,
                cfg.linear_conv_kernel_dim,
            ),
            conv_state: None,
            state: None,
            window: None,
        })
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        self.conv_state = None;
        self.state = None;
        self.window = None;
    }

    /// The sequence state.
    pub fn save(&self) -> DeltaState {
        (self.conv_state.clone(), self.state.clone())
    }

    /// Continues from `saved`.
    pub fn restore(&mut self, saved: &DeltaState) {
        (self.conv_state, self.state) = saved.clone();
        self.window = None;
    }

    /// Returns to the state after the first `n >= 1` steps of the last verify window.
    pub fn keep(&mut self, n: usize) -> Result<()> {
        let w = self.window.take().ok_or_else(no_window)?;
        let kept = n as i32;
        if kept < 1 || kept > w.states.dim(0) {
            return Err(no_window());
        }
        self.state = Some(w.states.index(kept - 1));
        let channels = w.history.dim(2);
        let seen = w.projected.index((.., ..kept, ..channels));
        let conv_in = ops::concatenate(&[w.history, seen], 1)?;
        self.conv_state = Some(conv_in.index((.., kept.., ..)).contiguous()?);
        Ok(())
    }

    /// Cached arrays, for evaluation.
    pub fn state_arrays(&self) -> Vec<Array> {
        self.conv_state
            .iter()
            .chain(self.state.iter())
            .cloned()
            .collect()
    }

    /// Processes `x` `[1, S, d]`. With `window`, every step can be returned to by
    /// [`Self::keep`].
    pub fn forward(&mut self, x: &Array, kernels: &Kernels, window: bool) -> Result<Array> {
        let (nk, nv, dk, dv, kw) = self.dims;
        let s = x.dim(1);
        let dtype = x.dtype();
        let channels = 2 * nk * dk + nv * dv;
        let projected = self.in_proj.forward(x)?;
        let history = match self.conv_state.take() {
            Some(h) => h,
            None => ops::zeros_dtype(&[1, kw - 1, channels], dtype)?,
        };
        let state = match self.state.take() {
            Some(st) => st,
            None => ops::zeros_dtype(&[nv, dv, dk], Dtype::Float32)?,
        };
        if s <= MAX_DELTA_STEPS {
            let step = DeltaStep {
                history: &history,
                projected: &projected,
                conv: &self.conv,
                a_log: &self.a_log,
                dt_bias: &self.dt_bias,
                norm: &self.norm.weight,
                state: &state,
            };
            let out = kernels.delta_step(&step, window)?;
            let count = out.states.dim(0);
            self.state = Some(out.states.index(count - 1));
            self.conv_state = Some(out.history);
            self.window = window.then(|| DeltaWindow {
                history,
                projected,
                states: out.states,
            });
            return self.out_proj.forward(&out.y);
        }
        if window {
            return Err(Error::Config(format!("verify window of {s} tokens")));
        }
        self.window = None;
        let qkv = projected.index((.., .., ..channels));
        let conv_in = ops::concatenate(&[history, qkv], 1)?;
        let total = conv_in.dim(1);
        self.conv_state = Some(conv_in.index((.., (total - (kw - 1)).., ..)).contiguous()?);
        let rest = projected
            .index((.., .., channels..))
            .split_at_indices(&[nv * dv, nv * dv + nv], -1)?;
        let (z, b, a) = (&rest[0], &rest[1], &rest[2]);
        let conv_out = silu(&ops::conv1d(&conv_in, &self.conv, 1, 0, 1, channels)?)?;

        let key_dim = nk * dk;
        let parts = conv_out.split_at_indices(&[key_dim, 2 * key_dim], -1)?;
        let inv_scale = (dk as f32).powf(-0.5);
        let eps = 1e-6 * inv_scale * inv_scale;
        let q = fast::rms_norm(parts[0].reshape(&[s, nk, dk])?, None, eps)?
            .multiply(scalar(inv_scale * inv_scale, dtype)?)?;
        let k = fast::rms_norm(parts[1].reshape(&[s, nk, dk])?, None, eps)?
            .multiply(scalar(inv_scale, dtype)?)?;
        let v = parts[2].reshape(&[s, nv, dv])?;

        let a = a.reshape(&[s, nv])?;
        let g = self
            .a_log
            .exp()?
            .negative()?
            .multiply(mlx_rs::nn::softplus(
                a.add(&self.dt_bias)?.as_dtype(Dtype::Float32)?,
            )?)?
            .exp()?;
        let beta = ops::sigmoid(b.reshape(&[s, nv])?)?.as_dtype(Dtype::Float32)?;
        let (y, state) = kernels.delta.apply(&q, &k, &v, &g, &beta, &state)?;
        self.state = Some(state);

        let z = z.reshape(&[s, nv, dv])?.as_dtype(Dtype::Float32)?;
        let gate = if self.sigmoid_gate {
            ops::sigmoid(&z)?
        } else {
            silu(&z)?
        };
        let out = self
            .norm
            .forward(&y)?
            .as_dtype(Dtype::Float32)?
            .multiply(gate)?
            .as_dtype(dtype)?;
        self.out_proj.forward(&out.reshape(&[1, s, nv * dv])?)
    }
}

/// The sequence state of a [`GatedDeltaNet`]: convolution inputs and recurrent state.
pub type DeltaState = (Option<Array>, Option<Array>);

/// The sequence state of an [`Attention`]: keys and values, raw and block indexer keys.
pub type AttentionState = (KvCache, SeqBuffer, SeqBuffer);

/// The sequence state of a [`PleLayer`]: convolution inputs and token history.
pub type PleState = (Option<Array>, Vec<u32>);

/// QSA indexer: picks, per query, the key blocks it may attend to once the context
/// exceeds the token budget.
pub struct QsaIndexer {
    /// Query norm.
    q_norm: RmsNorm,
    /// Key norm.
    k_norm: RmsNorm,
    /// Query heads.
    n_heads: i32,
    /// Head size.
    head_dim: i32,
    /// Tokens each query may see.
    budget: i32,
    /// Tokens per block.
    ratio: i32,
    /// RoPE dimensions and base.
    rope: (i32, f32),
    /// Raw keys `[1, 1, T, head_dim]`.
    raw_keys: SeqBuffer,
    /// Normed, rotated key of each complete block `[1, 1, blocks, head_dim]`.
    block_keys: SeqBuffer,
}

/// The positions each query may read, and which of them are real.
pub struct Selection {
    /// Key positions `[1, S, (k + 1) * r]`.
    pub positions: Array,
    /// Mask of valid positions, same shape.
    pub valid: Array,
}

impl QsaIndexer {
    /// Takes the indexer at `path`.
    pub fn load(store: &mut WeightStore, path: &str, cfg: &TextConfig) -> Result<Self> {
        let eps = cfg.rms_norm_eps;
        Ok(Self {
            q_norm: RmsNorm::load(store, &format!("{path}.q_layernorm"), eps, None, true)?,
            k_norm: RmsNorm::load(store, &format!("{path}.k_layernorm"), eps, None, true)?,
            n_heads: cfg.indexer_n_heads,
            head_dim: cfg.indexer_head_dim,
            budget: cfg.indexer_budget,
            ratio: cfg.indexer_compress_ratio,
            rope: (cfg.rotary_dim(), cfg.rope_parameters.rope_theta),
            raw_keys: SeqBuffer::default(),
            block_keys: SeqBuffer::default(),
        })
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        self.raw_keys.clear();
        self.block_keys.clear();
    }

    /// Cached arrays, for evaluation.
    pub fn state_arrays(&self) -> Vec<Array> {
        self.raw_keys
            .arrays()
            .into_iter()
            .chain(self.block_keys.arrays())
            .cloned()
            .collect()
    }

    /// Forgets the positions from `len` on, and the blocks they completed.
    fn truncate(&mut self, len: i32) {
        self.raw_keys.truncate(len);
        self.block_keys.truncate(len / self.ratio);
    }

    /// Updates the caches with the joint query/key projection `qk` `[1, S, ..]` at `offset` and returns the selection, or
    /// `None` when every visible token fits the budget (plain causal attention).
    pub fn forward(&mut self, qk: &Array, offset: i32) -> Result<Option<Selection>> {
        let s = qk.dim(1);
        let (r, hd) = (self.ratio, self.head_dim);
        let split = self.n_heads * hd;
        let q = qk
            .index((.., .., ..split))
            .reshape(&[1, s, self.n_heads, hd])?;
        let raw_k = qk.index((.., .., split..)).reshape(&[1, 1, s, hd])?;
        let keys = self.raw_keys.append(&raw_k)?;
        let kv_len = keys.dim(2);

        // Close the blocks this step completed: mean of r raw keys, norm, RoPE at the
        // block's first position.
        let done = self.block_keys.len();
        let complete = kv_len / r;
        if complete > done {
            let rows = keys.index((.., .., done * r..complete * r, ..));
            let pooled = rows
                .as_dtype(Dtype::Float32)?
                .reshape(&[1, 1, complete - done, r, hd])?
                .mean_axis(3, false)?
                .as_dtype(keys.dtype())?;
            let normed = self.k_norm.forward(&pooled)?;
            let rotated = fast::rope(
                &normed,
                self.rope.0,
                false,
                self.rope.1,
                r as f32,
                done,
                None,
            )?;
            self.block_keys.append(&rotated)?;
        }
        if kv_len <= self.budget {
            return Ok(None);
        }

        let n_blocks = complete;
        let block_keys = self
            .block_keys
            .raw()
            .map(|b| b.index((.., .., ..n_blocks, ..)));
        let Some(block_keys) = block_keys else {
            return Ok(None);
        };
        let q = self.q_norm.forward(&q)?.transpose_axes(&[0, 2, 1, 3])?;
        let q = fast::rope(&q, self.rope.0, false, self.rope.1, 1.0, offset, None)?
            .as_dtype(Dtype::Float32)?;

        // Score blocks by the sum over heads of relu(q . k); only blocks fully in the past.
        let kb = block_keys.as_dtype(Dtype::Float32)?.swap_axes(-1, -2)?;
        let scores = ops::maximum(q.matmul(&kb)?, scalar(0.0, Dtype::Float32)?)?
            .sum_axis(1, false)?
            .multiply(scalar(1.0 / (hd as f32).sqrt(), Dtype::Float32)?)?;
        let qpos: Vec<i32> = (0..s).map(|i| offset + 1 + i).collect();
        let n_complete = Array::from_slice(&qpos, &[1, s, 1]).floor_divide(Array::from_int(r))?;
        let cols = ops::arange::<i32, i32>(0, n_blocks, 1)?;
        let scores = ops::select(
            &cols.lt(&n_complete)?,
            &scores,
            scalar(f32::NEG_INFINITY, Dtype::Float32)?,
        )?;
        let k = (self.budget / r).min(n_blocks);
        let top = ops::argpartition_axis(scores.negative()?, k - 1, -1)?.index((.., .., ..k));
        let best = scores.take_along_axis(&top, -1)?;

        // The picked blocks, then each query's own partial block.
        let ids = ops::concatenate(
            &[
                top.as_dtype(Dtype::Int32)?,
                n_complete.as_dtype(Dtype::Int32)?,
            ],
            -1,
        )?;
        let within = ops::arange::<i32, i32>(0, r, 1)?;
        let positions = ids
            .expand_dims(-1)?
            .multiply(Array::from_int(r))?
            .add(&within)?
            .reshape(&[1, s, -1])?;
        let picked = ops::concatenate(
            &[
                best.gt(scalar(f32::NEG_INFINITY, Dtype::Float32)?)?,
                ops::ones::<bool>(&[1, s, 1])?,
            ],
            -1,
        )?;
        let picked = picked.expand_dims(-1)?;
        let picked = ops::broadcast_to(&picked, &[1, s, k + 1, r])?.reshape(&[1, s, -1])?;
        let qrow = ops::arange::<i32, i32>(kv_len - s, kv_len, 1)?.reshape(&[1, s, 1])?;
        let valid = picked.logical_and(&positions.le(&qrow)?)?;
        let positions = ops::minimum(&positions, Array::from_int(kv_len - 1))?;
        Ok(Some(Selection { positions, valid }))
    }
}

/// The selection as a dense mask `[1, 1, S, kv_len]`.
fn selection_mask(sel: &Selection, kv_len: i32) -> Result<Array> {
    let s = sel.positions.dim(1);
    let positions = ops::select(&sel.valid, &sel.positions, Array::from_int(kv_len))?;
    let keep = ops::zeros::<bool>(&[1, s, kv_len + 1])?;
    let ones = ops::ones::<bool>(positions.shape())?;
    let keep = keep.put_along_axis(&positions, &ones, -1)?;
    Ok(keep.index((.., .., ..kv_len)).expand_dims(1)?)
}

/// Whether `s` queries over `kv_len` keys are faster with their selected keys gathered
/// than with a mask over all keys. Measured on an M4 Pro: one query breaks even at 16k
/// keys, two at 24k; prefill chunks would need gigabytes for their copies.
fn gather_pays(s: i32, kv_len: i32) -> bool {
    s <= 4 && kv_len > 8192 * (s + 1)
}

/// Whether `s` queries with `picked` positions each are faster in the kernel that reads only
/// those than with a mask over all `kv_len` keys. Measured on an M4 Pro for 64 and 2,048
/// queries; the kernel has a floor of 1 ms, too much for a few.
fn selected_pays(s: i32, kv_len: i32, picked: i32) -> bool {
    s >= 32 && kv_len > 3 * picked
}

/// Attention of `q` `[1, H, S, D]` over only the selected rows of `keys` and `values`
/// `[1, KV, T, D]`. Returns `[1, H, S, D]`.
pub fn gathered_attention(
    q: &Array,
    keys: &Array,
    values: &Array,
    sel: &Selection,
    scale: f32,
) -> Result<Array> {
    let (s, picked) = (sel.positions.dim(1), sel.positions.dim(2));
    let rows = sel.positions.reshape(&[-1])?;
    // Each query becomes a batch row with its own keys.
    let gather = |a: &Array| -> Result<Array> {
        Ok(a.take_axis(&rows, 2)?
            .reshape(&[a.dim(1), s, picked, a.dim(3)])?
            .transpose_axes(&[1, 0, 2, 3])?)
    };
    let mask = sel.valid.reshape(&[s, 1, 1, picked])?;
    let out = fast::scaled_dot_product_attention(
        q.transpose_axes(&[2, 1, 0, 3])?,
        gather(keys)?,
        gather(values)?,
        scale,
        ScaledDotProductAttentionMask::Array(&mask),
        None,
    )?;
    Ok(out.transpose_axes(&[2, 1, 0, 3])?)
}

/// Attention of `q` over all rows, with the selection as a mask. Same shapes as
/// [`gathered_attention`].
pub fn masked_attention(
    q: &Array,
    keys: &Array,
    values: &Array,
    sel: &Selection,
    scale: f32,
) -> Result<Array> {
    let mask = selection_mask(sel, keys.dim(2))?;
    Ok(fast::scaled_dot_product_attention(
        q,
        keys,
        values,
        scale,
        ScaledDotProductAttentionMask::Array(&mask),
        None,
    )?)
}

/// Gated full attention with RoPE on part of each head and QSA sparse selection.
pub struct Attention {
    /// Projections to queries with output gates, keys, values and the indexer's queries
    /// and keys, in this order.
    in_proj: LinearGroup,
    /// Output projection.
    o_proj: Linear,
    /// Query norm.
    q_norm: RmsNorm,
    /// Key norm.
    k_norm: RmsNorm,
    /// The block selector.
    indexer: QsaIndexer,
    /// Query heads, key/value heads, head size.
    dims: (i32, i32, i32),
    /// RoPE dimensions and base.
    rope: (i32, f32),
    /// Keys and values.
    cache: KvCache,
}

impl Attention {
    /// Takes the layer at `path`.
    pub fn load(store: &mut WeightStore, path: &str, cfg: &TextConfig) -> Result<Self> {
        let eps = cfg.rms_norm_eps;
        Ok(Self {
            in_proj: LinearGroup::load(
                store,
                &["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]
                    .map(|n| format!("{path}.{n}")),
            )?,
            o_proj: Linear::load(store, &format!("{path}.o_proj"))?,
            q_norm: RmsNorm::load(store, &format!("{path}.q_norm"), eps, None, true)?,
            k_norm: RmsNorm::load(store, &format!("{path}.k_norm"), eps, None, true)?,
            indexer: QsaIndexer::load(store, &format!("{path}.indexer"), cfg)?,
            dims: (
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            ),
            rope: (cfg.rotary_dim(), cfg.rope_parameters.rope_theta),
            cache: KvCache::default(),
        })
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        self.cache.clear();
        self.indexer.reset();
    }

    /// The sequence state.
    pub fn save(&self) -> AttentionState {
        let (raw, blocks) = (&self.indexer.raw_keys, &self.indexer.block_keys);
        (self.cache.clone(), raw.clone(), blocks.clone())
    }

    /// Continues from `saved`.
    pub fn restore(&mut self, saved: &AttentionState) {
        (self.cache, self.indexer.raw_keys, self.indexer.block_keys) = saved.clone();
    }

    /// Forgets the positions from `len` on.
    pub fn truncate(&mut self, len: i32) {
        self.cache.truncate(len);
        self.indexer.truncate(len);
    }

    /// Cached arrays, for evaluation.
    pub fn state_arrays(&self) -> Vec<Array> {
        let mut out: Vec<Array> = self
            .cache
            .keys
            .arrays()
            .into_iter()
            .chain(self.cache.values.arrays())
            .cloned()
            .collect();
        out.extend(self.indexer.state_arrays());
        out
    }

    /// Processes `x` `[1, S, d]`.
    pub fn forward(&mut self, x: &Array, kernels: &Kernels) -> Result<Array> {
        let (nh, nkv, hd) = self.dims;
        let s = x.dim(1);
        let offset = self.cache.offset();
        let projected = self.in_proj.forward_split(x)?;
        let [qg, k, v, index_qk] = projected.as_slice() else {
            return Err(Error::Config("attention projections missing".into()));
        };
        let qg = qg.reshape(&[1, s, nh, 2 * hd])?;
        let q = qg.index((.., .., .., ..hd));
        let gate = qg.index((.., .., .., hd..)).reshape(&[1, s, nh * hd])?;
        let q = self.q_norm.forward(&q)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_norm
            .forward(&k.reshape(&[1, s, nkv, hd])?)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = v.reshape(&[1, s, nkv, hd])?.transpose_axes(&[0, 2, 1, 3])?;
        let q = fast::rope(&q, self.rope.0, false, self.rope.1, 1.0, offset, None)?;
        let k = fast::rope(&k, self.rope.0, false, self.rope.1, 1.0, offset, None)?;
        let (keys, values) = self.cache.update_and_fetch(&k, &v)?;
        let scale = (hd as f32).powf(-0.5);

        let out = match self.indexer.forward(index_qk, offset)? {
            Some(sel) if gather_pays(s, keys.dim(2)) => {
                gathered_attention(&q, &keys, &values, &sel, scale)?
            }
            Some(sel) if selected_pays(s, keys.dim(2), sel.positions.dim(2)) => {
                // Whole buffers, as slices would be copied.
                let (Some(keys), Some(values)) = (self.cache.keys.raw(), self.cache.values.raw())
                else {
                    return Err(Error::Config("attention cache missing".into()));
                };
                kernels
                    .attention
                    .apply(&q, keys, values, &sel.positions, &sel.valid)?
            }
            Some(sel) => masked_attention(&q, &keys, &values, &sel, scale)?,
            None if s > 1 => fast::scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                scale,
                ScaledDotProductAttentionMask::Causal,
                None,
            )?,
            None => fast::scaled_dot_product_attention(&q, &keys, &values, scale, None, None)?,
        };
        let out = out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, s, nh * hd])?;
        self.o_proj.forward(&out.multiply(ops::sigmoid(&gate)?)?)
    }
}

/// Routed experts plus a gated shared expert.
pub struct SparseMoe {
    /// Router (unquantized, kept in float32).
    router: Linear,
    /// Expert gate and up projections.
    gate_up: SwitchGroup,
    /// Expert down projections.
    down: SwitchLinear,
    /// Gate and up projections of the shared expert.
    shared_gate_up: LinearGroup,
    /// Down projection of the shared expert.
    shared_down: Linear,
    /// Scale of the shared expert.
    shared_gate: Linear,
    /// Experts per token.
    top_k: i32,
}

/// Routed rows from which sorting them by expert pays off (as `SwitchGLU`).
const SORT_THRESHOLD: i32 = 64;

impl SparseMoe {
    /// Takes the block at `path`.
    pub fn load(store: &mut WeightStore, path: &str, cfg: &TextConfig) -> Result<Self> {
        let gate_up = |part: &str| ["gate_proj", "up_proj"].map(|n| format!("{path}.{part}.{n}"));
        Ok(Self {
            router: Linear::load(store, &format!("{path}.gate"))?.into_float32()?,
            gate_up: SwitchGroup::load(store, &gate_up("switch_mlp"))?,
            down: SwitchLinear::load(store, &format!("{path}.switch_mlp.down_proj"))?,
            shared_gate_up: LinearGroup::load(store, &gate_up("shared_expert"))?,
            shared_down: Linear::load(store, &format!("{path}.shared_expert.down_proj"))?,
            shared_gate: Linear::load(store, &format!("{path}.shared_expert_gate"))?,
            top_k: cfg.num_experts_per_tok,
        })
    }

    /// Applies the block to `x` `[1, S, d]`.
    pub fn forward(&self, x: &Array, kernels: &Kernels) -> Result<Array> {
        let (s, d) = (x.dim(1), x.dim(2));
        let k = self.top_k;
        let logits = self.router.forward(&x.as_dtype(Dtype::Float32)?)?;
        let (idx, weights) = kernels.route(&logits)?;

        let routed = if s * k >= SORT_THRESHOLD {
            // Sort the (token, expert) pairs by expert so each expert's rows are contiguous.
            let flat = idx.flatten(None, None)?;
            let order = ops::argsort_axis(&flat, 0)?;
            let tokens = order.floor_divide(Array::from_int(k))?;
            let xs = x.reshape(&[s, 1, d])?.take_axis(&tokens, 0)?;
            let experts = flat.take_axis(&order, 0)?;
            let h = kernels.glu(&self.gate_up.forward(&xs, &experts, true)?)?;
            let out = self.down.forward(&h, &experts, true)?;
            let inverse = ops::argsort_axis(&order, 0)?;
            out.take_axis(&inverse, 0)?.reshape(&[1, s, k, d])?
        } else {
            let xs = x.reshape(&[1, s, 1, 1, d])?;
            let h = kernels.glu(&self.gate_up.forward(&xs, &idx, false)?)?;
            self.down.forward(&h, &idx, false)?.reshape(&[1, s, k, d])?
        };
        let shared = self
            .shared_down
            .forward(&kernels.glu(&self.shared_gate_up.forward(x)?)?)?;
        kernels.experts(&routed, &weights, &shared, &self.shared_gate.forward(x)?)
    }
}

/// The per-layer n-gram embedding (PLE), gated into the residual streams.
pub struct PleLayer {
    /// The hash tables.
    embedding: NGramEmbedding,
    /// Key projection to all streams.
    key_proj: Linear,
    /// Value projection.
    value_proj: Linear,
    /// Key norm per stream.
    norm_key: RmsNorm,
    /// Query norm per stream.
    norm_query: RmsNorm,
    /// Norm before the short convolution.
    norm_conv: RmsNorm,
    /// Dilated depthwise convolution `[C, K, 1]`.
    conv: Array,
    /// Convolution dilation (the n-gram size).
    dilation: i32,
    /// Streams and stream width.
    hc_d: (i32, i32),
    /// Last `(K - 1) * dilation` convolution inputs.
    conv_state: Option<Array>,
    /// Last `n - 1` tokens.
    history: Vec<u32>,
    /// Convolution inputs and tokens of the last verify window, with those before it.
    window: Option<(Array, Vec<u32>, usize)>,
}

impl PleLayer {
    /// Takes the layer at `path`.
    pub fn load(store: &mut WeightStore, path: &str, cfg: &TextConfig) -> Result<Self> {
        let eps = cfg.rms_norm_eps;
        let group = Some(cfg.hidden_size);
        Ok(Self {
            embedding: NGramEmbedding::load(
                store,
                &format!("{path}.ple_embedding"),
                cfg.ngram_size as usize,
                cfg.heads_per_ngram as usize,
                cfg.eos_token_id,
            )?,
            key_proj: Linear::load(store, &format!("{path}.key_proj"))?,
            value_proj: Linear::load(store, &format!("{path}.value_proj"))?,
            norm_key: RmsNorm::load(store, &format!("{path}.norm_key"), eps, group, true)?,
            norm_query: RmsNorm::load(store, &format!("{path}.norm_query"), eps, group, true)?,
            norm_conv: RmsNorm::load(store, &format!("{path}.norm_conv"), eps, group, true)?,
            conv: store.take(&format!("{path}.conv1d.weight"))?,
            dilation: cfg.ngram_size,
            hc_d: (cfg.hc_count, cfg.hidden_size),
            conv_state: None,
            history: Vec::new(),
            window: None,
        })
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        self.conv_state = None;
        self.history.clear();
        self.window = None;
    }

    /// The sequence state.
    pub fn save(&self) -> PleState {
        (self.conv_state.clone(), self.history.clone())
    }

    /// Continues from `saved`.
    pub fn restore(&mut self, saved: &PleState) {
        (self.conv_state, self.history) = saved.clone();
        self.window = None;
    }

    /// Returns to the state after the first `n` steps of the last verify window.
    pub fn keep(&mut self, n: usize) -> Result<()> {
        let (full, mut tokens, before) = self.window.take().ok_or_else(no_window)?;
        let (from, span) = (n as i32, (self.conv.dim(1) - 1) * self.dilation);
        self.conv_state = Some(full.index((.., from..from + span, ..)).contiguous()?);
        tokens.truncate(before + n);
        self.history = tokens;
        self.trim_history();
        Ok(())
    }

    /// Drops all but the last `n - 1` tokens of the history.
    fn trim_history(&mut self) {
        let context = self.embedding.hasher.ngram_size - 1;
        let extra = self.history.len().saturating_sub(context);
        self.history.drain(..extra);
    }

    /// Cached arrays, for evaluation.
    pub fn state_arrays(&self) -> Vec<Array> {
        self.conv_state.iter().cloned().collect()
    }

    /// The update to the streams `hidden` `[1, S, hc * d]` for `ids`. With `window`,
    /// every step can be returned to by [`Self::keep`].
    pub fn forward(&mut self, hidden: &Array, ids: &[u32], window: bool) -> Result<Array> {
        let (hc, d) = self.hc_d;
        let s = hidden.dim(1);
        let before = self.history.len();
        let emb = self
            .embedding
            .forward(&self.history, ids)?
            .as_dtype(hidden.dtype())?;
        self.history.extend_from_slice(ids);
        let all_tokens = window.then(|| self.history.clone());
        self.trim_history();

        let key = self
            .norm_key
            .forward(&self.key_proj.forward(&emb)?)?
            .reshape(&[1, s, hc, d])?;
        let value = self.value_proj.forward(&emb)?;
        let query = self.norm_query.forward(hidden)?.reshape(&[1, s, hc, d])?;
        let gate = key
            .multiply(&query)?
            .sum_axis(-1, true)?
            .multiply(scalar(1.0 / (d as f32).sqrt(), hidden.dtype())?)?;
        let gate = ops::maximum(gate.abs()?, scalar(1e-6, gate.dtype())?)?
            .sqrt()?
            .multiply(ops::sign(&gate)?)?;
        let gated = ops::sigmoid(&gate)?
            .multiply(value.expand_dims(-2)?)?
            .reshape(&[1, s, hc * d])?;

        let normed = self.norm_conv.forward(&gated)?;
        let span = (self.conv.dim(1) - 1) * self.dilation;
        let history = match self.conv_state.take() {
            Some(h) => h,
            None => ops::zeros_dtype(&[1, span, hc * d], normed.dtype())?,
        };
        let full = ops::concatenate(&[history, normed], 1)?;
        let total = full.dim(1);
        self.conv_state = Some(full.index((.., (total - span).., ..)).contiguous()?);
        let conv = silu(&ops::conv1d(
            &full,
            &self.conv,
            1,
            0,
            self.dilation,
            hc * d,
        )?)?;
        self.window = all_tokens.map(|tokens| (full, tokens, before));
        Ok(gated.add(conv)?)
    }
}
