//! Linear, embedding, expert and norm layers over plain or affine-quantized weights.

use mlx_rs::{
    Array, Dtype, fast,
    ops::{self, DequantizeOptions, GatherQmmOptions, QuantizeOptions, QuantizedMatmulOptions},
    transforms::eval,
};

use super::weights::{QuantParams, WeightStore};
use crate::error::{Error, Result};

/// A weight matrix `[out, in]`, plain or quantized, with the MLX packing.
#[derive(Clone)]
pub enum Weight {
    /// Unquantized; stored transposed as `[in, out]` for a plain matmul.
    Dense(Array),
    /// Affine-quantized rows with per-group scales and biases.
    Quantized {
        /// Packed weights `[.., out, in * bits / 32]`.
        weight: Array,
        /// Per-group scales.
        scales: Array,
        /// Per-group biases.
        biases: Array,
        /// Bits and group size.
        params: QuantParams,
    },
}

impl Weight {
    /// Takes `{path}.weight` (and its scales and biases when quantized) from `store`.
    /// A dense weight is stored transposed when `transpose` (for `x @ W^T`).
    pub fn load(store: &mut WeightStore, path: &str, transpose: bool) -> Result<Self> {
        let params = store.quant_params(path);
        let weight = store.take(&format!("{path}.weight"))?;
        Ok(match params {
            Some(params) => Self::Quantized {
                weight,
                scales: store.take(&format!("{path}.scales"))?,
                biases: store.take(&format!("{path}.biases"))?,
                params,
            },
            // Packed weights without scales: the checkpoint is incomplete.
            None if weight.dtype() == Dtype::Uint32 => {
                return Err(Error::MissingTensor(format!("{path}.scales")));
            }
            None if transpose => Self::Dense(weight.swap_axes(-1, -2)?),
            None => Self::Dense(weight),
        })
    }

    /// `x @ W^T`.
    fn apply(&self, x: &Array) -> Result<Array> {
        Ok(match self {
            Self::Dense(w) => ops::matmul(x, w)?,
            Self::Quantized {
                weight,
                scales,
                biases,
                params,
            } => ops::quantized_matmul(
                x,
                weight,
                scales,
                biases,
                QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(params.group_size),
                    bits: Some(params.bits),
                    ..Default::default()
                },
            )?,
        })
    }

    /// `x @ W[idx]^T`, batched over `idx`.
    fn apply_experts(&self, x: &Array, idx: &Array, sorted: bool) -> Result<Array> {
        Ok(match self {
            Self::Dense(w) => ops::gather_mm(x, w, None, idx, sorted)?,
            Self::Quantized {
                weight,
                scales,
                biases,
                params,
            } => ops::gather_qmm(
                x,
                weight,
                scales,
                biases,
                GatherQmmOptions {
                    rhs_indices: Some(idx),
                    sorted_indices: sorted,
                    transpose: true,
                    group_size: Some(params.group_size),
                    bits: Some(params.bits),
                    ..Default::default()
                },
            )?,
        })
    }

    /// Output size.
    pub fn outputs(&self) -> i32 {
        match self {
            Self::Dense(w) => w.dim(-1),
            Self::Quantized { weight, .. } => weight.dim(-2),
        }
    }

    /// One weight with the outputs of all `parts` in order, or `None` unless they are
    /// quantized alike. Evaluated, so the parts can be freed.
    fn stack(parts: &[Self]) -> Result<Option<Self>> {
        let (mut weights, mut all_scales, mut all_biases) = (vec![], vec![], vec![]);
        let mut common: Option<QuantParams> = None;
        for part in parts {
            let Self::Quantized {
                weight,
                scales,
                biases,
                params,
            } = part
            else {
                return Ok(None);
            };
            let first = common.get_or_insert(*params);
            if (first.bits, first.group_size) != (params.bits, params.group_size) {
                return Ok(None);
            }
            weights.push(weight);
            all_scales.push(scales);
            all_biases.push(biases);
        }
        let Some(params) = common else {
            return Ok(None);
        };
        let weight = ops::concatenate(&weights, -2)?;
        let scales = ops::concatenate(&all_scales, -2)?;
        let biases = ops::concatenate(&all_biases, -2)?;
        mlx_rs::transforms::eval([&weight, &scales, &biases])?;
        Ok(Some(Self::Quantized {
            weight,
            scales,
            biases,
            params,
        }))
    }
}

/// Weights applied to the same input, as one product where they are quantized alike: one
/// large matrix product is much faster than several small ones.
struct Stack {
    /// One stacked weight, or the separate ones.
    parts: Vec<Weight>,
    /// Where each part's outputs end, the last excluded.
    splits: Vec<i32>,
}

impl Stack {
    /// Takes the weights at `paths`.
    fn load(store: &mut WeightStore, paths: &[String]) -> Result<Self> {
        let parts = paths
            .iter()
            .map(|p| Weight::load(store, p, true))
            .collect::<Result<Vec<_>>>()?;
        let mut splits: Vec<i32> = parts
            .iter()
            .scan(0, |end, p| {
                *end += p.outputs();
                Some(*end)
            })
            .collect();
        splits.pop();
        let parts = match Weight::stack(&parts)? {
            Some(one) => vec![one],
            None => parts,
        };
        Ok(Self { parts, splits })
    }

    /// The outputs of all parts side by side, each computed by `apply`.
    fn forward(&self, apply: impl Fn(&Weight) -> Result<Array>) -> Result<Array> {
        if let [one] = self.parts.as_slice() {
            return apply(one);
        }
        let outs = self.parts.iter().map(apply).collect::<Result<Vec<_>>>()?;
        Ok(ops::concatenate(&outs, -1)?)
    }
}

/// Linear layers applied to the same input.
pub struct LinearGroup(Stack);

impl LinearGroup {
    /// Takes the layers at `paths`.
    pub fn load(store: &mut WeightStore, paths: &[String]) -> Result<Self> {
        Ok(Self(Stack::load(store, paths)?))
    }

    /// All outputs side by side on the last axis.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.0.forward(|w| w.apply(x))
    }

    /// The output of each layer.
    pub fn forward_split(&self, x: &Array) -> Result<Vec<Array>> {
        Ok(self.forward(x)?.split_at_indices(&self.0.splits, -1)?)
    }
}

/// Expert layers applied to the same input.
pub struct SwitchGroup(Stack);

impl SwitchGroup {
    /// Takes the expert stacks at `paths`.
    pub fn load(store: &mut WeightStore, paths: &[String]) -> Result<Self> {
        Ok(Self(Stack::load(store, paths)?))
    }

    /// All outputs side by side on the last axis; see [`SwitchLinear::forward`].
    pub fn forward(&self, x: &Array, idx: &Array, sorted: bool) -> Result<Array> {
        self.0.forward(|w| w.apply_experts(x, idx, sorted))
    }
}

/// A bias-free linear layer `y = x W^T`.
pub struct Linear(pub Weight);

impl Linear {
    /// Takes the layer at `path` from `store`.
    pub fn load(store: &mut WeightStore, path: &str) -> Result<Self> {
        Ok(Self(Weight::load(store, path, true)?))
    }

    /// A copy quantized to fewer `bits`: faster, but less exact. Shares the weight if it
    /// is not quantized or already that small.
    pub fn coarser(&self, bits: i32) -> Result<Self> {
        Ok(Self(match &self.0 {
            Weight::Quantized {
                weight,
                scales,
                biases,
                params,
            } if params.bits > bits => {
                let options = DequantizeOptions {
                    group_size: Some(params.group_size),
                    bits: Some(params.bits),
                    ..Default::default()
                };
                let full = ops::dequantize(weight, scales, biases, options)?;
                let options = QuantizeOptions {
                    group_size: Some(params.group_size),
                    bits: Some(bits),
                    ..Default::default()
                };
                let (weight, scales, biases) = ops::quantize(&full, options)?;
                let biases =
                    biases.ok_or_else(|| Error::Config("quantized without biases".into()))?;
                eval([&weight, &scales, &biases])?;
                Weight::Quantized {
                    weight,
                    scales,
                    biases,
                    params: QuantParams {
                        bits,
                        group_size: params.group_size,
                    },
                }
            }
            same => same.clone(),
        }))
    }

    /// The same layer with an unquantized weight in float32.
    pub fn into_float32(self) -> Result<Self> {
        Ok(match self.0 {
            Weight::Dense(w) => {
                let w = w.as_dtype(Dtype::Float32)?.contiguous()?;
                w.eval()?;
                Self(Weight::Dense(w))
            }
            quantized => Self(quantized),
        })
    }

    /// Applies the layer to the last axis of `x`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.0.apply(x)
    }
}

/// A token embedding table, plain or quantized, read by row.
pub struct Embedding(pub Weight);

impl Embedding {
    /// Takes the table at `path` from `store`.
    pub fn load(store: &mut WeightStore, path: &str) -> Result<Self> {
        // Rows are read directly: keep `[rows, dim]`.
        Ok(Self(Weight::load(store, path, false)?))
    }

    /// Rows `ids` of the table, with the shape of `ids` plus the embedding axis.
    pub fn forward(&self, ids: &Array) -> Result<Array> {
        let mut shape = ids.shape().to_vec();
        let flat = ids.flatten(None, None)?;
        let rows = match &self.0 {
            Weight::Dense(w) => w.take_axis(&flat, 0)?,
            Weight::Quantized {
                weight,
                scales,
                biases,
                params,
            } => ops::dequantize(
                weight.take_axis(&flat, 0)?,
                scales.take_axis(&flat, 0)?,
                &biases.take_axis(&flat, 0)?,
                DequantizeOptions {
                    group_size: Some(params.group_size),
                    bits: Some(params.bits),
                    ..Default::default()
                },
            )?,
        };
        shape.push(rows.dim(-1));
        Ok(rows.reshape(&shape)?)
    }
}

/// A stack of per-expert linear layers `[experts, out, in]`, applied per routed expert.
pub struct SwitchLinear(pub Weight);

impl SwitchLinear {
    /// Takes the expert stack at `path` from `store`.
    pub fn load(store: &mut WeightStore, path: &str) -> Result<Self> {
        Ok(Self(Weight::load(store, path, true)?))
    }

    /// `x @ W[idx]^T`, batched over `idx` (see `gather_qmm`); `sorted` when `idx` is sorted.
    pub fn forward(&self, x: &Array, idx: &Array, sorted: bool) -> Result<Array> {
        self.0.apply_experts(x, idx, sorted)
    }
}

/// RMS norm over the last axis, or over each `group` slice of it.
pub struct RmsNorm {
    /// Per-channel scale over the full last axis.
    pub weight: Array,
    /// Variance epsilon.
    pub eps: f32,
    /// Normalize each slice of this size on its own.
    pub group: Option<i32>,
}

impl RmsNorm {
    /// Takes `{path}.weight`; `offset_one` adds 1 for checkpoints that store `w` for `1 + w`.
    pub fn load(
        store: &mut WeightStore,
        path: &str,
        eps: f32,
        group: Option<i32>,
        offset_one: bool,
    ) -> Result<Self> {
        let mut weight = store.take(&format!("{path}.weight"))?;
        if offset_one {
            // `1 + w` needs more digits than bfloat16 has.
            weight = weight.as_dtype(Dtype::Float32)?.add(Array::from_f32(1.0))?;
            weight.eval()?;
        }
        Ok(Self { weight, eps, group })
    }

    /// Normalizes `x`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let out = match self.group {
            None => fast::rms_norm(x, Some(&self.weight), self.eps)?,
            Some(g) => {
                let shape = x.shape().to_vec();
                let mut grouped = shape[..shape.len() - 1].to_vec();
                grouped.extend([-1, g]);
                let x = x.reshape(&grouped)?.as_dtype(self.weight.dtype())?;
                let normed = fast::rms_norm(x, None, self.eps)?;
                normed.reshape(&shape)?.multiply(&self.weight)?
            }
        };
        Ok(out.as_dtype(x.dtype())?)
    }
}

/// `silu(x) = x * sigmoid(x)`.
pub fn silu(x: &Array) -> Result<Array> {
    Ok(x.multiply(ops::sigmoid(x)?)?)
}
