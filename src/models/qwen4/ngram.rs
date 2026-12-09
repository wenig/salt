//! The hashed n-gram embedding of Qwen4's PLE layer.
//!
//! Each new token gets one row from each of `(n - 1) * heads_per_ngram` hash tables,
//! indexed by a hash of the last 2..=n tokens. The hashes are computed on the CPU (a
//! few integer operations per token); only the row lookups run on the GPU.

use std::collections::BTreeMap;

use mlx_rs::{
    Array,
    ops::{self, DequantizeOptions},
};

use crate::error::{Error, Result};
use crate::nn::weights::{QuantParams, WeightStore};

/// Hash constants of one n-gram embedding, as stored in the checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NGramHasher {
    /// Longest n-gram.
    pub ngram_size: usize,
    /// Tables per n-gram order.
    pub heads_per_ngram: usize,
    /// Odd multiplier per position in the n-gram.
    pub multipliers: Vec<i64>,
    /// Rows of each head's table.
    pub sizes: Vec<i64>,
    /// First row of each head's table in the concatenated shards.
    pub offsets: Vec<i64>,
    /// End of text: history before the first token, and a barrier for older tokens.
    pub eos: u32,
}

impl NGramHasher {
    /// Global table rows `[tokens.len() * heads]` for `tokens`, given the `n - 1`
    /// tokens before them in `history` (oldest first).
    pub fn rows(&self, history: &[u32], tokens: &[u32]) -> Vec<i64> {
        let n = self.ngram_size;
        let heads = (n - 1) * self.heads_per_ngram;
        let eos = i64::from(self.eos);
        let mut all: Vec<u32> = history.to_vec();
        all.extend_from_slice(tokens);
        let start = history.len();
        let mut out = Vec::with_capacity(tokens.len() * heads);
        for t in 0..tokens.len() {
            let at = |back: usize| -> i64 {
                let i = start + t;
                if back > i {
                    eos
                } else {
                    i64::from(all[i - back])
                }
            };
            // x[t], x[t-1], then older tokens; everything before an EOS reads as EOS.
            let mut grams = vec![at(0), at(1)];
            for s in 2..n {
                let prev = grams[s - 1];
                grams.push(if prev == eos { eos } else { at(s) });
            }
            let mut mixed = grams[0].wrapping_mul(self.multipliers[0]);
            for (s, gram) in grams.iter().enumerate().skip(1) {
                mixed ^= gram.wrapping_mul(self.multipliers[s]);
                for h in (s - 1) * self.heads_per_ngram..s * self.heads_per_ngram {
                    out.push(self.offsets[h] + mixed.rem_euclid(self.sizes[h]));
                }
            }
        }
        out
    }
}

/// One quantized shard of the concatenated hash tables.
struct Shard {
    /// Packed rows.
    weight: Array,
    /// Per-group scales, pre-multiplied by the table scale.
    scales: Array,
    /// Per-group biases, pre-multiplied by the table scale.
    biases: Array,
    /// Bits and group size.
    params: QuantParams,
}

/// The hash tables, stored as equal row shards.
pub struct NGramEmbedding {
    /// Hash constants.
    pub hasher: NGramHasher,
    /// The shards, in row order.
    shards: Vec<Shard>,
    /// Rows per shard (the last may be shorter).
    rows_per_shard: i64,
}

impl NGramEmbedding {
    /// Takes the tables under `prefix` (`...ple.ple_embedding`) from `store`.
    pub fn load(
        store: &mut WeightStore,
        prefix: &str,
        ngram_size: usize,
        heads_per_ngram: usize,
        eos: u32,
    ) -> Result<Self> {
        let ints = |store: &mut WeightStore, name: &str| -> Result<Vec<i64>> {
            let a = store
                .take(&format!("{prefix}.{name}"))?
                .as_dtype(mlx_rs::Dtype::Int64)?;
            a.eval()?;
            Ok(a.as_slice::<i64>().to_vec())
        };
        let hasher = NGramHasher {
            ngram_size,
            heads_per_ngram,
            multipliers: ints(store, "layer_multipliers")?,
            sizes: ints(store, "ngram_heads_vocab_sizes")?,
            offsets: ints(store, "ngram_heads_offsets")?,
            eos,
        };
        let heads = (ngram_size - 1) * heads_per_ngram;
        if hasher.multipliers.len() != ngram_size
            || hasher.sizes.len() != heads
            || hasher.offsets.len() != heads
        {
            return Err(Error::Config(
                "n-gram hash constants do not match the config".into(),
            ));
        }
        let table = format!("{prefix}.ngram_embedding");
        let scale = store.take_optional(&format!("{table}.weight_scale"));
        let mut by_index = BTreeMap::new();
        let mut i = 0;
        while store.contains(&format!("{table}.shards.{i}.weight")) {
            let path = format!("{table}.shards.{i}");
            let params = store
                .quant_params(&path)
                .ok_or_else(|| Error::Config(format!("{path} is not quantized")))?;
            let mut scales = store.take(&format!("{path}.scales"))?;
            let mut biases = store.take(&format!("{path}.biases"))?;
            if let Some(scale) = &scale {
                scales = scales.multiply(scale)?;
                biases = biases.multiply(scale)?;
            }
            by_index.insert(
                i,
                Shard {
                    weight: store.take(&format!("{path}.weight"))?,
                    scales,
                    biases,
                    params,
                },
            );
            i += 1;
        }
        let shards: Vec<Shard> = by_index.into_values().collect();
        let rows_per_shard = i64::from(
            shards
                .first()
                .ok_or_else(|| Error::MissingTensor(format!("{table}.shards.0")))?
                .weight
                .dim(0),
        );
        Ok(Self {
            hasher,
            shards,
            rows_per_shard,
        })
    }

    /// Embeddings `[1, S, heads * head_dim]` for `tokens` after `history`.
    pub fn forward(&self, history: &[u32], tokens: &[u32]) -> Result<Array> {
        let rows = self.hasher.rows(history, tokens);
        // Group the lookups by shard, then put the rows back in order.
        let mut per_shard: BTreeMap<usize, (Vec<i32>, Vec<i32>)> = BTreeMap::new();
        for (slot, &row) in rows.iter().enumerate() {
            let shard = usize::try_from(row / self.rows_per_shard)
                .map_err(|_| Error::Config("negative n-gram row".into()))?;
            let local = i32::try_from(row % self.rows_per_shard)
                .map_err(|_| Error::Config("n-gram row out of range".into()))?;
            let entry = per_shard.entry(shard).or_default();
            entry.0.push(local);
            entry
                .1
                .push(i32::try_from(slot).map_err(|_| Error::Config("too many rows".into()))?);
        }
        let mut parts = Vec::with_capacity(per_shard.len());
        let mut order = Vec::with_capacity(rows.len());
        for (shard, (locals, slots)) in per_shard {
            let s = self
                .shards
                .get(shard)
                .ok_or_else(|| Error::Config(format!("n-gram row in missing shard {shard}")))?;
            let idx = Array::from_slice(&locals, &[locals.len() as i32]);
            parts.push(ops::dequantize(
                s.weight.take_axis(&idx, 0)?,
                s.scales.take_axis(&idx, 0)?,
                &s.biases.take_axis(&idx, 0)?,
                DequantizeOptions {
                    group_size: Some(s.params.group_size),
                    bits: Some(s.params.bits),
                    ..Default::default()
                },
            )?);
            order.extend(slots);
        }
        let gathered = ops::concatenate(&parts, 0)?;
        // `order[j]` is the slot of gathered row j; invert it.
        let mut inverse = vec![0i32; order.len()];
        for (j, &slot) in order.iter().enumerate() {
            inverse[slot as usize] = j as i32;
        }
        let inverse = Array::from_slice(&inverse, &[inverse.len() as i32]);
        let s = tokens.len() as i32;
        Ok(gathered.take_axis(&inverse, 0)?.reshape(&[1, s, -1])?)
    }
}
