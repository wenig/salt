//! Growable per-layer caches for attention keys and values.

use mlx_rs::{
    Array,
    ops::{self, indexing::IndexOp, indexing::TryIndexMutOp},
};

use crate::error::Result;

/// Positions added per reallocation: one buffer copy every `STEP` tokens.
const STEP: i32 = 256;

/// One array grown along axis 2 (`[B, H, T, D]`), written in place between reallocations.
///
/// A clone is a snapshot: the next append to either copy leaves the other alone.
#[derive(Default, Clone)]
pub struct SeqBuffer {
    /// The buffer; rows past `len` are spare.
    buf: Option<Array>,
    /// Rows written.
    len: i32,
}

impl SeqBuffer {
    /// Rows written so far.
    pub fn len(&self) -> i32 {
        self.len
    }

    /// The whole buffer, spare rows included (for gathers by row index).
    pub fn raw(&self) -> Option<&Array> {
        self.buf.as_ref()
    }

    /// Appends `x` (`[B, H, S, D]`) and returns the written rows `[B, H, len, D]`.
    pub fn append(&mut self, x: &Array) -> Result<Array> {
        let s = x.dim(2);
        let end = self.len + s;
        let capacity = self.buf.as_ref().map_or(0, |b| b.dim(2));
        if end > capacity {
            let grown = (end + STEP - 1) / STEP * STEP;
            let mut shape = x.shape().to_vec();
            shape[2] = grown - capacity;
            let spare = ops::zeros_dtype(&shape, x.dtype())?;
            self.buf = Some(match self.buf.take() {
                Some(b) => ops::concatenate(&[b, spare], 2)?,
                None => spare,
            });
        }
        let buf = self.buf.as_mut().ok_or_else(|| {
            mlx_rs::error::Exception::custom("sequence buffer missing after growth")
        })?;
        buf.try_index_mut((.., .., self.len..end, ..), x)?;
        self.len = end;
        Ok(buf.index((.., .., ..end, ..)))
    }

    /// Forgets the rows from `len` on; the buffer stays.
    pub fn truncate(&mut self, len: i32) {
        self.len = self.len.min(len);
    }

    /// Forgets all rows; the next append reallocates.
    pub fn clear(&mut self) {
        self.buf = None;
        self.len = 0;
    }

    /// The arrays to evaluate at the end of a step.
    pub fn arrays(&self) -> Option<&Array> {
        self.buf.as_ref()
    }
}

/// Attention keys and values of one layer.
#[derive(Default, Clone)]
pub struct KvCache {
    /// Keys `[B, kv_heads, T, head_dim]`.
    pub keys: SeqBuffer,
    /// Values `[B, kv_heads, T, head_dim]`.
    pub values: SeqBuffer,
}

impl KvCache {
    /// Positions cached before this step.
    pub fn offset(&self) -> i32 {
        self.keys.len()
    }

    /// Appends `k`, `v` and returns all cached keys and values.
    pub fn update_and_fetch(&mut self, k: &Array, v: &Array) -> Result<(Array, Array)> {
        Ok((self.keys.append(k)?, self.values.append(v)?))
    }

    /// Forgets the positions from `len` on.
    pub fn truncate(&mut self, len: i32) {
        self.keys.truncate(len);
        self.values.truncate(len);
    }

    /// Forgets all positions.
    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
    }
}
