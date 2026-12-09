//! Custom Metal kernels.

use mlx_rs::{
    Array, Dtype,
    fast::{MetalKernel, MetalKernelOptions, MetalKernelOutput},
};

use crate::error::{Error, Result};

/// The gated delta rule recurrence (Gated DeltaNet) as one Metal kernel, for one sequence.
///
/// Per value head and step: `S = g * S; S += k (v - S k) beta; y = S q`, with the state
/// `S` in float32. Adapted from Apple's mlx-lm `gated_delta` kernel (MIT license).
pub struct GatedDeltaKernel {
    /// The compiled kernel.
    kernel: MetalKernel,
    /// Value heads.
    hv: i32,
    /// Value head size.
    dv: i32,
}

/// Lanes that share one state row; their partial dot products meet by `simd_shuffle_xor`.
const LANES: i32 = 4;

impl GatedDeltaKernel {
    /// Builds the kernel for these head counts and sizes; `dtype` is the activation dtype.
    pub fn new(hk: i32, hv: i32, dk: i32, dv: i32, dtype: Dtype) -> Result<Self> {
        if dk % LANES != 0 || dv % (32 / LANES) != 0 || hv % hk != 0 {
            return Err(Error::Config(format!(
                "gated delta kernel needs dk % {LANES} == 0, dv % 8 == 0, hv % hk == 0 \
                 (hk={hk} hv={hv} dk={dk} dv={dv})"
            )));
        }
        let out_type = match dtype {
            Dtype::Bfloat16 => "bfloat16_t",
            Dtype::Float16 => "half",
            Dtype::Float32 => "float",
            other => return Err(Error::Config(format!("gated delta dtype {other:?}"))),
        };
        let source = format!(
            r#"
constexpr int Dk = {dk}, Dv = {dv}, Hk = {hk}, Hv = {hv};
constexpr int LANES = {LANES};
constexpr int ROWS = 32 / LANES;
constexpr int PER_LANE = Dk / LANES;
const int T = q_shape[0];
const uint n = thread_position_in_grid.z;
const uint hk = n / (Hv / Hk);
const uint lane = thread_index_in_simdgroup;
const uint row = thread_position_in_grid.y * ROWS + lane / LANES;
const uint part = lane % LANES;
auto q_ = q + hk * Dk + part * PER_LANE;
auto k_ = k + hk * Dk + part * PER_LANE;
auto v_ = v + n * Dv;
auto y_ = y + n * Dv;
auto s_in = state_in + (n * Dv + row) * Dk + part * PER_LANE;
auto s_out = state_out + (n * Dv + row) * Dk + part * PER_LANE;
float s[PER_LANE];
for (int i = 0; i < PER_LANE; ++i) s[i] = s_in[i];
for (int t = 0; t < T; ++t) {{
    const float gt = g[t * Hv + n];
    float kv = 0.0f;
    for (int i = 0; i < PER_LANE; ++i) {{ s[i] *= gt; kv += s[i] * float(k_[i]); }}
    for (int d = 1; d < LANES; d *= 2) kv += simd_shuffle_xor(kv, d);
    const float delta = (float(v_[row]) - kv) * float(beta[t * Hv + n]);
    float o = 0.0f;
    for (int i = 0; i < PER_LANE; ++i) {{ s[i] += float(k_[i]) * delta; o += s[i] * float(q_[i]); }}
    for (int d = 1; d < LANES; d *= 2) o += simd_shuffle_xor(o, d);
    if (part == 0) y_[row] = static_cast<{out_type}>(o);
    q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y_ += Hv * Dv;
}}
for (int i = 0; i < PER_LANE; ++i) s_out[i] = s[i];
"#
        );
        let kernel = MetalKernel::new(
            &format!("gated_delta_{hk}_{hv}_{dk}_{dv}_{out_type}"),
            &["q", "k", "v", "g", "beta", "state_in"],
            &["y", "state_out"],
            &source,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        Ok(Self { kernel, hv, dv })
    }

    /// Runs `T` steps. `q`, `k`: `[T, Hk, Dk]` (q carries the readout scale); `v`:
    /// `[T, Hv, Dv]`; `g`, `beta`: `[T, Hv]` float32; `state`: `[Hv, Dv, Dk]` float32.
    /// Returns `y` `[T, Hv, Dv]` and the new state.
    pub fn apply(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
        state: &Array,
    ) -> Result<(Array, Array)> {
        let outputs = [
            MetalKernelOutput {
                shape: v.shape().to_vec(),
                dtype: v.dtype(),
            },
            MetalKernelOutput {
                shape: state.shape().to_vec(),
                dtype: Dtype::Float32,
            },
        ];
        // SAFETY: the grid has one thread group of 32 lanes per 8 state rows of a head;
        // each lane reads and writes only its own quarter of one state row, and lane 0 of
        // each row group of 4 is the only writer of that row's output.
        let mut out = unsafe {
            self.kernel.apply(
                &[q, k, v, g, beta, state],
                &outputs,
                (32, self.dv / (32 / LANES), self.hv),
                (32, 1, 1),
                Default::default(),
            )
        }?;
        let state = out
            .pop()
            .ok_or_else(|| Error::Config("kernel lost its state".into()))?;
        let y = out
            .pop()
            .ok_or_else(|| Error::Config("kernel lost its output".into()))?;
        Ok((y, state))
    }
}

/// Query heads that share one SIMD group in [`SelectedAttention`].
const HEADS: i32 = 4;

/// Rows [`SelectedAttention`] reads at once, so that their waits for memory overlap.
const ROWS: i32 = 4;

/// Attention in which every query reads only its own selected positions, straight from
/// the key and value caches. Its cost does not grow with the length of the caches.
pub struct SelectedAttention {
    /// The compiled kernel.
    kernel: MetalKernel,
    /// Query heads a SIMD group computes.
    heads: i32,
}

impl SelectedAttention {
    /// Builds the kernel for `nh` query heads over `nkv` key/value heads of size `hd`;
    /// `dtype` is the activation dtype.
    pub fn new(nh: i32, nkv: i32, hd: i32, dtype: Dtype) -> Result<Self> {
        if hd % 32 != 0 || nkv < 1 || nh % nkv != 0 {
            return Err(Error::Config(format!(
                "selected attention needs head size % 32 == 0 and heads % kv heads == 0 \
                 (heads={nh} kv={nkv} size={hd})"
            )));
        }
        let shared = nh / nkv;
        let heads = if shared % HEADS == 0 { HEADS } else { 1 };
        let out_type = match dtype {
            Dtype::Bfloat16 => "bfloat16_t",
            Dtype::Float16 => "half",
            Dtype::Float32 => "float",
            other => return Err(Error::Config(format!("attention dtype {other:?}"))),
        };
        // Each lane holds its part of the head dimension. The softmax runs in one pass: when
        // a larger score comes up, the sums so far are scaled down to it.
        let source = format!(
            r#"
constexpr int D = {hd}, PER = D / 32, H = {heads}, SHARED = {shared}, ROWS = {ROWS};
constexpr float SCALE = {scale:e}f;
const uint lane = thread_index_in_simdgroup;
const uint first = thread_position_in_grid.y * H, s = thread_position_in_grid.z;
const int S = q_shape[2], T = keys_shape[2], P = positions_shape[2];
const size_t kv = size_t(first / SHARED) * T * D + lane * PER;
const device auto* k = keys + kv;
const device auto* v = values + kv;
const device auto* at = positions + size_t(s) * P;
const device auto* ok = valid + size_t(s) * P;
float4 query[PER], sum[PER];
for (int i = 0; i < PER; ++i) {{
    query[i] = 0.0f;
    sum[i] = 0.0f;
    for (int h = 0; h < H; ++h)
        query[i][h] = SCALE * float(q[(size_t(first + h) * S + s) * D + lane * PER + i]);
}}
float4 top = -1e30f, total = 0.0f;
for (int p = 0; p < P; p += ROWS) {{
    bool use[ROWS];
    size_t row[ROWS];
    float4 score[ROWS];
    float4 higher = top;
    for (int j = 0; j < ROWS; ++j) {{
        use[j] = p + j < P && ok[min(p + j, P - 1)];
        row[j] = size_t(at[min(p + j, P - 1)]) * D;
        score[j] = 0.0f;
    }}
    for (int i = 0; i < PER; ++i)
        for (int j = 0; j < ROWS; ++j) score[j] += query[i] * float(k[row[j] + i]);
    for (int j = 0; j < ROWS; ++j) {{
        score[j] = simd_sum(score[j]);
        if (use[j]) higher = max(higher, score[j]);
    }}
    if (any(higher > top)) {{
        const float4 shrink = exp(top - higher);
        for (int i = 0; i < PER; ++i) sum[i] *= shrink;
        total *= shrink;
        top = higher;
    }}
    for (int j = 0; j < ROWS; ++j) {{
        score[j] = use[j] ? exp(score[j] - top) : float4(0.0f);
        total += score[j];
    }}
    for (int i = 0; i < PER; ++i)
        for (int j = 0; j < ROWS; ++j) sum[i] += score[j] * float(v[row[j] + i]);
}}
for (int i = 0; i < PER; ++i)
    for (int h = 0; h < H; ++h)
        y[(size_t(first + h) * S + s) * D + lane * PER + i] =
            static_cast<{out_type}>(sum[i][h] / total[h]);
"#,
            scale = (hd as f32).powf(-0.5),
        );
        let kernel = MetalKernel::new(
            &format!("selected_attention_{nh}_{nkv}_{hd}_{out_type}"),
            &["q", "keys", "values", "positions", "valid"],
            &["y"],
            &source,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        Ok(Self { kernel, heads })
    }

    /// Attention of `q` `[1, H, S, D]` over the rows `positions` `[1, S, P]` (int32) of
    /// `keys` and `values` `[1, KV, T, D]` where `valid`, at least one per query. The caches
    /// may have spare rows, and should be whole buffers: slices would be copied.
    pub fn apply(
        &self,
        q: &Array,
        keys: &Array,
        values: &Array,
        positions: &Array,
        valid: &Array,
    ) -> Result<Array> {
        let output = MetalKernelOutput {
            shape: q.shape().to_vec(),
            dtype: q.dtype(),
        };
        // SAFETY: one SIMD group per query and `heads` query heads; each lane writes its own
        // part of those outputs. The caller's positions are rows of the caches.
        let out = unsafe {
            self.kernel.apply(
                &[q, keys, values, positions, valid],
                &[output],
                (32, q.dim(1) / self.heads, q.dim(2)),
                (32, 1, 1),
                Default::default(),
            )
        }?;
        out.into_iter()
            .next()
            .ok_or_else(|| Error::Config("kernel lost its output".into()))
    }
}
