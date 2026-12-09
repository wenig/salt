//! Metal kernels that each replace a chain of small Qwen4 operations.
//!
//! A decode step works on one to a few tokens, so most of its operations are tiny and the
//! cost of dispatching them dominates. The arithmetic is the same as in plain MLX
//! operations, except that intermediate values stay in float32.

use mlx_rs::{
    Array, Dtype,
    fast::{MetalKernel, MetalKernelOptions, MetalKernelOutput},
};

use super::config::TextConfig;
use crate::error::{Error, Result};
use crate::nn::kernels::{GatedDeltaKernel, SelectedAttention};

/// Most steps [`Kernels::delta_step`] takes at once.
pub const MAX_DELTA_STEPS: i32 = 8;

/// Elements each thread of the mixer read kernels handles.
const PER_THREAD: i32 = 8;

/// The output of a block on its way into the residual streams.
pub struct Write {
    /// Block output `[1, S, d]`.
    pub x: Array,
    /// Scale per stream `[1, S, hc]`.
    pub scale: Array,
}

/// Inputs of [`Kernels::delta_step`].
pub struct DeltaStep<'a> {
    /// The `K - 1` convolution inputs before this step `[1, K - 1, 2 * Hk * Dk + Hv * Dv]`.
    pub history: &'a Array,
    /// The layer's projections qkv, z, b and a, side by side `[1, T, ..]`.
    pub projected: &'a Array,
    /// Convolution weight `[C, K, 1]`.
    pub conv: &'a Array,
    /// Decay rate (log) `[Hv]`.
    pub a_log: &'a Array,
    /// Decay bias `[Hv]`.
    pub dt_bias: &'a Array,
    /// Output norm scale `[Dv]`.
    pub norm: &'a Array,
    /// Recurrent state `[Hv, Dv, Dk]`, float32.
    pub state: &'a Array,
}

/// Outputs of [`Kernels::delta_step`].
pub struct DeltaOut {
    /// Input of the output projection `[1, T, Hv * Dv]`.
    pub y: Array,
    /// State after every step, or only the last `[T or 1, Hv, Dv, Dk]`.
    pub states: Array,
    /// The last `K - 1` convolution inputs.
    pub history: Array,
}

/// All kernels of one model.
pub struct Kernels {
    /// The recurrence alone, for long chunks.
    pub delta: GatedDeltaKernel,
    /// Attention over selected positions, for long chunks.
    pub attention: SelectedAttention,
    /// A whole Gated DeltaNet layer between its projections, returning the last state.
    step_last: MetalKernel,
    /// As `step_last`, returning the state after every step.
    step_all: MetalKernel,
    /// Norm of the streams.
    read: MetalKernel,
    /// Adds a block output to the streams and norms them.
    write_read: MetalKernel,
    /// Activations between the mixer's projections.
    gate: MetalKernel,
    /// Merge of the streams.
    merge: MetalKernel,
    /// `silu(a) * b` of two halves.
    glu: MetalKernel,
    /// Choice of the experts.
    route: MetalKernel,
    /// Weighted sum of the experts plus the gated shared expert.
    experts: MetalKernel,
    /// Experts per token.
    top_k: i32,
    /// Streams and stream width.
    hc_d: (i32, i32),
    /// Value heads, value size, key size.
    delta_dims: (i32, i32, i32),
    /// Activation dtype.
    dtype: Dtype,
}

/// Builds a kernel over row-contiguous inputs.
fn build(name: &str, inputs: &[&str], outputs: &[&str], source: &str) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        name,
        inputs,
        outputs,
        source,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?)
}

/// Source of the mixer read kernel; `write` adds a block output first.
fn read_source(hc: i32, d: i32, eps: f32, out: &str, write: bool) -> String {
    let (scale, add, store) = if write {
        (
            "const float scale = float(inject[s * HC + c]);",
            "+ scale * float(x[size_t(s) * D + first + i])",
            format!(
                "streams[base + i] = static_cast<{out}>(v[i]); v[i] = float(streams[base + i]);"
            ),
        )
    } else {
        ("", "", String::new())
    };
    format!(
        r#"
constexpr int D = {d}, HC = {hc}, PER = {PER_THREAD};
const uint c = thread_position_in_grid.y, s = thread_position_in_grid.z;
const uint first = thread_position_in_grid.x * PER;
const size_t base = size_t(s * HC + c) * D + first;
threadgroup float sums[64];
{scale}
float v[PER];
float sum = 0.0f;
for (int i = 0; i < PER; ++i) {{
    v[i] = float(h[base + i]) {add};
    {store}
    sum += v[i] * v[i];
}}
sums[simdgroup_index_in_threadgroup] = simd_sum(sum);
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
for (uint g = 0; g < simdgroups_per_threadgroup; ++g) total += sums[g];
const float inv = rsqrt(total / D + {eps:e}f);
for (int i = 0; i < PER; ++i)
    normed[base + i] = static_cast<{out}>(v[i] * inv * float(w[c * D + first + i]));
"#
    )
}

/// Source of the Gated DeltaNet step kernel; `all` stores the state after every step.
///
/// One thread group per value head. Four lanes share a state row, as in
/// [`GatedDeltaKernel`]; `q`, `k` and `y` of the head meet in thread group memory.
fn step_source(cfg: &TextConfig, out: &str, all: bool) -> String {
    let (hk, hv) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads);
    let (dk, dv) = (cfg.linear_key_head_dim, cfg.linear_value_head_dim);
    let kw = cfg.linear_conv_kernel_dim;
    let inv = (dk as f32).powf(-0.5);
    let (inv2, qk_eps) = (inv * inv, 1e-6 * inv * inv);
    let eps = cfg.rms_norm_eps;
    let gate = if cfg.output_gate_type == "sigmoid" {
        "sig(gz)"
    } else {
        "gz * sig(gz)"
    };
    let (save, save_last) = if all {
        ("SAVE(t)", "")
    } else {
        ("", "SAVE(0)")
    };
    format!(
        r#"
constexpr int Hk = {hk}, Hv = {hv}, Dk = {dk}, Dv = {dv}, Kw = {kw};
constexpr int LANES = 4, ROWS = 32 / LANES, PER = Dk / LANES;
constexpr int C = 2 * Hk * Dk + Hv * Dv, P = C + Hv * Dv + 2 * Hv;
const int T = projected_shape[1];
const uint n = thread_position_in_grid.z;
const uint hk = n / (Hv / Hk);
const uint id = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint row = simdgroup_index_in_threadgroup * ROWS + lane / LANES;
const uint part = lane % LANES;
threadgroup float tq[Dk], tk[Dk], ty[Dv];
auto sig = [](float x) {{ return 1.0f / (1.0f + exp(-x)); }};
// Convolution input `t` counted from the start of the history.
auto input_at = [&](int t, uint ch) {{
    return t < Kw - 1 ? float(history[size_t(t) * C + ch])
                      : float(projected[size_t(t - (Kw - 1)) * P + ch]);
}};
auto conv_at = [&](int t, uint ch) {{
    float acc = 0.0f;
    for (int j = 0; j < Kw; ++j) acc += input_at(t + j, ch) * float(conv[ch * Kw + j]);
    return acc / (1.0f + exp(-acc));
}};
// The last inputs become the next history; heads that share q and k write them once.
for (int j = 0; j < Kw - 1; ++j) {{
    if (id < uint(Dk) && n % (Hv / Hk) == 0) {{
        for (int part_of = 0; part_of < 2; ++part_of) {{
            const uint ch = (part_of * Hk + hk) * Dk + id;
            next[j * C + ch] = static_cast<{out}>(input_at(T + j, ch));
        }}
    }}
    if (id < uint(Dv)) {{
        const uint ch = 2 * Hk * Dk + n * Dv + id;
        next[j * C + ch] = static_cast<{out}>(input_at(T + j, ch));
    }}
}}
#define SAVE(slot) for (int i = 0; i < PER; ++i) \
    states[((size_t(slot) * Hv + n) * Dv + row) * Dk + part * PER + i] = s[i];
float s[PER];
for (int i = 0; i < PER; ++i) s[i] = state_in[(n * Dv + row) * Dk + part * PER + i];
for (int t = 0; t < T; ++t) {{
    if (id < uint(Dk)) {{
        tq[id] = conv_at(t, hk * Dk + id);
        tk[id] = conv_at(t, (Hk + hk) * Dk + id);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q[PER], k[PER];
    float qq = 0.0f, kk = 0.0f;
    for (int i = 0; i < PER; ++i) {{
        q[i] = tq[part * PER + i]; k[i] = tk[part * PER + i];
        qq += q[i] * q[i]; kk += k[i] * k[i];
    }}
    for (int d = 1; d < LANES; d *= 2) {{ qq += simd_shuffle_xor(qq, d); kk += simd_shuffle_xor(kk, d); }}
    const float qs = {inv2:e}f * rsqrt(qq / Dk + {qk_eps:e}f);
    const float ks = {inv:e}f * rsqrt(kk / Dk + {qk_eps:e}f);
    const size_t p = size_t(t) * P + C;
    const float b = float(projected[p + Hv * Dv + n]);
    const float a = float(projected[p + Hv * Dv + Hv + n]) + float(dt_bias[n]);
    const float soft = max(a, 0.0f) + log1p_exp_neg(abs(a));
    const float g = exp(-exp(float(a_log[n])) * soft);
    float kv = 0.0f;
    for (int i = 0; i < PER; ++i) {{ k[i] *= ks; s[i] *= g; kv += s[i] * k[i]; }}
    for (int d = 1; d < LANES; d *= 2) kv += simd_shuffle_xor(kv, d);
    const float v = conv_at(t, 2 * Hk * Dk + n * Dv + row);
    const float delta = (v - kv) * sig(b);
    float o = 0.0f;
    for (int i = 0; i < PER; ++i) {{ s[i] += k[i] * delta; o += s[i] * q[i]; }}
    for (int d = 1; d < LANES; d *= 2) o += simd_shuffle_xor(o, d);
    o *= qs;
    if (part == 0) ty[row] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float yy = 0.0f;
    for (uint i = lane; i < uint(Dv); i += threads_per_simdgroup) yy += ty[i] * ty[i];
    yy = simd_sum(yy);
    if (part == 0) {{
        const float gz = float(projected[p + n * Dv + row]);
        y[(size_t(t) * Hv + n) * Dv + row] = static_cast<{out}>(
            o * rsqrt(yy / Dv + {eps:e}f) * float(norm[row]) * ({gate}));
    }}
    {save}
    threadgroup_barrier(mem_flags::mem_threadgroup);
}}
{save_last}
"#
    )
    .replace("log1p_exp_neg(abs(a))", "log(1.0f + exp(-abs(a)))")
}

impl Kernels {
    /// Builds the kernels for `cfg` with activations in `dtype`.
    pub fn new(cfg: &TextConfig, dtype: Dtype) -> Result<Self> {
        let (hk, hv) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads);
        let (dk, dv) = (cfg.linear_key_head_dim, cfg.linear_value_head_dim);
        let (hc, d) = (cfg.hc_count, cfg.hidden_size);
        // Also checks the head sizes and the dtype.
        let delta = GatedDeltaKernel::new(hk, hv, dk, dv, dtype)?;
        if d % PER_THREAD != 0 || dk > 4 * dv || 4 * dv > 1024 || d / PER_THREAD > 1024 {
            return Err(Error::Config(format!(
                "qwen4 kernels do not fit hidden size {d}, key size {dk}, value size {dv}"
            )));
        }
        let out = match dtype {
            Dtype::Bfloat16 => "bfloat16_t",
            Dtype::Float16 => "half",
            _ => "float",
        };
        let id = format!("{out}_{hc}_{d}_{hk}_{hv}_{dk}_{dv}");
        let step_inputs = [
            "history",
            "projected",
            "conv",
            "a_log",
            "dt_bias",
            "norm",
            "state_in",
        ];
        let eps = cfg.rms_norm_eps;
        Ok(Self {
            delta,
            step_last: build(
                &format!("qwen4_step_last_{id}"),
                &step_inputs,
                &["y", "states", "next"],
                &step_source(cfg, out, false),
            )?,
            step_all: build(
                &format!("qwen4_step_all_{id}"),
                &step_inputs,
                &["y", "states", "next"],
                &step_source(cfg, out, true),
            )?,
            read: build(
                &format!("qwen4_read_{id}"),
                &["h", "w"],
                &["normed"],
                &read_source(hc, d, eps, out, false),
            )?,
            write_read: build(
                &format!("qwen4_write_read_{id}"),
                &["h", "w", "x", "inject"],
                &["normed", "streams"],
                &read_source(hc, d, eps, out, true),
            )?,
            gate: build(
                &format!("qwen4_gate_{id}"),
                &["x"],
                &["low", "inject"],
                &format!(
                    r#"
constexpr int HC = {hc};
const uint i = thread_position_in_grid.x, s = thread_position_in_grid.y;
const uint width = threads_per_grid.x, rank = width - HC;
const float v = float(x[size_t(s) * width + i]) / HC;
const float g = 1.0f / (1.0f + exp(-v));
if (i < rank) low[size_t(s) * rank + i] = static_cast<{out}>(v * g);
else inject[s * HC + i - rank] = static_cast<{out}>(2.0f * g);
"#
                ),
            )?,
            merge: build(
                &format!("qwen4_merge_{id}"),
                &["w", "normed"],
                &["mixed"],
                &format!(
                    r#"
constexpr int HC = {hc}, D = {d};
const uint i = thread_position_in_grid.x, s = thread_position_in_grid.y;
float sum = 0.0f;
for (int c = 0; c < HC; ++c) {{
    const size_t at = size_t(s * HC + c) * D + i;
    sum += float(normed[at]) / (1.0f + exp(-float(w[at])));
}}
mixed[size_t(s) * D + i] = static_cast<{out}>(sum / HC);
"#
                ),
            )?,
            glu: build(
                &format!("qwen4_glu_{id}"),
                &["x"],
                &["y"],
                &format!(
                    r#"
const uint i = thread_position_in_grid.x, s = thread_position_in_grid.y;
const size_t m = threads_per_grid.x;
const float a = float(x[2 * s * m + i]), b = float(x[(2 * s + 1) * m + i]);
y[s * m + i] = static_cast<{out}>(a / (1.0f + exp(-a)) * b);
"#
                ),
            )?,
            route: build(
                &format!("qwen4_route_{}", cfg.num_experts_per_tok),
                &["logits"],
                &["experts", "weights"],
                &format!(
                    r#"
constexpr int K = {k};
const uint i = thread_position_in_grid.x, s = thread_position_in_grid.y;
const uint n = threads_per_grid.x;
threadgroup float top[K];
const device float* row = logits + size_t(s) * n;
const float mine = row[i];
uint rank = 0;
for (uint j = 0; j < n; ++j) rank += uint(row[j] > mine || (row[j] == mine && j < i));
if (rank < uint(K)) {{
    top[rank] = mine;
    experts[s * K + rank] = i;
}}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (rank < uint(K)) {{
    float sum = 0.0f;
    for (int j = 0; j < K; ++j) sum += exp(top[j] - top[0]);
    weights[s * K + rank] = exp(mine - top[0]) / sum;
}}
"#,
                    k = cfg.num_experts_per_tok
                ),
            )?,
            attention: SelectedAttention::new(
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                dtype,
            )?,
            top_k: cfg.num_experts_per_tok,
            experts: build(
                &format!("qwen4_experts_{id}"),
                &["routed", "weights", "shared", "gate"],
                &["y"],
                &format!(
                    r#"
constexpr int D = {d};
const uint i = thread_position_in_grid.x, s = thread_position_in_grid.y;
const int K = weights_shape[2];
float sum = float(shared[size_t(s) * D + i]) / (1.0f + exp(-float(gate[s])));
for (int e = 0; e < K; ++e)
    sum += float(routed[size_t(s * K + e) * D + i]) * float(weights[s * K + e]);
y[size_t(s) * D + i] = static_cast<{out}>(sum);
"#
                ),
            )?,
            hc_d: (hc, d),
            delta_dims: (hv, dv, dk),
            dtype,
        })
    }

    /// Width of one stream.
    pub fn width(&self) -> i32 {
        self.hc_d.1
    }

    /// Runs `kernel` with outputs of the activation dtype.
    fn run<const N: usize>(
        &self,
        kernel: &MetalKernel,
        inputs: &[&Array],
        shapes: [&[i32]; N],
        grid: (i32, i32, i32),
        group: (i32, i32, i32),
    ) -> Result<[Array; N]> {
        let outputs = shapes.map(|s| MetalKernelOutput {
            shape: s.to_vec(),
            dtype: self.dtype,
        });
        // SAFETY: every source above writes each output element exactly once, from indices
        // bounded by the grid, which the callers below derive from the input shapes.
        let out = unsafe { kernel.apply(inputs, &outputs, grid, group, Default::default()) }?;
        out.try_into()
            .map_err(|_| Error::Config("kernel lost an output".into()))
    }

    /// Adds `write` to the streams `h` `[1, S, hc * d]`, if any, and norms them with scale
    /// `w`. Returns the normed and the updated streams.
    pub fn read(&self, h: &Array, write: Option<&Write>, w: &Array) -> Result<(Array, Array)> {
        let (hc, d) = self.hc_d;
        let shape = [1, h.dim(1), hc * d];
        let (grid, group) = ((d / PER_THREAD, hc, h.dim(1)), (d / PER_THREAD, 1, 1));
        Ok(match write {
            Some(Write { x, scale }) => {
                let [normed, h] = self.run(
                    &self.write_read,
                    &[h, w, x, scale],
                    [&shape, &shape],
                    grid,
                    group,
                )?;
                (normed, h)
            }
            None => {
                let [normed] = self.run(&self.read, &[h, w], [&shape], grid, group)?;
                (normed, h.clone())
            }
        })
    }

    /// Activations of the mixer's joint down projection `x` `[1, S, rank + hc]`: the
    /// low-rank input of the up projection and the scale of each stream.
    pub fn gate(&self, x: &Array) -> Result<(Array, Array)> {
        let (s, width) = (x.dim(1), x.dim(2));
        let hc = self.hc_d.0;
        let [low, inject] = self.run(
            &self.gate,
            &[x],
            [&[1, s, width - hc], &[1, s, hc]],
            (width, s, 1),
            (width.min(256), 1, 1),
        )?;
        Ok((low, inject))
    }

    /// Mean over the streams of `sigmoid(w) * normed`, both `[1, S, hc * d]`.
    pub fn merge(&self, w: &Array, normed: &Array) -> Result<Array> {
        let (s, d) = (w.dim(1), self.hc_d.1);
        let [mixed] = self.run(
            &self.merge,
            &[w, normed],
            [&[1, s, d]],
            (d, s, 1),
            (d.min(256), 1, 1),
        )?;
        Ok(mixed)
    }

    /// `silu(a) * b` for `x` `[.., 2 * m]` holding `a` and `b` side by side.
    pub fn glu(&self, x: &Array) -> Result<Array> {
        let mut shape = x.shape().to_vec();
        let m = x.dim(-1) / 2;
        if let Some(last) = shape.last_mut() {
            *last = m;
        }
        let rows = shape[..shape.len() - 1].iter().product();
        let [y] = self.run(&self.glu, &[x], [&shape], (m, rows, 1), (m.min(256), 1, 1))?;
        Ok(y)
    }

    /// The `K` best experts of each row of `logits` `[1, S, N]` (float32) and the softmax of
    /// their logits, both `[1, S, K]`, best first.
    pub fn route(&self, logits: &Array) -> Result<(Array, Array)> {
        let (s, n, k) = (logits.dim(1), logits.dim(2), self.top_k);
        if n > 1024 || k > n || logits.dtype() != Dtype::Float32 {
            return Err(Error::Config(format!("cannot route to {k} of {n} experts")));
        }
        let outputs = [Dtype::Uint32, Dtype::Float32].map(|dtype| MetalKernelOutput {
            shape: vec![1, s, k],
            dtype,
        });
        // SAFETY: one thread group per row. Ranks are distinct, so each of the first `K` is
        // written by exactly one thread.
        let out = unsafe {
            self.route.apply(
                &[logits],
                &outputs,
                (n, s, 1),
                (n, 1, 1),
                Default::default(),
            )
        }?;
        let [experts, weights]: [Array; 2] = out
            .try_into()
            .map_err(|_| Error::Config("kernel lost an output".into()))?;
        Ok((experts, weights))
    }

    /// Sum over experts of `routed` `[1, S, K, d]` times `weights` `[1, S, K]`, plus
    /// `shared` `[1, S, d]` times the sigmoid of `gate` `[1, S, 1]`.
    pub fn experts(
        &self,
        routed: &Array,
        weights: &Array,
        shared: &Array,
        gate: &Array,
    ) -> Result<Array> {
        let (s, d) = (shared.dim(1), self.hc_d.1);
        let [y] = self.run(
            &self.experts,
            &[routed, weights, shared, gate],
            [&[1, s, d]],
            (d, s, 1),
            (d.min(256), 1, 1),
        )?;
        Ok(y)
    }

    /// A Gated DeltaNet layer from its projections to the input of its output projection,
    /// for at most [`MAX_DELTA_STEPS`] steps. Returns the state after every step if `all`.
    pub fn delta_step(&self, step: &DeltaStep, all: bool) -> Result<DeltaOut> {
        let (hv, dv, dk) = self.delta_dims;
        let t = step.projected.dim(1);
        if t > MAX_DELTA_STEPS {
            return Err(Error::Config(format!("{t} steps in one delta kernel call")));
        }
        let outputs = [
            MetalKernelOutput {
                shape: vec![1, t, hv * dv],
                dtype: self.dtype,
            },
            MetalKernelOutput {
                shape: vec![if all { t } else { 1 }, hv, dv, dk],
                dtype: Dtype::Float32,
            },
            MetalKernelOutput {
                shape: step.history.shape().to_vec(),
                dtype: self.dtype,
            },
        ];
        let kernel = if all { &self.step_all } else { &self.step_last };
        // SAFETY: one thread group of `4 * Dv` threads per value head; each thread writes its
        // own quarter of one state row, the first lane of each row that row's output, and
        // the threads below `Dk` and `Dv` one history channel each.
        let out = unsafe {
            kernel.apply(
                &[
                    step.history,
                    step.projected,
                    step.conv,
                    step.a_log,
                    step.dt_bias,
                    step.norm,
                    step.state,
                ],
                &outputs,
                (4 * dv, 1, hv),
                (4 * dv, 1, 1),
                Default::default(),
            )
        }?;
        let [y, states, history]: [Array; 3] = out
            .try_into()
            .map_err(|_| Error::Config("kernel lost an output".into()))?;
        Ok(DeltaOut { y, states, history })
    }
}
